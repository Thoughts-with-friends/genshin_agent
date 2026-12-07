"""Offline evaluation on the validation split (design doc §10).

Metrics, compared with the "copy the previous action" baseline:

- parse rate: share of outputs that are a valid action string;
- key F1: per 33 ms chunk, keys predicted vs. keys in the dataset (micro F1);
- camera MAE: mean |dX| and |dY| error where both sides are in camera mode;
- mode accuracy: camera vs. menu (`<use_absolute>`) agreement.

An output that does not parse counts as "no input" for every metric.

Usage:
    python -m train.evaluate --baseline --n 500
    python -m train.evaluate --ckpt checkpoints/lfm3-stage1 --n 500

The checkpoint is run through `llama-server` with the same prompt as the Rust
runner, so this also checks the exported GGUF and the prompt layout. Results go
to outputs/eval/<name>.json.
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from train.utils.action import Action, parse_action

ROOT = Path(__file__).resolve().parents[1]
NOOP = Action(False, 0, 0, 0, ((),) * 6)


def action_part(text: str) -> str:
    """The action string of a reply, dropping a leading thought (like Rust `split_output`)."""
    s = text.find("<|action_start|>")
    e = text.find("<|action_end|>", max(s, 0))
    if s < 0 or e < 0:
        return text.strip()
    return text[s:e + len("<|action_end|>")]


def parse_or_noop(text: str) -> tuple[Action, bool]:
    """The parsed action and whether it parsed; unparsable output is a no-op."""
    try:
        return parse_action(action_part(text)), True
    except ValueError:
        return NOOP, False


@dataclass
class Scores:
    """Running totals; `summary()` turns them into the reported metrics."""

    n: int = 0
    parsed: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    mode_ok: int = 0
    cam_n: int = 0
    abs_dx: int = 0
    abs_dy: int = 0
    per_key: dict = field(default_factory=dict)

    def add(self, pred_text: str, gt_text: str) -> None:
        pred, ok = parse_or_noop(pred_text)
        gt = parse_action(gt_text)
        self.n += 1
        self.parsed += ok
        self.mode_ok += pred.absolute == gt.absolute
        if not pred.absolute and not gt.absolute:
            self.cam_n += 1
            self.abs_dx += abs(pred.x - gt.x)
            self.abs_dy += abs(pred.y - gt.y)
        for p, g in zip(pred.chunks, gt.chunks):
            p, g = set(p), set(g)
            self.tp += len(p & g)
            self.fp += len(p - g)
            self.fn += len(g - p)
            for k in p | g:
                c = self.per_key.setdefault(k, [0, 0, 0])
                c[0] += k in p and k in g
                c[1] += k in p and k not in g
                c[2] += k in g and k not in p

    def summary(self) -> dict:
        def f1(tp: int, fp: int, fn: int) -> float:
            return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0

        n = max(self.n, 1)
        cam = max(self.cam_n, 1)
        return {
            "n": self.n,
            "parse_rate": self.parsed / n,
            "key_f1": f1(self.tp, self.fp, self.fn),
            "mode_acc": self.mode_ok / n,
            "camera_mae_dx": self.abs_dx / cam,
            "camera_mae_dy": self.abs_dy / cam,
            "per_key_f1": {k: round(f1(*v), 4) for k, v in sorted(self.per_key.items())},
        }


def evaluate(windows, predict) -> dict:
    """Scores `predict(window) -> text` and the copy-previous baseline on the same windows."""
    model, base = Scores(), Scores()
    for w in windows:
        gt = w.actions[-1]
        if predict is not None:
            model.add(predict(w), gt)
        base.add(w.actions[-2] if len(w.actions) > 1 else format_noop(), gt)
    out = {"baseline_copy_previous": base.summary()}
    if predict is not None:
        out["model"] = model.summary()
    return out


def format_noop() -> str:
    from train.utils.action import format_action

    return format_action(NOOP)


def main() -> None:
    from train.dataloaders.frames import iter_windows
    from train.paths import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, help="exported checkpoint folder (checkpoints/<name>)")
    ap.add_argument("--baseline", action="store_true", help="only score the copy-previous baseline")
    ap.add_argument("--frames", type=int, default=2, help="history frames for --baseline (a checkpoint uses its manifest)")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()
    if not args.ckpt and not args.baseline:
        ap.error("give --ckpt or --baseline")

    out_dir = ROOT / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.baseline:
        windows = iter_windows(DATA_DIR, args.split, n_frames=max(args.frames, 2), limit=args.n, decode=False)
        result = {"split": args.split, **evaluate(windows, None)}
        name = "baseline"
    else:
        from train.spike.llama_probe import LlamaServer, png_data_url
        from train.utils.render import build_messages, to_openai_messages

        ckpt = args.ckpt if args.ckpt.is_absolute() else ROOT / args.ckpt
        manifest = json.loads((ckpt / "manifest.json").read_text(encoding="utf-8"))
        n_frames = int(manifest["frames"])
        size = tuple(manifest["image_size"])

        with LlamaServer(ckpt / manifest["model_file"], ckpt / manifest["mmproj_file"]) as srv:
            def predict(w) -> str:
                frames = [im.resize(size) if im.size != size else im for im in w.images[-n_frames:]]
                past = list(w.actions[-n_frames:-1]) if n_frames > 1 else []
                msgs = to_openai_messages(build_messages(frames, past), png_data_url)
                body = {"messages": msgs, "temperature": 0, "max_tokens": 128,
                        "chat_template_kwargs": {"enable_thinking": False}}
                return srv.post("/v1/chat/completions", body)["choices"][0]["message"]["content"] or ""

            # n_frames >= 2 keeps a previous action for the baseline even for N = 1 models.
            windows = iter_windows(DATA_DIR, args.split, n_frames=max(n_frames, 2), limit=args.n)
            result = {"split": args.split, "ckpt": ckpt.name, "frames": n_frames, **evaluate(windows, predict)}
        name = ckpt.name
    path = out_dir / f"{name}-{args.split}-n{args.n}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    brief = {k: ({m: v for m, v in r.items() if m != "per_key_f1"} if isinstance(r, dict) else r)
             for k, r in result.items()}
    print(json.dumps(brief, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
