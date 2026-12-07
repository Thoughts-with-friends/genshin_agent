"""Lightning module and data module for action-prediction training (stages 1-3)."""

import json
import os
from pathlib import Path

import lightning as L
import torch
from torch.utils.data import DataLoader

from train.dataloaders.dataset import ActionWindows, encode

from train.paths import DATA_DIR as DATA  # noqa: E402


class ActionDataModule(L.LightningDataModule):
    """Streams consecutive-frame windows; batch size is 1 (variable image token counts).

    Args:
        n_frames: history length N including the current frame.
        train_limit / val_limit: number of windows per epoch / validation pass.
        teacher_labels: JSONL from `train.distill.teacher`; None disables distillation.
        teacher_ratio: share of frames (with a valid teacher label) trained on the teacher action.
        extra_data_dirs: more dataset roots with the same layout (e.g. exported recordings).
        instruction_labels: stage 2 segment JSONL files (later files win), e.g. rules drafts.
        instruction_ratio: share of labelled frames given their instruction; the rest stay autonomous.
        thought_labels: stage 3 thought JSONL files (later files win).
        unlabeled_keep: with thought labels, share of frames without a thought that are kept.
    """

    def __init__(
        self,
        data_dir: str = str(DATA),
        n_frames: int = 2,
        train_limit: int = 10_000,
        val_limit: int = 200,
        teacher_labels: str | None = None,
        teacher_ratio: float = 0.0,
        extra_data_dirs: list[str] | None = None,
        instruction_labels: list[str] | None = None,
        instruction_ratio: float = 0.0,
        thought_labels: list[str] | None = None,
        unlabeled_keep: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.processor = None  # set by ActionModule.configure_model

    def _loader(self, split: str, limit: int, teacher: bool) -> DataLoader:
        hp = self.hparams
        dirs = [Path(hp.data_dir)] + [Path(d) for d in hp.extra_data_dirs or []]
        ds = ActionWindows(
            dirs,
            split,
            hp.n_frames,
            limit,
            hp.teacher_labels if teacher else None,
            hp.teacher_ratio,
            instruction_labels=hp.instruction_labels,
            instruction_ratio=hp.instruction_ratio,
            thought_labels=hp.thought_labels,
            unlabeled_keep=hp.unlabeled_keep,
        )
        return DataLoader(
            ds, batch_size=None, collate_fn=lambda s: encode(self.processor, s)
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", self.hparams.train_limit, teacher=True)

    def val_dataloader(self) -> DataLoader:
        # Validation always scores against ground truth.
        return self._loader("validation", self.hparams.val_limit, teacher=False)


class ActionModule(L.LightningModule):
    """QLoRA fine-tuning of a registry model on action strings.

    Args:
        model_name: registry key (`lfm3_vl`, `qwen3_5`).
        lora_r / lora_alpha: LoRA rank and scale.
        lr: learning rate (PagedAdamW8bit).
        resume_adapter: adapter directory to continue from.
    """

    def __init__(
        self,
        model_name: str = "lfm3_vl",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lr: float = 2e-5,
        resume_adapter: str | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = None
        self.processor = None
        self.action_token_ids: dict[str, int] = {}

    def configure_model(self) -> None:
        if self.model is not None:
            return
        from train.models.qlora import prepare_qlora

        hp = self.hparams
        self.model, self.processor, self.action_token_ids = prepare_qlora(
            hp.model_name, hp.lora_r, hp.lora_alpha, hp.resume_adapter
        )
        dm = self.trainer.datamodule if self._trainer is not None else None
        if dm is not None:
            dm.processor = self.processor

    def _batch(self, batch: dict) -> dict:
        return {
            k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()
        }

    def training_step(self, batch: dict, _idx: int):
        loss = self.model(**self._batch(batch)).loss
        self.log("train_loss", loss, prog_bar=True, batch_size=1)
        return loss

    def validation_step(self, batch: dict, _idx: int):
        b = self._batch(batch)
        out = self.model(**b)

        # Token accuracy on supervised (action) positions, shifted for next-token prediction.
        labels = b["labels"][:, 1:]
        pred = out.logits[:, :-1].argmax(-1)
        mask = labels != -100
        acc = (pred[mask] == labels[mask]).float().mean()

        self.log_dict(
            {"val_loss": out.loss, "val_token_acc": acc}, prog_bar=True, batch_size=1
        )

    def configure_optimizers(self):
        from bitsandbytes.optim import PagedAdamW8bit

        return PagedAdamW8bit(
            [p for p in self.model.parameters() if p.requires_grad], lr=self.hparams.lr
        )

    def save_adapter(self, path: Path) -> None:
        """Writes LoRA weights, processor and token ids (the inputs of train.export.merge_lora)."""
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path / "adapter")
        self.processor.save_pretrained(path / "processor")
        (path / "smoke.json").write_text(
            json.dumps(
                {
                    "model": self.hparams.model_name,
                    "action_token_ids": self.action_token_ids,
                },
                indent=1,
            )
        )
