"""Training entry point (LightningCLI, SoundStorm style).

Usage:
    python -m train.train fit -c train/configs/stage1_pretrain.yaml
    python -m train.train fit -c train/configs/stage1_pretrain.yaml \
        --model.resume_adapter outputs/train_runs/<id>/last/adapter

Only LoRA adapters are checkpointed (the 4-bit base is reloaded from the hub):
`<run>/last/` every `every_n_steps`, `<run>/interrupted/` on Ctrl+C or a crash,
`<run>/final/` at the end. Each folder is a valid `--run` for train.export.merge_lora.
"""

from pathlib import Path

import lightning as L
from lightning.pytorch.cli import LightningCLI

from train.lit import ActionDataModule, ActionModule


class AdapterCheckpoint(L.Callback):
    """Saves LoRA adapters instead of full Lightning checkpoints.

    Args:
        every_n_steps: save `last/` after this many optimizer steps.
    """

    def __init__(self, every_n_steps: int = 500):
        self.every_n_steps = every_n_steps

    @staticmethod
    def _dir(trainer: L.Trainer) -> Path:
        return Path(trainer.log_dir or trainer.default_root_dir)

    def on_train_batch_end(self, trainer, module, *_):
        if trainer.global_step and trainer.global_step % self.every_n_steps == 0:
            module.save_adapter(self._dir(trainer) / "last")

    def on_train_end(self, trainer, module):
        module.save_adapter(self._dir(trainer) / "final")

    def on_exception(self, trainer, module, exception):
        if module.model is not None:
            module.save_adapter(self._dir(trainer) / "interrupted")


def main() -> None:
    LightningCLI(ActionModule, ActionDataModule, save_config_kwargs={"overwrite": True})


if __name__ == "__main__":
    main()
