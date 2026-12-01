import sys
import csv
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "v2" / "src"))

from transformer import Transformer
from dataset import create_dataloader
from trainer import Trainer

from v2.configs.config import (
    VOCAB_SIZE,
    TRAIN_FILE,
    VALIDATION_FILE,
    BATCH_SIZE
)

BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_CHECKPOINT = BASE_DIR / "checkpoints" / "latest_checkpoint.pth"
EXPERIMENT_DIR = BASE_DIR / "checkpoints" / "continuation"
HISTORY_FILE = EXPERIMENT_DIR / "training_history.csv"

ADDITIONAL_EPOCHS = 2


def main():
    if not ORIGINAL_CHECKPOINT.exists():
        raise FileNotFoundError(ORIGINAL_CHECKPOINT)

    if EXPERIMENT_DIR.exists() and any(EXPERIMENT_DIR.iterdir()):
        raise RuntimeError(
            f"Experiment directory is not empty: {EXPERIMENT_DIR}"
        )

    if not TRAIN_FILE.exists() or not VALIDATION_FILE.exists():
        raise FileNotFoundError("Original training or validation dataset missing.")

    checkpoint = torch.load(
        ORIGINAL_CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint["epoch"] != 4:
        raise RuntimeError(
            f"Expected epoch-4 checkpoint, found epoch {checkpoint['epoch']}"
        )

    model = Transformer(vocab_size=VOCAB_SIZE)

    trainer = Trainer(
        model,
        checkpoint_dir=EXPERIMENT_DIR
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    trainer.optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    trainer.scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    trainer.best_val_loss = checkpoint["best_val_loss"]

    start_epoch = checkpoint["epoch"] + 1
    end_epoch = start_epoch + ADDITIONAL_EPOCHS - 1

    print("\n========== CONTINUATION EXPERIMENT ==========")
    print("Starting from epoch:", checkpoint["epoch"])
    print("Training epochs:", start_epoch, "to", end_epoch)
    print("Device:", trainer.device)
    print("Previous best validation loss:", trainer.best_val_loss)
    print("Separate checkpoint directory:", EXPERIMENT_DIR)

    train_loader = create_dataloader(
        TRAIN_FILE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = create_dataloader(
        VALIDATION_FILE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("Training examples:", len(train_loader.dataset))
    print("Validation examples:", len(validation_loader.dataset))

    with open(HISTORY_FILE, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        writer.writerow([
            "epoch",
            "train_loss",
            "validation_loss",
            "learning_rate"
        ])

        for epoch in range(start_epoch, end_epoch + 1):
            print(f"\n========== EPOCH {epoch}/6 ==========")

            train_loss = trainer.train_epoch(train_loader)
            validation_loss = trainer.validate(validation_loader)

            trainer.scheduler.step(validation_loss)

            learning_rate = trainer.optimizer.param_groups[0]["lr"]

            print(f"Training Loss:   {train_loss:.4f}")
            print(f"Validation Loss: {validation_loss:.4f}")
            print(f"Learning Rate:   {learning_rate:.6f}")

            trainer.save_checkpoint(
                validation_loss=validation_loss,
                epoch=epoch
            )

            writer.writerow([
                epoch,
                train_loss,
                validation_loss,
                learning_rate
            ])

            csvfile.flush()

    print("\nContinuation experiment completed.")
    print("Original checkpoint was not modified.")
    print("Experiment history:", HISTORY_FILE)


if __name__ == "__main__":
    main()
