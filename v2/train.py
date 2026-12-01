import sys
import csv
from pathlib import Path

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
    BATCH_SIZE,
    EPOCHS,
    EARLY_STOPPING_PATIENCE
)

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest_checkpoint.pth"
HISTORY_FILE = CHECKPOINT_DIR / "training_history.csv"


def main():
    model = Transformer(vocab_size=VOCAB_SIZE)
    trainer = Trainer(model)

    start_epoch = 1
    patience_counter = 0

    if LATEST_CHECKPOINT.exists():
        import torch

        checkpoint = torch.load(
            LATEST_CHECKPOINT,
            map_location=trainer.device,
            weights_only=False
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

        print("Resuming from epoch:", start_epoch)

    else:
        print("Starting fresh training.")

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

    print("Device:", trainer.device)
    print("Training examples:", len(train_loader.dataset))
    print("Validation examples:", len(validation_loader.dataset))

    file_exists = HISTORY_FILE.exists()

    with open(
        HISTORY_FILE,
        "a" if file_exists else "w",
        newline=""
    ) as csvfile:

        writer = csv.writer(csvfile)

        if not file_exists:
            writer.writerow([
                "epoch",
                "train_loss",
                "validation_loss",
                "learning_rate"
            ])

        for epoch in range(start_epoch, EPOCHS + 1):

            print(f"\n========== EPOCH {epoch}/{EPOCHS} ==========")

            train_loss = trainer.train_epoch(train_loader)
            validation_loss = trainer.validate(validation_loader)

            improved = validation_loss < trainer.best_val_loss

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

            if improved:
                patience_counter = 0
            else:
                patience_counter += 1

            print(
                f"Early stopping counter: "
                f"{patience_counter}/{EARLY_STOPPING_PATIENCE}"
            )

            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print("\nEarly stopping triggered!")
                break

    print(f"\nTraining history saved: {HISTORY_FILE}")
    print("Training completed!")


if __name__ == "__main__":
    main()
