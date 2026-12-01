import sys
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
    D_MODEL,
    NUM_HEADS,
    NUM_ENCODER_LAYERS,
    NUM_DECODER_LAYERS,
    D_FF,
    DROPOUT,
    MAX_LENGTH,
    TRAIN_FILE,
    VALIDATION_FILE,
    BATCH_SIZE
)

def main():

    model = Transformer(vocab_size=VOCAB_SIZE)
    trainer = Trainer(model)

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

    print("\n========== TRAINING TEST ==========")
    train_loss = trainer.train_epoch(train_loader, max_batches=3)
    print("Training test completed!")
    print("Training loss:", train_loss)

    print("\n========== VALIDATION ==========")
    validation_loss = trainer.validate(validation_loader)
    print("Validation loss:", validation_loss)

    trainer.scheduler.step(validation_loss)
    print("Learning rate:", trainer.optimizer.param_groups[0]["lr"])

    trainer.save_checkpoint(validation_loss=validation_loss, epoch=1)


if __name__ == "__main__":
    main()
