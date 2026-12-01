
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
    PAD_ID,
    TEST_FILE,
    BATCH_SIZE,
    CHECKPOINT_DIR
)


def main():

    model = Transformer(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        d_ff=D_FF,
        max_length=MAX_LENGTH,
        dropout=DROPOUT,
        padding_idx=PAD_ID
    )

    trainer = Trainer(model)

    checkpoint_path = CHECKPOINT_DIR / "best_model.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=trainer.device,
        weights_only=False
    )

    trainer.model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])

    test_loader = create_dataloader(
        TEST_FILE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\n========== TEST EVALUATION ==========")

    test_loss = trainer.validate(test_loader)

    print(f"\nTest Loss: {test_loss:.4f}")
    print("Evaluation completed!")


if __name__ == "__main__":
    main()
