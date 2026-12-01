import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "v2" / "src"))

from transformer import Transformer
from inference import Translator

from v2.configs.config import (
    VOCAB_SIZE, D_MODEL, NUM_HEADS,
    NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS,
    D_FF, DROPOUT, MAX_LENGTH, PAD_ID, CHECKPOINT_DIR
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    checkpoint_path = CHECKPOINT_DIR / "best_model.pth"
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    print("Loaded checkpoint epoch:", checkpoint["epoch"])

    tokenizer_path = PROJECT_ROOT / "v2" / "tokenizer" / "linguaai_bpe.model"

    translator = Translator(model, tokenizer_path, device)

    test_sentences = [
        "Hello, how are you?",
        "I love learning new things.",
        "The weather is beautiful today.",
        "Machine learning is an interesting field.",
        "I am building a language translation model."
    ]

    print("\n========== TRANSLATION RESULTS ==========\n")

    for sentence in test_sentences:
        translation = translator.translate(sentence)
        print("English:", sentence)
        print("German: ", translation)
        print("-" * 60)


if __name__ == "__main__":
    main()
