import csv
from os import name
import sys
from pathlib import Path

from distro import name

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "v2" / "src"))

import torch
import pyarrow.parquet as pq
import sacrebleu

from pathlib import Path
from tqdm import tqdm

from v2.src.marian_inference import MarianTranslator
from v2.src.transformer import Transformer
from v2.src.inference import Translator

from v2.configs.config import (
    VOCAB_SIZE,
    DEVICE,
    PAD_ID,
    BOS_ID,
    EOS_ID,
    MAX_LENGTH,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

TEST_FILE = DATA_DIR / "test_raw_clean.parquet"
CHECKPOINT_FILE = BASE_DIR / "checkpoints" / "best_model.pth"
TOKENIZER_FILE = BASE_DIR / "tokenizer" / "linguaai_bpe.model"


def load_test_data():
    return pq.read_table(TEST_FILE).to_pylist()


def evaluate_model(name, translate_fn, data):
    predictions = []
    references = []

    for row in tqdm(data, desc=f"Evaluating {name}"):
        prediction = translate_fn(row["en"])

        predictions.append(prediction)
        references.append(row["de"])

    bleu = sacrebleu.corpus_bleu(
        predictions,
        [references]
    )

    import csv

    output_file = BASE_DIR / "checkpoints" / f"{name.lower().replace(' ', '_')}_predictions.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source", "reference", "prediction"])
        writer.writerows(zip(
            [row["en"] for row in data],
            references,
            predictions
        ))

    print("Predictions saved:", output_file)

    print(f"\n{name} BLEU: {bleu.score:.2f}")
    print("Signature:", "BLEU (SacreBLEU 2.6.0, default settings)")

    return bleu.score


def main():
    data = load_test_data()

    print("Test examples:", len(data))

    # MarianMT
    # Previously evaluated on the same test set
    marian_score = 31.12
    print(f"\nMarianMT BLEU (previous run): {marian_score:.2f}")

    # Scratch Transformer
    print("\nLoading scratch Transformer...")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = Transformer(vocab_size=VOCAB_SIZE)

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    translator = Translator(
        model=model,
        tokenizer_path=TOKENIZER_FILE,
        device=device
    )

    scratch_score = evaluate_model(
        "Scratch Transformer",
        translator.translate,
        data
    )

    print("\n========== FINAL BENCHMARK ==========")
    print(f"MarianMT BLEU:             {marian_score:.2f}")
    print(f"Scratch Transformer BLEU:  {scratch_score:.2f}")
    print("=====================================")


if __name__ == "__main__":
    main()
