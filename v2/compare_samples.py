import sys
import csv
import random
import torch
import pyarrow.parquet as pq

from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "v2" / "src"))

from v2.src.marian_inference import MarianTranslator
from v2.src.transformer import Transformer
from v2.src.inference import Translator
from v2.configs.config import VOCAB_SIZE

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

TEST_FILE = DATA_DIR / "test_raw_clean.parquet"
CHECKPOINT_FILE = BASE_DIR / "checkpoints" / "best_model.pth"
TOKENIZER_FILE = BASE_DIR / "tokenizer" / "linguaai_bpe.model"
OUTPUT_FILE = BASE_DIR / "checkpoints" / "sample_comparison.csv"

NUM_SAMPLES = 30
SEED = 42


def main():
    data = pq.read_table(TEST_FILE).to_pylist()

    rng = random.Random(SEED)
    samples = rng.sample(data, NUM_SAMPLES)

    print(f"Selected {len(samples)} test examples.")

    results = []

    # MarianMT predictions
    print("\nLoading MarianMT...")
    marian = MarianTranslator()

    for row in tqdm(samples, desc="MarianMT"):
        prediction = marian.translate(row["en"])

        results.append({
            "source": row["en"],
            "reference": row["de"],
            "marian": prediction,
            "scratch": ""
        })

    del marian
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Scratch Transformer predictions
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

    for item in tqdm(results, desc="Scratch Transformer"):
        item["scratch"] = translator.translate(item["source"])

    # Save comparison
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["source", "reference", "marian", "scratch"]
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== SAMPLE COMPARISON ==========")

    for i, item in enumerate(results[:5], 1):
        print(f"\nExample {i}")
        print("EN:      ", item["source"])
        print("Reference:", item["reference"])
        print("MarianMT: ", item["marian"])
        print("Scratch:  ", item["scratch"])

    print("\nAll 30 comparisons saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
