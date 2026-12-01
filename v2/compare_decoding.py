import sys
import csv
import random
from pathlib import Path

import torch
import pyarrow.parquet as pq
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "v2" / "src"))

from transformer import Transformer
from inference import Translator
from beam_inference import BeamSearchTranslator

from v2.configs.config import VOCAB_SIZE

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

TEST_FILE = DATA_DIR / "test_raw_clean.parquet"
CHECKPOINT_FILE = BASE_DIR / "checkpoints" / "best_model.pth"
TOKENIZER_FILE = BASE_DIR / "tokenizer" / "linguaai_bpe.model"
OUTPUT_FILE = BASE_DIR / "checkpoints" / "decoding_comparison.csv"

NUM_SAMPLES = 30
SEED = 42


def main():

    data = pq.read_table(TEST_FILE).to_pylist()

    rng = random.Random(SEED)
    samples = rng.sample(data, NUM_SAMPLES)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading Epoch 4 best checkpoint...")

    model = Transformer(vocab_size=VOCAB_SIZE)

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    print("Checkpoint epoch:", checkpoint["epoch"])

    greedy = Translator(
        model=model,
        tokenizer_path=TOKENIZER_FILE,
        device=device
    )

    beam = BeamSearchTranslator(
        model=model,
        tokenizer_path=TOKENIZER_FILE,
        device=device,
        beam_width=4,
        length_penalty=0.6
    )

    results = []

    print("\nRunning greedy decoding...")

    for row in tqdm(samples, desc="Greedy"):
        prediction = greedy.translate(row["en"])

        results.append({
            "source": row["en"],
            "reference": row["de"],
            "greedy": prediction,
            "beam": ""
        })

    print("\nRunning beam search...")

    for item in tqdm(results, desc="Beam search"):
        item["beam"] = beam.translate(item["source"])

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "source",
                "reference",
                "greedy",
                "beam"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========== DECODING COMPARISON ==========")

    for i, item in enumerate(results[:10], 1):
        print(f"\nExample {i}")
        print("EN:     ", item["source"])
        print("REF:    ", item["reference"])
        print("GREEDY: ", item["greedy"])
        print("BEAM:   ", item["beam"])

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
