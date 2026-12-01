
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "train.parquet"

TOKENIZER_FILE = BASE_DIR / "tokenizer" / "linguaai_bpe.model"

BATCH_SIZE = 10000

# Provisional limits to evaluate, not final decisions
LENGTH_LIMITS = [128, 256]


# ==========================================
# 2. TOKENIZER INITIALIZATION
# ==========================================

tokenizer = spm.SentencePieceProcessor(
    model_file=str(TOKENIZER_FILE)
)


# ==========================================
# 3. TOKEN LENGTH ANALYSIS
# ==========================================

def analyze_token_lengths():

    parquet_file = pq.ParquetFile(DATA_FILE)

    total_pairs = parquet_file.metadata.num_rows

    # Preallocate compact arrays instead of Python lists
    english_lengths = np.zeros(total_pairs, dtype=np.int32)
    german_lengths = np.zeros(total_pairs, dtype=np.int32)

    index = 0

    print("Starting token-length analysis...")
    print(f"Total translation pairs: {total_pairs:,}")

    for batch in parquet_file.iter_batches(
        batch_size=BATCH_SIZE,
        columns=["en", "de"]
    ):

        english = batch.column("en").to_pylist()
        german = batch.column("de").to_pylist()

        for en, de in zip(english, german):

            # Include BOS and EOS in sequence length
            en_ids = tokenizer.encode(
                en,
                out_type=int,
                add_bos=True,
                add_eos=True
            )

            de_ids = tokenizer.encode(
                de,
                out_type=int,
                add_bos=True,
                add_eos=True
            )

            english_lengths[index] = len(en_ids)
            german_lengths[index] = len(de_ids)

            index += 1

        print(f"Analyzed: {index:,} / {total_pairs:,}")

    if index != total_pairs:
        raise RuntimeError("Unexpected number of analyzed pairs")

    return english_lengths, german_lengths


# ==========================================
# 4. STATISTICAL REPORT
# ==========================================

def print_statistics(name, lengths):

    print(f"\n========== {name} ==========")

    for percentile in [50, 90, 95, 99]:

        value = np.percentile(lengths, percentile)

        print(f"P{percentile}: {value:.2f}")

    print(f"Maximum: {lengths.max():,}")


def print_pair_filter_report(english, german):

    pair_lengths = np.maximum(english, german)

    print("\n========== PAIR LENGTH FILTER REPORT ==========")

    for limit in LENGTH_LIMITS:

        removed = np.sum(pair_lengths > limit)
        retained = len(pair_lengths) - removed

        print(f"\nMAX_LENGTH = {limit}")
        print(f"Pairs removed:  {removed:,}")
        print(f"Pairs retained: {retained:,}")
        print(f"Retention:      {retained / len(pair_lengths) * 100:.2f}%")


# ==========================================
# 5. MAIN
# ==========================================

if __name__ == "__main__":

    english_lengths, german_lengths = analyze_token_lengths()

    print_statistics("ENGLISH TOKEN LENGTHS", english_lengths)

    print_statistics("GERMAN TOKEN LENGTHS", german_lengths)

    print_pair_filter_report(
        english_lengths,
        german_lengths
    )
