
import pyarrow.parquet as pq
import sentencepiece as spm
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "train.parquet"

TOKENIZER_DIR = BASE_DIR / "tokenizer"

VOCAB_SIZE = 8000

MODEL_PREFIX = TOKENIZER_DIR / "linguaai_bpe"

SPECIAL_TOKENS = {
    "pad_id": 0,
    "unk_id": 1,
    "bos_id": 2,
    "eos_id": 3,
}


# ==========================================
# 2. PREPARE TOKENIZER CORPUS
# ==========================================


def prepare_tokenizer_corpus():
    """
    Prepare a combined English-German corpus
    using memory-efficient Parquet batches.
    """

    print("Preparing tokenizer corpus...")

    parquet_file = pq.ParquetFile(DATA_FILE)

    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)

    corpus_file = TOKENIZER_DIR / "tokenizer_corpus.txt"

    total_english = 0
    total_german = 0

    with open(corpus_file, "w", encoding="utf-8") as file:

        for batch in parquet_file.iter_batches(
            batch_size=10000,
            columns=["en", "de"]
        ):

            english = batch.column("en").to_pylist()
            german = batch.column("de").to_pylist()

            for en, de in zip(english, german):

                file.write(en + "\n")
                file.write(de + "\n")

            total_english += len(english)
            total_german += len(german)

            print(
                f"Processed: {total_english:,} translation pairs"
            )

    print("\n========== CORPUS REPORT ==========")
    print(f"English sentences: {total_english:,}")
    print(f"German sentences:  {total_german:,}")
    print(f"Total sentences:   {total_english + total_german:,}")
    print(f"Corpus saved: {corpus_file}")

    return corpus_file

# ==========================================
# 3. TRAIN SENTENCEPIECE BPE
# ==========================================

def train_tokenizer(corpus_file):

    print("\nTraining SentencePiece BPE tokenizer...")

    spm.SentencePieceTrainer.train(
        input=str(corpus_file),
        model_prefix=str(MODEL_PREFIX),
        vocab_size=VOCAB_SIZE,
        model_type="bpe",
        character_coverage=0.9995,
        pad_id=SPECIAL_TOKENS["pad_id"],
        unk_id=SPECIAL_TOKENS["unk_id"],
        bos_id=SPECIAL_TOKENS["bos_id"],
        eos_id=SPECIAL_TOKENS["eos_id"],
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        shuffle_input_sentence=True,
        input_sentence_size=0,
        num_threads=4,
    )

    print("\nTokenizer training completed!")


# ==========================================
# 4. MAIN
# ==========================================

if __name__ == "__main__":

    corpus_file = prepare_tokenizer_corpus()

    train_tokenizer(corpus_file)
