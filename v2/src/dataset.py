from pathlib import Path

import torch
import pyarrow.parquet as pq

from torch.utils.data import Dataset, DataLoader


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed"

TRAIN_FILE = (
    DATA_DIR / "train_tokenized" / "train.parquet"
)

VALIDATION_FILE = DATA_DIR / "validation_clean.parquet"

TEST_FILE = DATA_DIR / "test_clean.parquet"


PAD_ID = 0
BOS_ID = 2
EOS_ID = 3

BATCH_SIZE = 32

# ==========================================
# 2. TRANSLATION DATASET
# ==========================================

class TranslationDataset(Dataset):

    def __init__(self, file_path):
        """
        Load tokenized translation data from Parquet.
        """

        self.file_path = Path(file_path)

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        print(f"Loading dataset: {self.file_path.name}")

        # Read tokenized columns into memory using Arrow
        table = pq.read_table(
            self.file_path,
            columns=["src_ids", "tgt_ids"]
        )

        self.src_data = table.column("src_ids")
        self.tgt_data = table.column("tgt_ids")

        print(f"Dataset loaded: {len(self):,} examples")

    def __len__(self):
        """Return the total number of translation pairs."""

        return len(self.src_data)

    def __getitem__(self, index):
        """Return one English-German translation pair."""

        src_ids = self.src_data[index].as_py()
        tgt_ids = self.tgt_data[index].as_py()

        return {
            "src_ids": src_ids,
            "tgt_ids": tgt_ids
        }

    # ==========================================
# 3. DYNAMIC PADDING
# ==========================================

from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch):
    """Create dynamically padded translation batches."""

    src_sequences = [
        torch.tensor(item["src_ids"], dtype=torch.long)
        for item in batch
    ]

    tgt_sequences = [
        torch.tensor(item["tgt_ids"], dtype=torch.long)
        for item in batch
    ]

    # Dynamic padding
    src_ids = pad_sequence(
        src_sequences,
        batch_first=True,
        padding_value=PAD_ID
    )

    tgt_ids = pad_sequence(
        tgt_sequences,
        batch_first=True,
        padding_value=PAD_ID
    )

    # Teacher forcing: shift target by one position
    decoder_input = tgt_ids[:, :-1]
    decoder_target = tgt_ids[:, 1:]

    # Padding masks
    src_padding_mask = src_ids.eq(PAD_ID)

    decoder_padding_mask = decoder_input.eq(PAD_ID)

    target_padding_mask = decoder_target.eq(PAD_ID)

    return {
        "src_ids": src_ids,
        "decoder_input": decoder_input,
        "decoder_target": decoder_target,
        "src_padding_mask": src_padding_mask,
        "decoder_padding_mask": decoder_padding_mask,
        "target_padding_mask": target_padding_mask
    }

# ==========================================
# 4. CREATE DATALOADER
# ==========================================

def create_dataloader(
    file_path,
    batch_size=BATCH_SIZE,
    shuffle=False
):
    """Create a PyTorch DataLoader for translation data."""

    dataset = TranslationDataset(file_path)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return dataloader

# ==========================================
# 5. TEST DATA PIPELINE
# ==========================================

if __name__ == "__main__":

    train_loader = create_dataloader(
        TRAIN_FILE,
        shuffle=True
    )

    validation_loader = create_dataloader(
        VALIDATION_FILE,
        shuffle=False
    )

    test_loader = create_dataloader(
        TEST_FILE,
        shuffle=False
    )

    # Inspect one training batch
    batch = next(iter(train_loader))

    print("\n========== TRAINING BATCH ==========")

    for key, value in batch.items():
        print(f"{key}: {value.shape} | {value.dtype}")

    print("\nDecoder input (German):")
    print(batch["decoder_input"][0])

    print("\nDecoder target (German):")
    print(batch["decoder_target"][0])

    print("\nDecoder padding mask:")
    print(batch["decoder_padding_mask"][0])

    print("\nTarget padding mask:")
    print(batch["target_padding_mask"][0])