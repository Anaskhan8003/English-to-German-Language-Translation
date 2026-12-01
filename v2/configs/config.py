from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

TRAIN_FILE = DATA_DIR / "train_tokenized" / "train.parquet"
VALIDATION_FILE = DATA_DIR / "validation_clean.parquet"
TEST_FILE = DATA_DIR / "test_clean.parquet"


# Tokenizer
VOCAB_SIZE = 8000
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


# Transformer architecture
D_MODEL = 256
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
D_FF = 1024
DROPOUT = 0.1
MAX_LENGTH = 128


# Training configuration
BATCH_SIZE = 32
EPOCHS = 20
EARLY_STOPPING_PATIENCE = 5
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
NUM_WORKERS = 0


# Hardware
DEVICE = "cuda"
PIN_MEMORY = True
