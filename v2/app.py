
import sys
from pathlib import Path

import streamlit as st
import torch

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
V2_DIR = Path(__file__).resolve().parent
SRC_DIR = V2_DIR / "src"

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SRC_DIR))

from v2.configs.config import (
    VOCAB_SIZE,
    D_MODEL,
    NUM_HEADS,
    NUM_ENCODER_LAYERS,
    NUM_DECODER_LAYERS,
    D_FF,
    MAX_LENGTH,
    DROPOUT,
    PAD_ID,
)

from transformer import Transformer
from inference import Translator

MODEL_PATH = V2_DIR / "artifacts" / "linguaai_v2_model.pth"
TOKENIZER_PATH = V2_DIR / "tokenizer" / "linguaai_bpe.model"


@st.cache_resource
def load_translator():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")

    model = Transformer(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        d_ff=D_FF,
        max_length=MAX_LENGTH,
        dropout=DROPOUT,
        padding_idx=PAD_ID,
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return Translator(
        model=model,
        tokenizer_path=TOKENIZER_PATH,
        device="cpu",
    )


# Page configuration
st.set_page_config(
    page_title="LinguaAI v2",
    page_icon="🌍",
    layout="centered",
)

st.title("🌍 LinguaAI v2")
st.subheader("English → German Neural Machine Translation")

st.markdown(
    """
    Translate English sentences into German using a
    **Transformer model built from scratch with PyTorch**.
    """
)

st.divider()

english_text = st.text_area(
    "Enter English text",
    placeholder="Example: I love learning artificial intelligence.",
    height=150,
)

if st.button("Translate to German", type="primary", use_container_width=True):

    if not english_text.strip():
        st.warning("Please enter an English sentence.")

    else:
        try:
            with st.spinner("Generating German translation..."):
                translator = load_translator()
                german_text = translator.translate(english_text.strip())

            if german_text.strip():
                st.markdown("### German Translation")
                st.text_area(
                    "Output",
                    value=german_text,
                    height=150,
                    disabled=True,
                )
            else:
                st.warning("The model returned an empty translation.")

        except Exception as error:
            st.error(f"Translation failed: {error}")

st.divider()

st.markdown("### About the Model")

col1, col2, col3 = st.columns(3)

col1.metric("Parameters", "9.63M")
col2.metric("Vocabulary", "8,000")
col3.metric("Architecture", "3 + 3 layers")

st.caption(
    "LinguaAI v2 is an experimental research project. "
    "Translation quality is not yet production-grade."
)

st.markdown(
    "[GitHub Repository](https://github.com/Anaskhan8003/"
    "English-to-German-Language-Translation/tree/linguaai-v2)"
)
