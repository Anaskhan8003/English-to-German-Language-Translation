
import streamlit as st
from inference import TranslationModel

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="LinguaAI | English to German",
    page_icon="🌍",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #101522;
    color: #f1f5f9;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

.hero {
    text-align: center;
    padding: 30px 10px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
}

.hero p {
    color: #a5b4fc;
    font-size: 17px;
}

.info-card {
    background: #1b2537;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}

.info-card h4 {
    color: #94a3b8;
    margin-bottom: 5px;
}

.info-card p {
    color: white;
    font-size: 17px;
    font-weight: 600;
    margin: 0;
}

textarea {
    border-radius: 12px !important;
}

.stButton button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 45px;
}

.footer {
    text-align: center;
    color: #94a3b8;
    padding: 30px 0 10px 0;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_translator():
    return TranslationModel()


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🌍 LinguaAI</h1>
    <p>English → German Neural Machine Translation</p>
    <p>Translate naturally with a Transformer built from scratch.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- MODEL STATUS ----------------

try:
    translator = load_translator()
    st.success(
        f"Model ready · Running on {str(translator.device).upper()}"
    )
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ---------------- MODEL INFORMATION ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h4>Architecture</h4>
        <p>Transformer</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h4>Framework</h4>
        <p>PyTorch</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h4>Tokenizer</h4>
        <p>SentencePiece BPE</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")


# ---------------- TRANSLATION INTERFACE ----------------

st.subheader("Translation Workspace")

left, right = st.columns(2)

with left:
    st.markdown("#### 🇬🇧 English")
    sentence = st.text_area(
        "English input",
        placeholder="Enter your English sentence here...",
        height=220,
        label_visibility="collapsed",
        key="english_input"
    )

with right:
    st.markdown("#### 🇩🇪 German")
    if "translation" not in st.session_state:
        st.session_state.translation = ""

    if st.session_state.translation:
        st.code(st.session_state.translation, language=None)
    else:
        st.info("Your German translation will appear here.")


# ---------------- BUTTONS ----------------

translate_col, clear_col = st.columns([3, 1])

with translate_col:
    translate_clicked = st.button(
        "🌍 Translate to German",
        type="primary",
        use_container_width=True
    )

with clear_col:
    clear_clicked = st.button(
        "Clear",
        use_container_width=True
    )

if clear_clicked:
    st.session_state.translation = ""
    st.session_state.english_input = ""
    st.rerun()

if translate_clicked:
    if not sentence.strip():
        st.warning("Please enter an English sentence.")
    else:
        with st.spinner("Translating your sentence..."):
            try:
                result = translator.translate(sentence)
                st.session_state.translation = result
                st.rerun()
            except Exception as e:
                st.error(f"Translation failed: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<div class="footer">
    <b>LinguaAI</b> · English-to-German Neural Machine Translation
    <br><br>
    Built with Python · PyTorch · Transformer · Streamlit
</div>
""", unsafe_allow_html=True)
