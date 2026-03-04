import streamlit as st
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ===============================
# 1️⃣ Load Model & Encoder
# ===============================
@st.cache_resource
def load_model():
    model = joblib.load("models/sbert_model.pkl")
    encoder = SentenceTransformer("models/sbert_encoder")
    return model, encoder

clf, sbert = load_model()

# ===============================
# 2️⃣ Page Config & Custom Style
# ===============================
st.set_page_config(page_title="SBERT Plagiarism Detector", layout="centered")

st.markdown("""
    <style>
    /* Page background */
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #e8f0ff 0%, #fdfbff 100%);
        color: #1c1c1c;
        font-family: 'Poppins', sans-serif;
    }

    /* Main title */
    .main-title {
        text-align: center;
        color: #2c3e50;
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.5em;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        color: #6c757d;
        font-size: 1rem;
        margin-bottom: 2em;
    }

    /* Text areas */
    .stTextArea textarea {
        border-radius: 15px !important;
        border: 1.5px solid #cfd8dc !important;
        box-shadow: 0px 2px 6px rgba(0,0,0,0.05);
        transition: all 0.2s ease-in-out;
    }

    .stTextArea textarea:focus {
        border-color: #6a8efb !important;
        box-shadow: 0px 2px 10px rgba(106,142,251,0.3);
    }

    /* Button styling */
    div.stButton > button {
        background: linear-gradient(90deg, #6a8efb, #4e9af1);
        color: white;
        border-radius: 12px;
        border: none;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
        transition: 0.3s ease-in-out;
        width: 100%;
    }

    div.stButton > button:hover {
        background: linear-gradient(90deg, #557ae8, #3785e4);
        transform: scale(1.02);
    }

    /* Result cards */
    .result-box {
        background: white;
        border-radius: 16px;
        padding: 20px;
        margin-top: 25px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }

    .example-box {
        background: #f8f9fc;
        border-left: 4px solid #6a8efb;
        padding: 12px 18px;
        border-radius: 8px;
        margin-top: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ===============================
# 3️⃣ Main Content
# ===============================
st.markdown('<div class="main-title">🧠 SBERT-Based Plagiarism Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Compare two texts and detect potential plagiarism or paraphrasing instantly.</div>', unsafe_allow_html=True)

text1 = st.text_area("✏️ Text 1", placeholder="Enter the first paragraph here...", height=150)
text2 = st.text_area("📄 Text 2", placeholder="Enter the second paragraph here...", height=150)

# ===============================
# 4️⃣ Detection Logic
# ===============================
if st.button("🔍 Check Similarity"):
    if not text1.strip() or not text2.strip():
        st.warning("⚠️ Please fill in both text boxes.")
    else:
        emb1 = sbert.encode([text1], convert_to_numpy=True)
        emb2 = sbert.encode([text2], convert_to_numpy=True)
        sim_score = cosine_similarity(emb1, emb2)[0][0]
        pred = clf.predict([[sim_score]])[0]

        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.subheader("📊 Results")
        st.write(f"**Similarity Score:** `{sim_score:.4f}`")

        if pred == 1:
            st.error("🚨 This text pair appears **plagiarized or heavily paraphrased.**")
        else:
            st.success("✅ The texts appear **original and distinct.**")
        st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# 5️⃣ Example Prompts
# ===============================
with st.expander("💡 Try Example Texts"):
    st.markdown("""
<div class="example-box">
<b>Example 1:</b><br>
Text 1: The sun rises in the east and sets in the west.<br>
Text 2: The sun sets in the west and rises in the east.
</div>

<div class="example-box">
<b>Example 2:</b><br>
Text 1: Artificial intelligence is transforming global industries.<br>
Text 2: AI is reshaping how businesses work around the world.
</div>

<div class="example-box">
<b>Example 3:</b><br>
Text 1: A cat is sleeping on the couch.<br>
Text 2: The airplane took off from the runway.
</div>
""", unsafe_allow_html=True)
