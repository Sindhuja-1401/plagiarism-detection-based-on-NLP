# ===========================================
#  SBERT-based Plagiarism Detection Trainer
# ===========================================

# Suppress irrelevant warnings
import warnings
warnings.filterwarnings("ignore")

# --- Patch for CodeCarbonCallback import errors (transformers bug) ---
import importlib.util
try:
    spec = importlib.util.find_spec("transformers.integrations")
    if spec:
        import transformers.integrations
        transformers.integrations.CodeCarbonCallback = None
except Exception:
    pass

# --- Imports ---
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ================================
# STEP 1: Load the dataset
# ================================
DATA_PATH = "train_snli.txt"  # change if your filename differs

print("📂 Loading dataset...")

# The MIT dataset uses tab separation (text1, text2, label)
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["text1", "text2", "label"],
    quoting=3,
    on_bad_lines="skip",
    encoding="utf-8"
)

print("✅ Dataset loaded successfully!")
print(df.head(), "\n")

# ================================
# STEP 2: Clean dataset
# ================================
df = df.dropna(subset=["text1", "text2", "label"])
df["label"] = df["label"].astype(int)
df = df.sample(10000, random_state=42).reset_index(drop=True)
print("⚡ Using a smaller subset for testing —", len(df), "rows")
print(f"🧹 Cleaned dataset — {len(df)} valid rows remaining.\n")

# ================================
# STEP 3: Load Sentence-BERT
# ================================
print("🔍 Loading Sentence-BERT model (all-MiniLM-L6-v2)...")
sbert = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ SBERT model loaded successfully.\n")

# ================================
# STEP 4: Encode text into embeddings
# ================================
print("⚙️ Generating sentence embeddings (this will take a few minutes)...")

emb1 = sbert.encode(df["text1"].tolist(), convert_to_numpy=True, show_progress_bar=True)
emb2 = sbert.encode(df["text2"].tolist(), convert_to_numpy=True, show_progress_bar=True)

# Compute cosine similarity between text pairs
similarity_scores = np.array([
    cosine_similarity([e1], [e2])[0][0] for e1, e2 in zip(emb1, emb2)
]).reshape(-1, 1)

print("✅ Sentence embeddings computed.\n")

# ================================
# STEP 5: Split and Train
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    similarity_scores, df["label"], test_size=0.2, random_state=42
)

clf = LogisticRegression()
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# ================================
# STEP 6: Evaluate
# ================================
acc = accuracy_score(y_test, y_pred)
print("📊 Evaluation Results:")
print(f"Accuracy: {acc:.4f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ================================
# STEP 7: Save the model & encoder
# ================================
os.makedirs("models", exist_ok=True)
joblib.dump(clf, "models/sbert_model.pkl")
sbert.save("models/sbert_encoder")

print("\n✅ Trained model and encoder saved successfully in /models/")
print("🚀 Training complete!")
