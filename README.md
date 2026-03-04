# SBERT-Based Plagiarism Detection System

This project implements a semantic plagiarism detection system using Natural Language Processing and transformer-based embeddings. The system detects plagiarism by comparing the semantic similarity between two text inputs.

Instead of relying only on keyword matching, the system uses Sentence-BERT (SBERT) embeddings to capture contextual meaning and identify paraphrased or semantically similar content.

---

## Features

- Semantic plagiarism detection using Sentence-BERT
- Cosine similarity based text comparison
- Logistic Regression classifier for plagiarism prediction
- Interactive Streamlit web interface
- Real-time similarity score and classification output

---

## Technologies Used

- Python
- Sentence Transformers (SBERT)
- Scikit-learn
- Pandas & NumPy
- Streamlit
- Joblib

---

## System Architecture

1. User inputs two text paragraphs
2. Texts are converted into sentence embeddings using SBERT
3. Cosine similarity is calculated between embeddings
4. Logistic Regression classifier predicts plagiarism
5. Streamlit interface displays similarity score and result

---

## Project Structure

```
SBERT-Plagiarism-Detection
│
├── app.py              # Streamlit web application
├── train_model.py      # Model training pipeline
├── requirements.txt    # Required Python libraries
└── README.md           # Project documentation
```

---

## Dataset

The model is trained using a plagiarism detection dataset containing sentence pairs labeled as plagiarized or original. The dataset includes:

- text1 – original sentence
- text2 – compared sentence
- label – 1 (plagiarized) or 0 (original)

---

## How to Run the Project

### 1 Install dependencies

```bash
pip install -r requirements.txt
```

### 2 Train the model

```bash
python train_model.py
```

### 3 Run the Streamlit application

```bash
streamlit run app.py
```

---

## Example Output

The application returns:

- Similarity score between the two texts
- Classification result indicating whether plagiarism is detected

Example:

Similarity Score: 0.91  
Result: Texts appear plagiarized or heavily paraphrased.

---

## Future Improvements

- Support batch plagiarism checking
- Deploy the application online
- Improve model performance using larger datasets
- Add multilingual plagiarism detection

---

## Authors

Sindhuja R  
B.Tech Computer Science (AI)  
Karunya Institute of Technology and Sciences
