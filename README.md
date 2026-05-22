# Fake News Detection System using NLP and Machine Learning

An end-to-end Python project that classifies news articles as **REAL** or **FAKE** using Natural Language Processing (NLP) and Machine Learning (ML), with a professional **Streamlit** web dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/sklearn-ML-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

---

## Project Overview

Misinformation spreads rapidly online. This system helps detect potentially fake news by:

1. Loading and merging the Kaggle Fake/Real news dataset
2. Cleaning and preprocessing text (tokenization, stopwords, lemmatization)
3. Vectorizing text with **TF-IDF**
4. Training and comparing **6 ML models**
5. Serving real-time predictions via a **Streamlit** UI

---

## Features

- Data loading, cleaning, and label creation (Fake=0, Real=1)
- Full NLP preprocessing pipeline
- TF-IDF vectorization
- Model training: Logistic Regression, Naive Bayes, Random Forest, Decision Tree, SVM, Passive Aggressive
- Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix
- Model comparison table and bar charts
- WordClouds for fake vs real news
- Model save/load with joblib
- Streamlit dashboard with dark mode, predictions, and confidence bar
- Optional **DistilBERT** transformer model
- URL article fetch (bonus)
- Deployment guides for Streamlit Cloud, Hugging Face, Render, Railway
- College report, presentation outline, and interview Q&A in `docs/`

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ |
| ML/NLP | scikit-learn, NLTK |
| Visualization | Matplotlib, Seaborn, WordCloud |
| Web UI | Streamlit |
| Advanced (optional) | Hugging Face Transformers, PyTorch |
| Explainability (optional) | LIME, SHAP |

---

## Project Structure

```
fake-news-detection/
├── data/                  # Fake.csv, True.csv (not in git)
├── models/                # Trained model + metrics
├── notebooks/             # training.ipynb
├── app/                   # streamlit_app.py
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   ├── predict.py
│   ├── utils.py
│   └── explain.py
├── scripts/               # sample data generator
├── docs/                  # report, deployment, PPT, interview
├── outputs/figures/       # generated plots
├── requirements.txt
├── main.py
└── README.md
```

---

## Installation

```bash
# Clone or download project
cd fake-news-detection

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies (core app only)
pip install -r requirements.txt

# Optional: BERT, Jupyter, SHAP/LIME
pip install -r requirements-optional.txt

# Download NLTK data (auto on first run, or manual)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

---

## Dataset

**Source:** [Fake and Real News Dataset (Kaggle)](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

1. Download `Fake.csv` and `True.csv`
2. Place them in the `data/` folder

**Quick test (small sample only):**

```bash
python scripts/generate_sample_data.py
```

---

## How to Run

### 1. Train models

```bash
python main.py --train
# or with options
python main.py --train --sample-size 8000 --train-bert
```

### 2. Launch Streamlit app

```bash
python -m streamlit run app/streamlit_app.py
# or
python main.py --app
```

On Windows, if `streamlit` is not recognized as a command, always use `python -m streamlit` instead.

### 3. Predict from Python

```python
from src.predict import predict_news

result = predict_news("Your news article text here...")
print(result["label_name"], result["confidence"])
```

---

## Sample Output

After training you will see:

- `models/fake_news_model.pkl` — best model pipeline
- `models/metrics.json` — all model scores
- `models/model_comparison.csv` — comparison table
- `outputs/figures/` — accuracy bar chart, confusion matrix, word clouds

**Example metrics table:**

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|-----|
| Passive Aggressive | ~0.99 | ~0.99 | ~0.99 | ~0.99 |
| Logistic Regression | ~0.98 | ... | ... | ... |

*(Scores depend on sample size and hardware.)*

---

## Screenshots

Add screenshots after running the app:

1. **Home** — dashboard with metrics cards
2. **Predict News** — REAL/FAKE result with confidence bar
3. **Visualizations** — confusion matrix and word clouds
4. **Performance** — model comparison chart

Save images to `docs/screenshots/` for your report.

---

## Deployment

See **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** for:

- Streamlit Cloud
- Hugging Face Spaces
- Render
- Railway

---

## Documentation (College / Portfolio)

| File | Description |
|------|-------------|
| [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) | Full academic project report |
| [docs/PRESENTATION.md](docs/PRESENTATION.md) | PowerPoint slide content |
| [docs/INTERVIEW_QA.md](docs/INTERVIEW_QA.md) | Interview questions & answers |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Cloud deployment steps |

---

## Future Improvements

- Multi-language support
- Real-time news API integration
- SHAP/LIME in Streamlit UI
- Model versioning and A/B testing
- Mobile-friendly PWA
- Larger transformer models (RoBERTa)

---

## License

Educational and portfolio use. Dataset subject to Kaggle terms.

---

## Author

Built for college submission and GitHub portfolio — beginner-friendly, modular, and production-style structure.
