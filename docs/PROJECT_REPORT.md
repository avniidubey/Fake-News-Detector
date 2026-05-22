# Project Report: Fake News Detection System using NLP and Machine Learning

**Submitted for:** Academic / College Project  
**Technology:** Python, scikit-learn, NLTK, Streamlit  

---

## Abstract

The proliferation of misinformation on digital platforms poses serious risks to public discourse and decision-making. This project presents an automated **Fake News Detection System** that classifies news articles as real or fake using Natural Language Processing (NLP) and Machine Learning (ML). Text is preprocessed through tokenization, stopword removal, and lemmatization, then converted to numerical features using TF-IDF. Six traditional classifiers are trained and compared; the best model is deployed in a Streamlit web application for real-time prediction with confidence scores. Optional DistilBERT fine-tuning demonstrates transformer-based approaches. Experimental results show high accuracy on the Kaggle Fake and Real News Dataset, validating the feasibility of automated credibility assessment for educational and research purposes.

---

## 1. Introduction

Social media and online news portals enable rapid information sharing. Unfortunately, false stories can spread faster than verified reporting. Manual fact-checking does not scale. Automated text classification using NLP and ML offers a scalable assistive tool for flagging suspicious content.

This project implements a complete pipeline from raw CSV data to an interactive web interface, suitable for demonstration, coursework, and portfolio presentation.

---

## 2. Problem Statement

Given the full text (and title) of a news article, determine whether it is **fake** or **real**. The problem is formulated as **binary text classification** with imbalanced-class considerations and high-dimensional sparse features typical of bag-of-words and TF-IDF representations.

---

## 3. Objectives

1. Load and merge fake/real news datasets with correct labels
2. Implement reusable NLP preprocessing
3. Extract features using TF-IDF
4. Train and compare multiple ML algorithms
5. Evaluate using accuracy, precision, recall, F1, and confusion matrix
6. Save and load models for inference
7. Build a Streamlit UI for real-time prediction
8. Generate visualizations (charts, word clouds)
9. Document deployment and future enhancements

---

## 4. Literature Review

Research in fake news detection spans:

- **Lexical methods:** Keyword and style-based features (sensational language)
- **Semantic methods:** Word embeddings (Word2Vec, GloVe)
- **Deep learning:** CNN/LSTM on text sequences
- **Transformers:** BERT, RoBERTa for contextual representations

Studies (e.g., Shu et al., 2017; Zhou et al., 2019) show that combining linguistic cues with supervised learning achieves strong results on benchmark datasets. TF-IDF with linear models remains a strong baseline for educational projects due to interpretability and speed.

---

## 5. Methodology

### 5.1 Data Collection

Dataset: **Fake and Real News Dataset** (Kaggle)  
Files: `Fake.csv`, `True.csv`  
Labels: Fake = 0, Real = 1  
Fields used: `title`, `text`

### 5.2 Preprocessing

1. Lowercasing  
2. URL/email removal  
3. Punctuation and number removal  
4. Tokenization (NLTK)  
5. Stopword removal  
6. Lemmatization  
7. Whitespace normalization  

### 5.3 Feature Extraction

**TF-IDF Vectorizer** with:
- `max_features=10000`
- `ngram_range=(1, 2)`
- Document frequency thresholds

### 5.4 Models

| # | Algorithm |
|---|-----------|
| 1 | Logistic Regression |
| 2 | Multinomial Naive Bayes |
| 3 | Random Forest |
| 4 | Decision Tree |
| 5 | Linear SVM |
| 6 | Passive Aggressive Classifier |

Optional: **DistilBERT** (Hugging Face)

### 5.5 Evaluation

- 80/20 stratified train-test split  
- Metrics: Accuracy, Precision, Recall, F1  
- Confusion matrix heatmap  
- Model comparison bar chart  

---

## 6. System Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  CSV Data   │────▶│ Preprocessing │────▶│   TF-IDF    │
│ Fake/True   │     │    (NLTK)     │     │ Vectorizer  │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                 │
                    ┌────────────────────────────┼────────────────────────────┐
                    ▼                            ▼                            ▼
              ┌──────────┐              ┌──────────────┐              ┌─────────────┐
              │ ML Models│              │  Evaluation  │              │  Streamlit  │
              │ Training │              │   Metrics    │              │     UI      │
              └────┬─────┘              └──────────────┘              └──────▲──────┘
                   │                                                          │
                   └──────────────────▶ joblib .pkl ──────────────────────────┘
```

---

## 7. Algorithms Used

- **Logistic Regression:** Linear decision boundary; fast baseline  
- **Naive Bayes:** Probabilistic; works well with sparse counts  
- **Random Forest:** Ensemble of trees; reduces overfitting  
- **Decision Tree:** Interpretable rules; prone to overfitting alone  
- **Linear SVM:** Maximum margin classifier in high dimensions  
- **Passive Aggressive:** Online learning; strong on text streams  
- **DistilBERT (optional):** Pre-trained transformer fine-tuned for binary classification  

---

## 8. Dataset Description

| Attribute | Description |
|-----------|-------------|
| Source | Kaggle |
| Classes | 2 (Fake, Real) |
| Features | title, text, subject, date |
| Size | ~44K+ articles combined (full dataset) |
| Label 0 | Fake news |
| Label 1 | Real news |

---

## 9. Model Training

Training executed via `python main.py --train` or Streamlit **Train Models** page. Default sample size: 8000 rows (configurable). Best model selected by **highest F1 score** on test set. Artifacts saved to `models/` and plots to `outputs/figures/`.

---

## 10. Results and Analysis

Typical outcomes on sufficient sample sizes:

- Passive Aggressive and Linear SVM often achieve **>97% accuracy**
- Naive Bayes performs well with TF-IDF sparse features
- Decision Tree may overfit without depth limits
- DistilBERT can improve contextual understanding but requires GPU/time

**Confusion matrix** reveals false positives (real labeled fake) and false negatives (fake labeled real). Minimizing both is important for trust in deployment.

---

## 11. Advantages

- End-to-end modular codebase  
- Multiple model comparison  
- Beginner-friendly documentation  
- Interactive Streamlit dashboard  
- Reproducible training script  
- Optional advanced transformer path  

---

## 12. Limitations

- English-only preprocessing  
- Dataset bias (sources, time period)  
- Cannot verify factual claims—only statistical patterns  
- Adversarial rewrites may evade classifiers  
- BERT training heavy on CPU  

---

## 13. Future Scope

- Multi-lingual models (mBERT)  
- Source credibility graph features  
- Real-time news API feeds  
- Explainable AI in UI (LIME/SHAP)  
- Human-in-the-loop review workflow  
- Mobile app integration  

---

## 14. Conclusion

This project successfully demonstrates fake news detection using classical NLP and ML techniques, with optional deep learning extension. The system achieves strong classification metrics on standard datasets and provides an accessible web interface for end users. It serves as a solid foundation for academic submission and further research in computational journalism and misinformation studies.

---

## 15. References

1. Kaggle — Fake and Real News Dataset  
2. Bird, S., Klein, E., Loper, E. — *Natural Language Processing with Python* (NLTK)  
3. Pedregosa et al. — scikit-learn: Machine Learning in Python (JMLR 2011)  
4. Devlin et al. — BERT: Pre-training of Deep Bidirectional Transformers (NAACL 2019)  
5. Sanh et al. — DistilBERT, a distilled version of BERT (2019)  
6. Shu, K. et al. — Fake News Detection on Social Media (ACM SIGKDD Explorations, 2017)  
7. Streamlit Documentation — https://docs.streamlit.io  

---

*End of Report*
