# Interview Questions & Answers — Fake News Detection Project

---

## Python

**Q1: How do you structure this project?**  
**A:** Modular layout — `src/` for logic (preprocess, train, predict), `app/` for Streamlit, `data/` for CSVs, `models/` for saved artifacts. `main.py` is the CLI entry point.

**Q2: How do you handle missing dataset files?**  
**A:** `dataset_exists()` checks paths; training raises `FileNotFoundError` with Kaggle download instructions. Sample generator script exists for demos.

**Q3: Why use `pathlib`?**  
**A:** Cross-platform paths, readable joins, and easy directory creation with `mkdir(parents=True)`.

---

## NLP

**Q4: What preprocessing steps did you apply?**  
**A:** Lowercasing, URL/email removal, punctuation/number removal, tokenization, stopword removal, lemmatization, and whitespace normalization.

**Q5: Why lemmatization over stemming?**  
**A:** Lemmatization returns dictionary words (e.g., "running" → "run"), improving interpretability and often classification quality vs aggressive stemming.

**Q6: What is TF-IDF?**  
**A:** Term Frequency-Inverse Document Frequency weights terms by importance in a document relative to the corpus. Rare but discriminative words get higher scores.

**Q7: Why bi-grams in TF-IDF?**  
**A:** Captures two-word phrases ("breaking news") that unigrams miss, improving context for classification.

---

## Machine Learning

**Q8: Why compare multiple models?**  
**A:** Different algorithms have different biases/variance and speed. Comparison ensures we pick the best F1 on our held-out test set.

**Q9: Why Passive Aggressive works well on text?**  
**A:** Designed for large-scale text with sparse features; updates weights aggressively on misclassified examples — effective with TF-IDF.

**Q10: How do you handle class imbalance?**  
**A:** Stratified train-test split preserves label ratios. Can extend with `class_weight` in sklearn if needed.

**Q11: What is the confusion matrix?**  
**A:** Table of TP, TN, FP, FN. Shows whether we confuse fake for real or vice versa — critical for trust.

**Q12: Difference between precision and recall?**  
**A:** Precision = of predicted fake, how many are actually fake. Recall = of all actual fake, how many we caught. F1 balances both.

---

## Streamlit

**Q13: Why Streamlit?**  
**A:** Fast Python-native UI for ML demos — no separate frontend stack. Ideal for college projects and prototypes.

**Q14: How does session state work here?**  
**A:** Stores `predictor` and `dark_mode` across reruns so the loaded model persists while navigating pages.

**Q15: How do you show confidence?**  
**A:** `predict_proba` when available; for SVM, map `decision_function` through sigmoid to pseudo-probabilities; display `st.progress` bar.

---

## Model Evaluation

**Q16: Why F1 for model selection?**  
**A:** Harmonic mean of precision and recall — better than accuracy alone when classes or error costs differ.

**Q17: What is data leakage and how do you avoid it?**  
**A:** Leakage = test info in training. We fit TF-IDF only inside sklearn `Pipeline` on training fold, then evaluate on unseen test text.

---

## Architecture

**Q18: Explain the prediction flow.**  
**A:** User text → `preprocess_text()` → TF-IDF transform (in saved pipeline) → classifier → label + probabilities → UI.

**Q19: Why save the whole pipeline?**  
**A:** Ensures identical vectorization at inference — same vocabulary and IDF stats as training.

---

## Deployment

**Q20: How to deploy on Streamlit Cloud?**  
**A:** Push to GitHub, point main file to `app/streamlit_app.py`, include `requirements.txt`. Pre-train model or train in-app with small sample.

**Q21: Render vs Railway?**  
**A:** Both run containerized Python web services. Set start command to Streamlit with `$PORT` and `0.0.0.0`. Railway often simpler UX; Render has free static/web tiers.

---

## Explainability

**Q22: Can ML explain why text was flagged fake?**  
**A:** LIME highlights word contributions locally. SHAP gives Shapley values for features. Implemented optionally in `src/explain.py`.

**Q23: Limitations of black-box explanations?**  
**A:** Local explanations may not generalize; correlated words can distort importance; users may over-trust visual highlights.

---

## Advanced

**Q24: How does BERT differ from TF-IDF + LR?**  
**A:** BERT learns contextual embeddings from pre-training; TF-IDF is sparse bag-of-words. BERT captures semantics and negation better but needs more compute.

**Q25: How would you improve production readiness?**  
**A:** API layer (FastAPI), model versioning, monitoring drift, A/B tests, human review queue, rate limiting, and adversarial robustness testing.

---

## Beginner Quick-Fire

| Term | One-line answer |
|------|-----------------|
| NLP | Teaching computers to understand human language |
| Tokenization | Splitting text into words/tokens |
| Stopwords | Common words (the, is) removed as low signal |
| joblib | Efficient serialization for sklearn models |
| Stratify | Keep class ratio in train/test splits |

---

*Practice explaining the demo end-to-end in under 3 minutes for viva exams.*
