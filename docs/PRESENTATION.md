# PowerPoint Presentation — Fake News Detection System

Copy each slide into PowerPoint/Google Slides. Use project screenshots in slides 11–12.

---

## Slide 1 — Title

**Fake News Detection System**  
Using NLP and Machine Learning  

Your Name | Department | Date  

---

## Slide 2 — Introduction

- Misinformation spreads rapidly online  
- Manual verification does not scale  
- NLP + ML can assist automated classification  
- Project goal: REAL vs FAKE news detection  

---

## Slide 3 — Problem Statement

- Input: News article (title + text)  
- Output: Binary label — Fake (0) or Real (1)  
- Challenge: High-dimensional text, subtle linguistic cues  

---

## Slide 4 — Objectives

1. Build NLP preprocessing pipeline  
2. Train multiple ML models  
3. Compare performance metrics  
4. Deploy Streamlit web application  
5. Visualize results and word patterns  

---

## Slide 5 — Technology Stack

| Component | Tool |
|-----------|------|
| Language | Python |
| NLP | NLTK |
| ML | scikit-learn |
| UI | Streamlit |
| Viz | Matplotlib, Seaborn, WordCloud |
| Advanced | Hugging Face Transformers |

---

## Slide 6 — Dataset

- **Source:** Kaggle — Fake and Real News Dataset  
- **Files:** Fake.csv, True.csv  
- **Labels:** Fake=0, Real=1  
- **Fields:** title, text, subject, date  

---

## Slide 7 — NLP Pipeline

```
Raw Text → Lowercase → Remove URLs/numbers
→ Tokenize → Stopwords → Lemmatize → TF-IDF
```

---

## Slide 8 — Machine Learning Models

1. Logistic Regression  
2. Naive Bayes  
3. Random Forest  
4. Decision Tree  
5. Linear SVM  
6. Passive Aggressive  
7. (Optional) DistilBERT  

---

## Slide 9 — Results

- Best model selected by F1 score  
- Typical accuracy: 95–99% (dataset dependent)  
- Show comparison table from `model_comparison.csv`  

---

## Slide 10 — Accuracy Comparison

Insert bar chart: `outputs/figures/model_accuracy.png`  

Key takeaway: Ensemble/linear models perform strongly on TF-IDF features  

---

## Slide 11 — Screenshots

1. Streamlit Home dashboard  
2. Prediction screen with confidence bar  
3. Confusion matrix heatmap  

---

## Slide 12 — System Demo

Live demo flow:  
1. Paste article text  
2. Click "Check News"  
3. Display REAL/FAKE + confidence  

---

## Slide 13 — Future Scope

- Multi-language support  
- News API integration  
- Explainable AI (LIME/SHAP)  
- Cloud deployment at scale  

---

## Slide 14 — Conclusion

- Built complete fake news detection pipeline  
- Achieved strong ML metrics  
- Delivered user-friendly Streamlit app  
- Ready for portfolio and further research  

---

## Slide 15 — Thank You

**Questions?**  

Contact / GitHub / Demo link  

---

*Design tip: Use dark blue + purple gradient theme to match Streamlit app.*
