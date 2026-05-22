"""
Fake News Detection System - Streamlit Web Application
Professional dashboard with dark mode, predictions, and visualizations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Project root on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import FakeNewsPredictor
from src.train_model import FakeNewsTrainer, train_transformer
from src.utils import (
    DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    dataset_exists,
    ensure_directories,
    load_and_merge_dataset,
    load_metrics,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fake News Detection | NLP & ML",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS - modern dashboard + dark mode
# ---------------------------------------------------------------------------
def inject_css(dark: bool = False) -> None:
    bg = "#0e1117" if dark else "#f8f9fc"
    card = "#1a1f2e" if dark else "#ffffff"
    text = "#e8eaed" if dark else "#1a1a2e"
    accent = "#6366f1"
    success = "#22c55e"
    danger = "#ef4444"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
        }}
        .main .block-container {{
            padding-top: 1.5rem;
            max-width: 1200px;
        }}
        .hero-title {{
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(90deg, {accent}, #a855f7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.25rem;
        }}
        .hero-sub {{
            color: {'#9ca3af' if dark else '#64748b'};
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }}
        .metric-card {{
            background: {card};
            border-radius: 12px;
            padding: 1.25rem;
            box-shadow: 0 4px 20px rgba(0,0,0,0.08);
            border: 1px solid {'#2d3748' if dark else '#e2e8f0'};
            text-align: center;
        }}
        .metric-value {{
            font-size: 2rem;
            font-weight: 700;
            color: {accent};
        }}
        .metric-label {{
            font-size: 0.85rem;
            color: {'#9ca3af' if dark else '#64748b'};
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .result-real {{
            background: linear-gradient(135deg, #065f46, #047857);
            color: white;
            padding: 1.5rem;
            border-radius: 16px;
            text-align: center;
            font-size: 1.5rem;
            font-weight: 700;
            animation: fadeIn 0.5s ease;
        }}
        .result-fake {{
            background: linear-gradient(135deg, #991b1b, #dc2626);
            color: white;
            padding: 1.5rem;
            border-radius: 16px;
            text-align: center;
            font-size: 1.5rem;
            font-weight: 700;
            animation: fadeIn 0.5s ease;
        }}
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .stButton > button {{
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.2s;
        }}
        .stButton > button:hover {{
            transform: scale(1.02);
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
        }}
        div[data-testid="stSidebar"] {{
            background: {'#111827' if dark else '#f1f5f9'};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, col) -> None:
    with col:
        st.markdown(
            f"""
            <motion-card class="metric-card">
                <motion-div class="metric-value">{value}</motion-div>
                <motion-div class="metric-label">{label}</motion-div>
            </motion-card>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "predictor" not in st.session_state:
    st.session_state.predictor = FakeNewsPredictor()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/news.png",
        width=64,
    )
    st.markdown("### Navigation")
    page = st.radio(
        "Go to",
        [
            "Home",
            "Dataset Overview",
            "Visualizations",
            "Train Models",
            "Predict News",
            "Performance",
            "About",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.session_state.dark_mode = st.toggle("Dark mode", value=st.session_state.dark_mode)
    st.caption("Fake News Detection v1.0")
    st.caption("NLP + Machine Learning")

inject_css(st.session_state.dark_mode)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<p class="hero-title">Fake News Detection System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Classify news articles as REAL or FAKE using NLP and Machine Learning</p>',
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset_cached(sample: int = 5000):
    if not dataset_exists():
        return None
    return load_and_merge_dataset(sample_size=sample)


def show_home():
    col1, col2, col3, col4 = st.columns(4)
    metrics = load_metrics()
    best = "—"
    acc = "—"
    if metrics:
        best_row = max(metrics.items(), key=lambda x: x[1].get("f1", 0))
        best, acc = best_row[0], f"{best_row[1].get('accuracy', 0)*100:.1f}%"

    metric_card("Best Model", best, col1)
    metric_card("Top Accuracy", acc, col2)
    metric_card("Classes", "2", col3)
    metric_card("Status", "Ready" if st.session_state.predictor.model_loaded() else "Train first", col4)

    st.markdown("---")
    st.markdown("#### Quick Start")
    st.info(
        "1. Download **Fake.csv** and **True.csv** from Kaggle into `data/`\n"
        "2. Go to **Train Models** and run training\n"
        "3. Use **Predict News** to check articles in real time"
    )

    if dataset_exists():
        df = load_dataset_cached(1000)
        if df is not None:
            st.markdown("#### Sample headlines")
            sample = df.sample(3, random_state=1)
            for _, row in sample.iterrows():
                label = "Real" if row["label"] == 1 else "Fake"
                st.write(f"**[{label}]** {row.get('title', 'N/A')[:120]}")


def show_dataset():
    st.subheader("Dataset Overview")
    if not dataset_exists():
        st.error(
            f"Dataset not found in `{DATA_DIR}`. Download from Kaggle:\n\n"
            "[Fake and Real News Dataset](https://www.kaggle.com/datasets/"
            "clmentbisaillon/fake-and-real-news-dataset)"
        )
        st.code("data/Fake.csv\ndata/True.csv", language="text")
        return

    sample_n = st.slider("Sample size for preview", 500, 10000, 3000, 500)
    with st.spinner("Loading dataset..."):
        df = load_and_merge_dataset(sample_size=sample_n)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total articles", len(df))
    c2.metric("Fake (0)", int((df["label"] == 0).sum()))
    c3.metric("Real (1)", int((df["label"] == 1).sum()))

    st.dataframe(df.head(20), use_container_width=True)
    st.markdown("#### Column info")
    st.write(df.dtypes.astype(str).to_frame("dtype"))


def show_visualizations():
    st.subheader("Data Visualizations")
    ensure_directories()

    fig_files = {
        "Model Accuracy": FIGURES_DIR / "model_accuracy.png",
        "Confusion Matrix": FIGURES_DIR / "confusion_matrix.png",
        "Label Distribution": FIGURES_DIR / "label_distribution.png",
        "WordCloud - Fake": FIGURES_DIR / "wordcloud_fake.png",
        "WordCloud - Real": FIGURES_DIR / "wordcloud_real.png",
    }

    if not any(p.exists() for p in fig_files.values()):
        st.warning("Train models first to generate visualizations.")
        return

    cols = st.columns(2)
    for i, (title, path) in enumerate(fig_files.items()):
        if path.exists():
            with cols[i % 2]:
                st.markdown(f"**{title}**")
                st.image(str(path), use_container_width=True)

    if dataset_exists():
        df = load_dataset_cached(3000)
        if df is not None:
            st.markdown("#### Interactive distribution")
            counts = df["label"].value_counts()
            chart_df = pd.DataFrame(
                {"Label": ["Fake", "Real"], "Count": [counts.get(0, 0), counts.get(1, 0)]}
            )
            st.bar_chart(chart_df.set_index("Label"))


def show_training():
    st.subheader("Model Training")
    if not dataset_exists():
        st.error("Dataset required. Add CSV files to data/ folder.")
        return

    sample = st.number_input(
        "Training sample size (balanced: half fake, half real)",
        2000,
        50000,
        20000,
        1000,
    )
    train_bert = st.checkbox("Also train DistilBERT (optional, slower)", value=False)

    if st.button("Start Training", type="primary"):
        with st.spinner("Training models... This may take several minutes."):
            try:
                trainer = FakeNewsTrainer(sample_size=int(sample))
                results = trainer.train_all()
                trainer.save_artifacts()
                st.session_state.predictor = FakeNewsPredictor()

                export = {
                    k: {m: v for m, v in met.items() if m != "report"}
                    for k, met in results.items()
                }
                df = pd.DataFrame(
                    [{"Model": k, **v} for k, v in export.items()]
                ).sort_values("f1_macro", ascending=False)
                st.success(f"Training complete! Best model: **{trainer.best_model_name}**")
                st.dataframe(df.style.format(
                    {"accuracy": "{:.4f}", "precision": "{:.4f}", "recall": "{:.4f}", "f1": "{:.4f}"}
                ), use_container_width=True)

                if train_bert:
                    with st.spinner("Training DistilBERT..."):
                        bert_m = train_transformer(sample_size=min(2000, int(sample)))
                        if bert_m:
                            st.json(bert_m)
            except Exception as e:
                st.error(f"Training failed: {e}")


def show_predict():
    st.subheader("Real-time News Prediction")
    predictor = st.session_state.predictor

    if not predictor.model_loaded():
        st.warning("No trained model found. Train models first or run `python main.py --train`.")

    st.caption(
        "Paste the **full article** (headline + several sentences). "
        "Very short text is often misclassified."
    )
    text = st.text_area(
        "Enter news article (title + body)",
        height=200,
        placeholder="Headline: City council approves 2026 budget\n\nArticle: Officials said funding will go to schools and roads...",
    )

    use_bert = st.checkbox("Use DistilBERT (if trained)", value=False)

    if st.button("Check News", type="primary"):
        if not text.strip():
            st.error("Please enter news content.")
        elif not predictor.model_loaded():
            st.error("Train a model before predicting.")
        else:
            with st.spinner("Analyzing..."):
                try:
                    if use_bert:
                        result = predictor.predict_bert(text)
                        if result is None:
                            st.warning("BERT not available. Using ML model.")
                            result = predictor.predict(text)
                    else:
                        result = predictor.predict(text)

                    is_real = result["label"] == 1
                    css_class = "result-real" if is_real else "result-fake"
                    icon = "✅" if is_real else "⚠️"

                    st.markdown(
                        f'<motion-div class="{css_class}">{icon} {result["label_name"]}</motion-div>',
                        unsafe_allow_html=True,
                    )

                    st.progress(result["confidence"] / 100)
                    st.caption(f"Confidence: **{result['confidence']}%**")

                    c1, c2 = st.columns(2)
                    c1.metric("P(Fake)", f"{result['probability_fake']}%")
                    c2.metric("P(Real)", f"{result['probability_real']}%")

                    with st.expander("Preprocessed text preview"):
                        st.code(result.get("cleaned_preview", "N/A"))

                except Exception as e:
                    st.error(str(e))

    st.markdown("---")
    st.markdown("#### URL analysis (bonus)")
    url = st.text_input("News URL (optional)")
    if url and st.button("Fetch & Analyze URL"):
        try:
            import requests
            from bs4 import BeautifulSoup

            with st.spinner("Fetching article..."):
                resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
                soup = BeautifulSoup(resp.text, "html.parser")
                paragraphs = [p.get_text() for p in soup.find_all("p")[:20]]
                article = " ".join(paragraphs)[:5000]
                if article and predictor.model_loaded():
                    result = predictor.predict(article)
                    st.success(result["label_name"])
                    st.progress(result["confidence"] / 100)
                else:
                    st.warning("Could not extract text from URL.")
        except Exception as e:
            st.error(f"URL fetch failed: {e}")


def show_performance():
    st.subheader("Model Performance Metrics")
    metrics = load_metrics()
    if not metrics:
        st.info("No metrics yet. Train models to see results.")
        return

    df = pd.DataFrame([{"Model": k, **v} for k, v in metrics.items()])
    st.dataframe(
        df.style.format(
            {
                "accuracy": "{:.2%}",
                "precision": "{:.2%}",
                "recall": "{:.2%}",
                "f1": "{:.2%}",
            }
        ),
        use_container_width=True,
    )

    st.bar_chart(df.set_index("Model")[["accuracy", "f1"]])

    cmp_path = MODELS_DIR / "model_comparison.csv"
    if cmp_path.exists():
        st.download_button(
            "Download comparison CSV",
            cmp_path.read_bytes(),
            file_name="model_comparison.csv",
        )


def show_about():
    st.subheader("About This Project")
    st.markdown(
        """
        **Fake News Detection System** uses Natural Language Processing and
        Machine Learning to classify news articles as real or fake.

        **Pipeline:** Data loading → Cleaning → TF-IDF → ML models → Evaluation

        **Models:** Logistic Regression, Naive Bayes, Random Forest, Decision Tree,
        Linear SVM, Passive Aggressive, optional DistilBERT.

        **Tech stack:** Python, scikit-learn, NLTK, Streamlit, Hugging Face (optional)

        **Author use:** College projects, portfolios, and learning NLP/ML workflows.
        """
    )
    st.markdown("#### Deployment")
    st.markdown(
        "See `docs/DEPLOYMENT.md` for Streamlit Cloud, Hugging Face Spaces, Render, and Railway."
    )


# Route pages
PAGE_MAP = {
    "Home": show_home,
    "Dataset Overview": show_dataset,
    "Visualizations": show_visualizations,
    "Train Models": show_training,
    "Predict News": show_predict,
    "Performance": show_performance,
    "About": show_about,
}
PAGE_MAP[page]()
