"""
Utility functions: paths, data loading, visualization, metrics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from wordcloud import WordCloud

# Project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"


def ensure_directories() -> None:
    """Create required project directories."""
    for path in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def get_data_paths() -> tuple[Path, Path]:
    """Return paths to Fake.csv and True.csv."""
    return DATA_DIR / "Fake.csv", DATA_DIR / "True.csv"


def dataset_exists() -> bool:
    """Check if both dataset files are present."""
    fake_path, true_path = get_data_paths()
    return fake_path.exists() and true_path.exists()


def load_and_merge_dataset(
    fake_path: Path | None = None,
    true_path: Path | None = None,
    sample_size: int | None = None,
    balanced: bool = True,
) -> pd.DataFrame:
    """
    Load Fake and Real news CSVs, merge, and label.
    Fake = 0, Real = 1.

    When balanced=True and sample_size is set, take equal rows from each class
    so the model does not bias toward fake or real.
    """
    fake_path = fake_path or get_data_paths()[0]
    true_path = true_path or get_data_paths()[1]

    if not fake_path.exists():
        raise FileNotFoundError(
            f"Fake.csv not found at {fake_path}. "
            "Download from Kaggle: Fake and Real News Dataset."
        )
    if not true_path.exists():
        raise FileNotFoundError(
            f"True.csv not found at {true_path}. "
            "Download from Kaggle: Fake and Real News Dataset."
        )

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    fake_df["label"] = 0
    true_df["label"] = 1

    if sample_size and balanced:
        per_class = max(1, sample_size // 2)
        n_fake = min(per_class, len(fake_df))
        n_true = min(per_class, len(true_df))
        fake_df = fake_df.sample(n=n_fake, random_state=42)
        true_df = true_df.sample(n=n_true, random_state=42)
        df = pd.concat([fake_df, true_df], ignore_index=True)
    else:
        df = pd.concat([fake_df, true_df], ignore_index=True)
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def build_combined_text(df: pd.DataFrame) -> pd.Series:
    """Combine title and text columns into one field."""
    title = df["title"].fillna("").astype(str) if "title" in df.columns else ""
    text = df["text"].fillna("").astype(str) if "text" in df.columns else ""
    if isinstance(title, pd.Series):
        return (title + " " + text).str.strip()
    return (df.get("title", "").astype(str) + " " + df.get("text", "").astype(str)).str.strip()


def compute_metrics(y_true, y_pred) -> dict:
    """Calculate accuracy, precision, recall, F1 (binary + macro)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0, pos_label=1)
        ),
        "recall": float(recall_score(y_true, y_pred, zero_division=0, pos_label=1)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0, pos_label=1)),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def metrics_to_dataframe(results: dict) -> pd.DataFrame:
    """Convert model results dict to comparison DataFrame."""
    rows = []
    for name, metrics in results.items():
        rows.append({"Model": name, **metrics})
    return pd.DataFrame(rows).sort_values("f1", ascending=False)


def save_metrics(results: dict, path: Path | None = None) -> Path:
    """Save evaluation metrics as JSON."""
    path = path or MODELS_DIR / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return path


def load_metrics(path: Path | None = None) -> dict:
    """Load saved metrics JSON."""
    path = path or MODELS_DIR / "metrics.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def plot_model_comparison(df: pd.DataFrame, save_path: Path | None = None) -> plt.Figure:
    """Bar chart comparing model accuracy."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="Model", y="accuracy", hue="Model", palette="viridis", legend=False, ax=ax)
    ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Model")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix_heatmap(
    y_true, y_pred, title: str = "Confusion Matrix", save_path: Path | None = None
) -> plt.Figure:
    """Plot confusion matrix as heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_label_distribution(df: pd.DataFrame, save_path: Path | None = None) -> plt.Figure:
    """Pie/bar chart of fake vs real distribution."""
    counts = df["label"].value_counts().sort_index()
    labels = ["Fake (0)", "Real (1)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].pie(
        counts.values,
        labels=labels,
        autopct="%1.1f%%",
        colors=["#e74c3c", "#2ecc71"],
        startangle=90,
    )
    axes[0].set_title("Dataset Distribution (Pie)")

    bar_df = pd.DataFrame({"Label": labels, "Count": counts.values})
    sns.barplot(data=bar_df, x="Label", y="Count", hue="Label", palette=["#e74c3c", "#2ecc71"], legend=False, ax=axes[1])
    axes[1].set_title("Dataset Distribution (Bar)")
    axes[1].set_ylabel("Count")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def generate_wordcloud(
    texts: str | list,
    title: str,
    save_path: Path | None = None,
) -> plt.Figure | None:
    """Generate word cloud from text corpus."""
    if isinstance(texts, list):
        corpus = " ".join(texts)
    else:
        corpus = texts
    if not corpus or not corpus.strip():
        return None

    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        max_words=150,
        colormap="viridis",
    ).generate(corpus)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def get_classification_report_dict(y_true, y_pred) -> dict:
    """Return sklearn classification report as dict."""
    return classification_report(
        y_true, y_pred, target_names=["Fake", "Real"], output_dict=True, zero_division=0
    )
