"""
Train and compare multiple ML models for fake news detection.
Optional BERT fine-tuning via Hugging Face transformers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

# Allow running as script from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import preprocess_corpus
from src.utils import (
    FIGURES_DIR,
    MODELS_DIR,
    build_combined_text,
    compute_metrics,
    dataset_exists,
    ensure_directories,
    generate_wordcloud,
    get_classification_report_dict,
    load_and_merge_dataset,
    metrics_to_dataframe,
    plot_confusion_matrix_heatmap,
    plot_label_distribution,
    plot_model_comparison,
    save_metrics,
)


def get_ml_models() -> dict:
    """Return sklearn model dictionary for comparison."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42,
            class_weight="balanced",
            C=1.0,
        ),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=30,
            class_weight="balanced",
        ),
        "Linear SVM": LinearSVC(
            random_state=42,
            max_iter=3000,
            class_weight="balanced",
        ),
        "Passive Aggressive": PassiveAggressiveClassifier(random_state=42),
    }


class FakeNewsTrainer:
    """Train, evaluate, and persist fake news classifiers."""

    def __init__(
        self,
        sample_size: int | None = 8000,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.sample_size = sample_size
        self.test_size = test_size
        self.random_state = random_state
        self.vectorizer: TfidfVectorizer | None = None
        self.models: dict = {}
        self.results: dict = {}
        self.best_model_name: str | None = None
        self.best_pipeline: Pipeline | None = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.df: pd.DataFrame | None = None

    def load_data(self) -> pd.DataFrame:
        """Load merged dataset."""
        if not dataset_exists():
            raise FileNotFoundError(
                "Dataset not found. Place Fake.csv and True.csv in the data/ folder."
            )
        self.df = load_and_merge_dataset(sample_size=self.sample_size)
        return self.df

    def prepare_features(self) -> tuple:
        """Preprocess text and split train/test."""
        if self.df is None:
            self.load_data()

        combined = build_combined_text(self.df)
        print("Preprocessing text (this may take a few minutes)...")
        cleaned = preprocess_corpus(combined.tolist())
        self.df["clean_text"] = cleaned

        # Drop empty rows after preprocessing (avoids training noise)
        before = len(self.df)
        self.df = self.df[self.df["clean_text"].str.len() > 0].reset_index(drop=True)
        dropped = before - len(self.df)
        if dropped:
            print(f"Dropped {dropped} rows with empty text after preprocessing.")

        X = self.df["clean_text"]
        y = self.df["label"]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )
        return self.X_train, self.X_test, self.y_train, self.y_test

    def train_all(self) -> dict:
        """Train all traditional ML models and pick the best by F1."""
        self.prepare_features()
        self.results = {}

        for name, clf in get_ml_models().items():
            print(f"Training: {name}...")
            pipeline = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            max_features=10000,
                            ngram_range=(1, 2),
                            min_df=2,
                            max_df=0.95,
                        ),
                    ),
                    ("clf", clf),
                ]
            )
            pipeline.fit(self.X_train, self.y_train)
            y_pred = pipeline.predict(self.X_test)
            metrics = compute_metrics(self.y_test, y_pred)
            metrics["report"] = get_classification_report_dict(self.y_test, y_pred)
            self.results[name] = metrics
            self.models[name] = pipeline

        # Select best model by macro F1 (fair for both fake and real classes)
        self.best_model_name = max(
            self.results, key=lambda k: self.results[k]["f1_macro"]
        )
        self.best_pipeline = self.models[self.best_model_name]
        print(f"\nBest model: {self.best_model_name}")
        return self.results

    def save_artifacts(self) -> None:
        """Save best model, all metrics, and visualizations."""
        ensure_directories()
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        if self.best_pipeline is None:
            raise RuntimeError("Train models before saving.")

        model_path = MODELS_DIR / "fake_news_model.pkl"
        joblib.dump(self.best_pipeline, model_path)
        print(f"Saved model: {model_path}")

        # Save comparison without nested report for JSON
        export_results = {
            k: {m: v for m, v in metrics.items() if m != "report"}
            for k, metrics in self.results.items()
        }
        save_metrics(export_results)

        with open(MODELS_DIR / "best_model.txt", "w", encoding="utf-8") as f:
            f.write(self.best_model_name or "")

        comparison_df = metrics_to_dataframe(export_results)
        comparison_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

        # Visualizations
        y_pred = self.best_pipeline.predict(self.X_test)
        plot_model_comparison(
            comparison_df, save_path=FIGURES_DIR / "model_accuracy.png"
        )
        plot_confusion_matrix_heatmap(
            self.y_test,
            y_pred,
            title=f"Confusion Matrix - {self.best_model_name}",
            save_path=FIGURES_DIR / "confusion_matrix.png",
        )
        plot_label_distribution(
            self.df, save_path=FIGURES_DIR / "label_distribution.png"
        )

        fake_texts = self.df[self.df["label"] == 0]["clean_text"].dropna().head(500)
        real_texts = self.df[self.df["label"] == 1]["clean_text"].dropna().head(500)
        generate_wordcloud(
            fake_texts.tolist(),
            "WordCloud - Fake News",
            save_path=FIGURES_DIR / "wordcloud_fake.png",
        )
        generate_wordcloud(
            real_texts.tolist(),
            "WordCloud - Real News",
            save_path=FIGURES_DIR / "wordcloud_real.png",
        )

        print(f"Figures saved to {FIGURES_DIR}")


def train_transformer(
    sample_size: int = 2000,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 1,
) -> dict | None:
    """
    Optional: fine-tune DistilBERT for fake news classification.
    Requires transformers and torch. Returns metrics dict or None on failure.
    """
    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError:
        print("Transformers/torch not installed. Skipping BERT training.")
        return None

    df = load_and_merge_dataset(sample_size=sample_size)
    combined = build_combined_text(df)
    df["text_combined"] = combined
    df = df[["text_combined", "label"]].dropna()

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(
            batch["text_combined"],
            truncation=True,
            padding="max_length",
            max_length=256,
        )

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    test_ds = Dataset.from_pandas(test_df.reset_index(drop=True))
    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    test_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    )

    training_args = TrainingArguments(
        output_dir=str(MODELS_DIR / "bert_output"),
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        evaluation_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
    )

    def compute_metrics_tr(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return compute_metrics(labels, preds)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics_tr,
    )

    print("Training transformer model (DistilBERT)...")
    trainer.train()
    eval_result = trainer.evaluate()
    metrics = {
        "accuracy": eval_result.get("eval_accuracy", 0),
        "precision": eval_result.get("eval_precision", 0),
        "recall": eval_result.get("eval_recall", 0),
        "f1": eval_result.get("eval_f1", 0),
    }

    model.save_pretrained(MODELS_DIR / "bert_model")
    tokenizer.save_pretrained(MODELS_DIR / "bert_model")
    print(f"BERT model saved to {MODELS_DIR / 'bert_model'}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train fake news detection models")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=20000,
        help="Number of rows to use, balanced per class (None for full dataset)",
    )
    parser.add_argument(
        "--train-bert",
        action="store_true",
        help="Also train optional DistilBERT model",
    )
    parser.add_argument(
        "--bert-sample",
        type=int,
        default=2000,
        help="Sample size for BERT training",
    )
    args = parser.parse_args()

    ensure_directories()

    if not dataset_exists():
        print(
            "ERROR: Place Fake.csv and True.csv in the data/ directory.\n"
            "Download: https://www.kaggle.com/datasets/clmentbisaillon/"
            "fake-and-real-news-dataset"
        )
        sys.exit(1)

    trainer = FakeNewsTrainer(sample_size=args.sample_size)
    results = trainer.train_all()
    trainer.save_artifacts()

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    df = metrics_to_dataframe(
        {k: {m: v for m, v in metrics.items() if m != "report"} for k, metrics in results.items()}
    )
    print(df.to_string(index=False))

    if args.train_bert:
        from src.utils import load_metrics

        bert_metrics = train_transformer(sample_size=args.bert_sample)
        if bert_metrics:
            all_metrics = load_metrics()
            all_metrics["DistilBERT"] = bert_metrics
            save_metrics(all_metrics)
            print("\nDistilBERT metrics:", bert_metrics)


if __name__ == "__main__":
    main()
