"""
Prediction module for fake news detection.
Supports saved sklearn pipeline and optional BERT model.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from src.preprocess import preprocess_text
from src.utils import MODELS_DIR, PROJECT_ROOT


class FakeNewsPredictor:
    """Load trained model and predict REAL (1) or FAKE (0) with confidence."""

    def __init__(self, model_path: Path | None = None):
        self.model_path = model_path or MODELS_DIR / "fake_news_model.pkl"
        self.pipeline = None
        self.bert_model = None
        self.bert_tokenizer = None
        self._load_sklearn_model()

    def _load_sklearn_model(self) -> None:
        """Load joblib pipeline if available."""
        if self.model_path.exists():
            self.pipeline = joblib.load(self.model_path)

    def model_loaded(self) -> bool:
        return self.pipeline is not None

    def predict(self, text: str) -> dict:
        """
        Predict label and confidence for input news text.

        Returns:
            dict with keys: label (0/1), label_name, confidence, probabilities
        """
        if not text or not str(text).strip():
            raise ValueError("Input text cannot be empty.")

        if self.pipeline is None:
            raise FileNotFoundError(
                f"No trained model at {self.model_path}. "
                "Run: python main.py --train"
            )

        cleaned = preprocess_text(text)
        if not cleaned:
            raise ValueError(
                "Text became empty after preprocessing. "
                "Enter a longer article (title + body, at least 2–3 sentences)."
            )

        if len(cleaned.split()) < 5:
            raise ValueError(
                "Text is too short after cleaning. "
                "Paste the full news article (title and body) for reliable detection."
            )

        pred = int(self.pipeline.predict([cleaned])[0])

        confidence = 0.5
        proba_fake = proba_real = 0.5
        clf = self.pipeline.named_steps.get("clf")

        if hasattr(self.pipeline, "predict_proba"):
            proba = self.pipeline.predict_proba([cleaned])[0]
            classes = list(self.pipeline.classes_)
            idx_fake = classes.index(0) if 0 in classes else 0
            idx_real = classes.index(1) if 1 in classes else 1
            proba_fake = float(proba[idx_fake])
            proba_real = float(proba[idx_real])
            confidence = proba_real if pred == 1 else proba_fake
        elif clf is not None and hasattr(clf, "decision_function"):
            scores = clf.decision_function(
                self.pipeline.named_steps["tfidf"].transform([cleaned])
            )
            score = float(scores[0]) if np.ndim(scores) else float(scores)
            # sklearn: positive score favors classes_[1] (Real = 1)
            proba_real = 1.0 / (1.0 + np.exp(-score))
            proba_fake = 1.0 - proba_real
            confidence = proba_real if pred == 1 else proba_fake

        label_name = "REAL NEWS" if pred == 1 else "FAKE NEWS"

        return {
            "label": pred,
            "label_name": label_name,
            "confidence": round(float(confidence) * 100, 2),
            "probability_fake": round(proba_fake * 100, 2),
            "probability_real": round(proba_real * 100, 2),
            "cleaned_preview": cleaned[:300] + ("..." if len(cleaned) > 300 else ""),
        }

    def load_bert(self) -> bool:
        """Load optional Hugging Face model from models/bert_model."""
        bert_dir = MODELS_DIR / "bert_model"
        if not bert_dir.exists():
            return False
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch

            self.bert_tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))
            self.bert_model = AutoModelForSequenceClassification.from_pretrained(
                str(bert_dir)
            )
            self.bert_model.eval()
            return True
        except ImportError:
            return False

    def predict_bert(self, text: str) -> dict | None:
        """Predict using BERT if loaded."""
        if self.bert_model is None and not self.load_bert():
            return None

        import torch

        inputs = self.bert_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)[0].numpy()

        pred = int(np.argmax(probs))
        label_name = "REAL NEWS" if pred == 1 else "FAKE NEWS"
        confidence = float(probs[pred]) * 100

        return {
            "label": pred,
            "label_name": label_name,
            "confidence": round(confidence, 2),
            "probability_fake": round(float(probs[0]) * 100, 2),
            "probability_real": round(float(probs[1]) * 100, 2),
            "model": "DistilBERT",
        }


def predict_news(text: str) -> dict:
    """Quick prediction using default predictor."""
    return FakeNewsPredictor().predict(text)
