"""
Optional explainability using LIME for text classification.
"""

from __future__ import annotations


def explain_prediction(pipeline, text: str, num_features: int = 10) -> list | None:
    """
    Return LIME explanation for a sklearn text pipeline prediction.
    Requires: pip install lime
    """
    try:
        from lime.lime_text import LimeTextExplainer
    except ImportError:
        return None

    from src.preprocess import preprocess_text

    cleaned = preprocess_text(text)
    if not cleaned:
        return None

    explainer = LimeTextExplainer(class_names=["Fake", "Real"])

    def predict_proba(strings):
        cleaned_batch = [preprocess_text(s) for s in strings]
        if hasattr(pipeline, "predict_proba"):
            return pipeline.predict_proba(cleaned_batch)
        preds = pipeline.predict(cleaned_batch)
        import numpy as np

        out = np.zeros((len(preds), 2))
        for i, p in enumerate(preds):
            out[i, int(p)] = 1.0
        return out

    exp = explainer.explain_instance(
        cleaned, predict_proba, num_features=num_features, top_labels=1
    )
    label = pipeline.predict([cleaned])[0]
    return exp.as_list(label=int(label))
