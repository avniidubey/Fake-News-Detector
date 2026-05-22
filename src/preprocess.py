"""
NLP text preprocessing for fake news detection.
Reusable functions for cleaning, tokenization, and lemmatization.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def ensure_nltk_resources() -> None:
    """Download required NLTK data if not present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


class TextPreprocessor:
    """Object-oriented text preprocessor with configurable NLP pipeline."""

    def __init__(self, use_lemmatization: bool = True):
        ensure_nltk_resources()
        self.use_lemmatization = use_lemmatization
        self._stop_words = set(stopwords.words("english"))
        self._lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """
        Apply full NLP cleaning pipeline to a single text string.

        Steps: lowercase, remove URLs/emails, punctuation, numbers,
        tokenize, remove stopwords, lemmatize, normalize whitespace.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        text = text.lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
        text = re.sub(r"\S+@\S+", "", text)
        text = re.sub(r"\d+", "", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"[^a-z\s]", " ", text)

        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in self._stop_words and len(t) > 1]

        if self.use_lemmatization:
            tokens = [self._lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens).strip()


def preprocess_text(text: str) -> str:
    """Convenience function using default TextPreprocessor."""
    return TextPreprocessor().clean_text(text)


def preprocess_corpus(texts) -> list:
    """Preprocess a list/Series of texts."""
    preprocessor = TextPreprocessor()
    return [preprocessor.clean_text(str(t)) for t in texts]
