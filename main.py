"""
Fake News Detection System - Main entry point.
Train models or launch Streamlit from command line.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.train_model import FakeNewsTrainer, train_transformer
from src.utils import dataset_exists, ensure_directories


def train(sample_size: int = 20000, train_bert: bool = False, bert_sample: int = 2000):
    """Run full training pipeline."""
    ensure_directories()
    if not dataset_exists():
        print(
            "Dataset missing. Download Fake.csv and True.csv from Kaggle:\n"
            "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset\n"
            f"Place files in: {ROOT / 'data'}"
        )
        sys.exit(1)

    trainer = FakeNewsTrainer(sample_size=sample_size)
    trainer.train_all()
    trainer.save_artifacts()
    print("Training completed successfully.")

    if train_bert:
        train_transformer(sample_size=bert_sample)


def run_app():
    """Launch Streamlit application."""
    app_path = ROOT / "app" / "streamlit_app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path)],
        check=False,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fake News Detection System using NLP and ML"
    )
    parser.add_argument("--train", action="store_true", help="Train ML models")
    parser.add_argument("--app", action="store_true", help="Launch Streamlit app")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=20000,
        help="Training sample size (balanced: half fake, half real)",
    )
    parser.add_argument(
        "--train-bert", action="store_true", help="Train optional DistilBERT"
    )
    args = parser.parse_args()

    if args.train:
        train(
            sample_size=args.sample_size,
            train_bert=args.train_bert,
        )
    elif args.app:
        run_app()
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python main.py --train")
        print("  python main.py --app")
        print("  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
