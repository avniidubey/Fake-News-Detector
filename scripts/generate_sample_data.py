"""
Generate minimal sample Fake.csv / True.csv for testing without Kaggle download.
Not for production — use full Kaggle dataset for real training.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FAKE_SAMPLES = [
    ("Shocking claim nobody verified", "Scientists hate this one trick that cures everything instantly without proof."),
    ("Celebrity secret exposed", "Anonymous sources say something unbelievable happened last night."),
    ("Government hiding truth", "They do not want you to know this simple secret about the economy."),
]

REAL_SAMPLES = [
    ("Federal Reserve holds rates steady", "The central bank announced policy unchanged after reviewing inflation data."),
    ("City council approves budget", "Officials voted Tuesday on the annual municipal spending plan."),
    ("Team wins championship game", "The final score was reported by the league after regulation ended."),
]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fake_df = pd.DataFrame(
        [{"title": t, "text": x, "subject": "news", "date": "2020-01-01"} for t, x in FAKE_SAMPLES]
    )
    true_df = pd.DataFrame(
        [{"title": t, "text": x, "subject": "news", "date": "2020-01-01"} for t, x in REAL_SAMPLES]
    )
    # Repeat to get minimal trainable set
    fake_df = pd.concat([fake_df] * 200, ignore_index=True)
    true_df = pd.concat([true_df] * 200, ignore_index=True)

    fake_df.to_csv(DATA_DIR / "Fake.csv", index=False)
    true_df.to_csv(DATA_DIR / "True.csv", index=False)
    print(f"Sample data written to {DATA_DIR}")
    print("Use full Kaggle dataset for meaningful results.")


if __name__ == "__main__":
    main()
