# Dataset Instructions

Download the **Fake and Real News Dataset** from Kaggle:

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Place these files in this folder:

- `Fake.csv`
- `True.csv`

## Label mapping

| File      | Label | Meaning |
|-----------|-------|---------|
| Fake.csv  | 0     | Fake news |
| True.csv  | 1     | Real news |

After adding files, run:

```bash
python main.py --train
```
