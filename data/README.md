# Data

## Source

- **Dataset:** SMS Spam Collection (`spam.csv`), published on Kaggle.
- **Kaggle ref:** `uciml/sms-spam-collection-dataset`
- **Original provenance:** the SMS Spam Collection was assembled from public
  sources and is described in Almeida, Gómez Hidalgo and Yamakami (2011),
  "Contributions to the study of SMS spam filtering" (DocEng 2011).
- **Licence:** unverified. The Kaggle CLI reports `License(s): unknown` for this
  dataset, and I did not confirm terms on the dataset page. Check the Kaggle page
  before redistributing the data.

The raw file is **not** committed (see `.gitignore`).

## Content

- One CSV, latin-1 encoded, with columns `v1` (label: `ham` or `spam`) and
  `v2` (message text). The export also carries three empty trailing columns, which
  the loader ignores.
- 5,572 rows in the raw file. After removing rows with missing values and exact
  duplicate texts, 5,158 messages remain: 4,516 ham and 642 spam.

## Download

From the repository root, with the Kaggle token already stored in `~/.kaggle`:

```bash
env -u KAGGLE_API_TOKEN /home/patotricks15/.local/share/kaggle-venv/bin/kaggle \
  datasets download -d uciml/sms-spam-collection-dataset -p data/raw --unzip
```

This produces `data/raw/spam.csv`. The code reads that path by default.
