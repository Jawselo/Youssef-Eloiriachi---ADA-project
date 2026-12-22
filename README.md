# Nationality and Football Transfer Fees: Evidence from Transfermarkt

This project investigates whether a football player's nationality or region of origin independently explains variations in their transfer fee, controlling for pre-transfer on-pitch performance, age, position, and buying/selling league characteristics.

## Setup

```bash
pip install -r requirements.txt
```

## Reproduction Steps (in order)

1. **Fetch raw data** (downloads the Kaggle Transfermarkt dataset into `data/raw/` if not already present; ~1–2 min):
   ```bash
   python code/01_get_data.py
   ```
2. **Clean and merge tables** (produces `data/transfers_clean.csv`; ~30 sec):
   Run `code/02_clean.ipynb` top-to-bottom (`Restart Kernel and Run All`).
3. **Fit models and evaluate** (Multiple Linear Regression and Random Forest Regression; ~1 min):
   Run `code/03_model.ipynb` top-to-bottom.
4. **Generate paper figures** (saves plots into `figures/`; ~15 sec):
   Run `code/04_figures.ipynb` top-to-bottom.

## Data Source & Licence

- Source: [Football Data from Transfermarkt](https://www.kaggle.com/datasets/davidcariboo/player-scores) on Kaggle (`davidcariboo/player-scores`), CC0 Public Domain.
- Raw CSVs exceed GitHub's 100 MB limit and are excluded via `.gitignore`; `code/01_get_data.py` downloads them automatically.
