"""Download the Transfermarkt dataset from Kaggle into data/raw/ if not present."""

from pathlib import Path
import shutil

REQUIRED_FILES = [
    "players.csv",
    "transfers.csv",
    "appearances.csv",
    "clubs.csv",
    "competitions.csv",
    "countries.csv",
    "national_teams.csv",
]


def main() -> None:
    """Ensure all required raw CSV files exist in data/raw/."""
    raw_dir = Path("data") / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    missing = [f for f in REQUIRED_FILES if not (raw_dir / f).exists()]
    if not missing:
        print(f"All {len(REQUIRED_FILES)} required CSV files are already in {raw_dir}.")
        return

    print(f"Missing files in {raw_dir}: {missing}")
    print("Downloading dataset 'davidcariboo/player-scores' via kagglehub...")
    import kagglehub

    dataset_path = Path(kagglehub.dataset_download("davidcariboo/player-scores"))
    for fname in REQUIRED_FILES:
        src = dataset_path / fname
        dst = raw_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"Copied {fname} -> {dst}")

    still_missing = [f for f in REQUIRED_FILES if not (raw_dir / f).exists()]
    if still_missing:
        raise FileNotFoundError(f"Could not find after download: {still_missing}")
    print("Download complete.")


if __name__ == "__main__":
    main()
