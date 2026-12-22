"""Shared helper functions for cleaning, feature engineering, and modelling."""

from pathlib import Path
import pandas as pd

# Standardize confederation names between countries.csv (lowercase) and national_teams.csv (uppercase)
CONFED_MAP = {
    "europa": "UEFA",
    "uefa": "UEFA",
    "south america": "CONMEBOL",
    "conmebol": "CONMEBOL",
    "africa": "CAF",
    "caf": "CAF",
    "asia": "AFC",
    "afc": "AFC",
    "north america": "CONCACAF",
    "concacaf": "CONCACAF",
    "oceania": "OFC",
    "ofc": "OFC",
}

TOP_5_LEAGUES = {"GB1", "ES1", "IT1", "L1", "FR1"}


def get_data_dir() -> Path:
    """Return the project data directory relative to the repo root."""
    if Path("data").exists():
        return Path("data")
    if Path("../data").exists():
        return Path("../data")
    raise FileNotFoundError("Could not locate the 'data' directory.")


def build_confederation_lookup(countries: pd.DataFrame, national_teams: pd.DataFrame) -> dict[str, str]:
    """Map country_name -> standardized FIFA confederation (UEFA, CONMEBOL, CAF, AFC, CONCACAF, OFC)."""
    lookup: dict[str, str] = {}
    for _, row in countries.dropna(subset=["country_name", "confederation"]).iterrows():
        key = str(row["country_name"]).strip()
        val = str(row["confederation"]).strip().lower()
        lookup[key] = CONFED_MAP.get(val, val.upper())
    for _, row in national_teams.dropna(subset=["country_name", "confederation"]).iterrows():
        key = str(row["country_name"]).strip()
        val = str(row["confederation"]).strip().lower()
        lookup.setdefault(key, CONFED_MAP.get(val, val.upper()))
    return lookup
