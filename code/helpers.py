"""Shared helper functions for cleaning, feature engineering, and modelling."""

from pathlib import Path
import numpy as np
import pandas as pd

# Standardize confederation names (including German labels in countries.csv)
CONFED_MAP = {
    "europa": "UEFA",
    "uefa": "UEFA",
    "afrika": "CAF",
    "africa": "CAF",
    "caf": "CAF",
    "asien": "AFC",
    "asia": "AFC",
    "afc": "AFC",
    "ozeanien": "OFC",
    "oceania": "OFC",
    "ofc": "OFC",
    "south america": "CONMEBOL",
    "conmebol": "CONMEBOL",
    "north america": "CONCACAF",
    "concacaf": "CONCACAF",
}

# Explicit overrides to split 'amerika' into CONMEBOL vs CONCACAF and cover countries
# missing from countries.csv / national_teams.csv
COUNTRY_CONFED_OVERRIDES = {
    # CONMEBOL (South America)
    "Brazil": "CONMEBOL",
    "Argentina": "CONMEBOL",
    "Colombia": "CONMEBOL",
    "Uruguay": "CONMEBOL",
    "Chile": "CONMEBOL",
    "Paraguay": "CONMEBOL",
    "Ecuador": "CONMEBOL",
    "Peru": "CONMEBOL",
    "Venezuela": "CONMEBOL",
    "Bolivia": "CONMEBOL",
    # CONCACAF (North/Central America & Caribbean)
    "United States": "CONCACAF",
    "Mexico": "CONCACAF",
    "Canada": "CONCACAF",
    "Jamaica": "CONCACAF",
    "Costa Rica": "CONCACAF",
    "Panama": "CONCACAF",
    "Honduras": "CONCACAF",
    "Dominican Republic": "CONCACAF",
    "Guatemala": "CONCACAF",
    "El Salvador": "CONCACAF",
    "Puerto Rico": "CONCACAF",
    "Nicaragua": "CONCACAF",
    "Suriname": "CONCACAF",
    "Guadeloupe": "CONCACAF",
    "Curacao": "CONCACAF",
    "Haiti": "CONCACAF",
    "Martinique": "CONCACAF",
    "Trinidad and Tobago": "CONCACAF",
    "Grenada": "CONCACAF",
    "French Guiana": "CONCACAF",
    # CAF (Africa)
    "Cote d'Ivoire": "CAF",
    "Cameroon": "CAF",
    "Mali": "CAF",
    "DR Congo": "CAF",
    "Guinea": "CAF",
    "Angola": "CAF",
    "Cape Verde": "CAF",
    "The Gambia": "CAF",
    "Guinea-Bissau": "CAF",
    "Congo": "CAF",
    "Burkina Faso": "CAF",
    "Gabon": "CAF",
    "Equatorial Guinea": "CAF",
    "Togo": "CAF",
    "Zambia": "CAF",
    "Zimbabwe": "CAF",
    "Madagascar": "CAF",
    "Kenya": "CAF",
    "Mauritania": "CAF",
    "Central African Republic": "CAF",
    "Benin": "CAF",
    "Sierra Leone": "CAF",
    "Burundi": "CAF",
    "Mozambique": "CAF",
    "Niger": "CAF",
    "Liberia": "CAF",
    "Tanzania": "CAF",
    "Mauritius": "CAF",
    "Rwanda": "CAF",
    "Eritrea": "CAF",
    # AFC (Asia)
    "Palestine": "AFC",
    "Syria": "AFC",
    "Pakistan": "AFC",
    # OFC (Oceania)
    "New Caledonia": "OFC",
}

TOP_5_LEAGUES = {"GB1", "ES1", "IT1", "L1", "FR1"}
TOP_5_UEFA_NATIONS = {"England", "France", "Germany", "Italy", "Spain"}


def split_uefa_top5(df: pd.DataFrame) -> pd.Series:
    """Split UEFA into UEFA_Top5 (England, France, Germany, Italy, Spain) and UEFA_Other."""
    def _map(row) -> str:
        if row["confederation"] == "UEFA":
            return "UEFA_Top5" if row["country_of_citizenship"] in TOP_5_UEFA_NATIONS else "UEFA_Other"
        return str(row["confederation"])

    return df.apply(_map, axis=1)


def group_nationalities_by_min_count(series: pd.Series, min_count: int = 100) -> pd.Series:
    """Keep nationalities with at least min_count observations; group the rest as 'Other'."""
    counts = series.value_counts()
    keep = set(counts[counts >= min_count].index)
    return series.where(series.isin(keep), "Other")


def get_data_dir() -> Path:
    """Return the project data directory relative to helpers.py (<repo_root>/data)."""
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if data_dir.exists():
        return data_dir
    raise FileNotFoundError(f"Could not locate the 'data' directory at {data_dir}.")


def build_confederation_lookup(countries: pd.DataFrame, national_teams: pd.DataFrame) -> dict[str, str]:
    """Map country_name -> standardized FIFA confederation (UEFA, CONMEBOL, CONCACAF, CAF, AFC, OFC)."""
    lookup: dict[str, str] = {}
    for _, row in countries.dropna(subset=["country_name", "confederation"]).iterrows():
        key = str(row["country_name"]).strip()
        val = str(row["confederation"]).strip().lower()
        if val in CONFED_MAP:
            lookup[key] = CONFED_MAP[val]
    for _, row in national_teams.dropna(subset=["country_name", "confederation"]).iterrows():
        key = str(row["country_name"]).strip()
        val = str(row["confederation"]).strip().lower()
        if val in CONFED_MAP:
            lookup.setdefault(key, CONFED_MAP[val])
    lookup.update(COUNTRY_CONFED_OVERRIDES)
    return lookup


def group_buying_league(league_series: pd.Series) -> pd.Series:
    """Group buying league into Top-5 European leagues individually, 'Other', or 'Unknown'."""
    def _map_league(val: object) -> str:
        if pd.isna(val) or val == "Unknown":
            return "Unknown"
        s = str(val)
        return s if s in TOP_5_LEAGUES else "Other"

    return league_series.map(_map_league)


def summarize_ols(model, title: str = "OLS Summary", hide_prefixes: tuple[str, ...] = ("C(transfer_season)",)) -> pd.DataFrame:
    """Return a compact, readable OLS coefficient table hiding nuisance fixed-effect dummies."""
    print(f"=== {title} ===")
    print(f"N = {int(model.nobs):,} | R² = {model.rsquared:.4f} | Adj. R² = {model.rsquared_adj:.4f}")

    keep_idx = [
        idx for idx in model.params.index
        if not any(idx.startswith(p) for p in hide_prefixes)
    ]
    tbl = pd.DataFrame({
        "coef": model.params[keep_idx],
        "std_err": model.bse[keep_idx],
        "p_value": model.pvalues[keep_idx],
        "pct_effect": np.where(
            pd.Index(keep_idx) == "Intercept",
            np.nan,
            (np.exp(model.params[keep_idx]) - 1) * 100,
        ),
    })
    tbl["sig"] = tbl["p_value"].map(
        lambda p: "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
    )
    tbl.index = [
        idx.replace("C(", "").split(", Treatment")[0] + "[" + idx.split("[T.")[1]
        if "[T." in idx else idx
        for idx in tbl.index
    ]
    return tbl.round(4)
