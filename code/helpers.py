"""Shared helper functions for cleaning, feature engineering, and modelling."""

from pathlib import Path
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


def get_data_dir() -> Path:
    """Return the project data directory relative to the repo root."""
    if Path("data").exists():
        return Path("data")
    if Path("../data").exists():
        return Path("../data")
    raise FileNotFoundError("Could not locate the 'data' directory.")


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
