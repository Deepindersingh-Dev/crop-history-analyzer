"""Load the bundled snapshot without requiring a database server."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CROP_SEASONS = {"Wheat": "Rabi", "Rice": "Kharif"}
KEY = ["state_id", "district_id", "crop_id", "season_id", "year_id"]
MEASUREMENTS = ["area_hectares", "production_tonnes", "yield_tonnes_per_hectare"]


def prepare_crop_records(records):
    """Collapse identical measurements; exclude unresolved conflicting keys."""
    records = records.copy()
    source_rows = len(records)
    for column in MEASUREMENTS:
        records[column] = pd.to_numeric(records[column], errors="coerce")
    records = records.drop_duplicates(KEY + MEASUREMENTS)
    identical = source_rows - len(records)
    conflict = records.duplicated(KEY, keep=False)
    conflict_rows = int(conflict.sum())
    conflict_keys = len(records.loc[conflict, KEY].drop_duplicates())
    records = records.loc[~conflict].copy()
    valid = (records["yield_tonnes_per_hectare"].gt(0)
             & records["area_hectares"].gt(0)
             & (records["production_tonnes"].ge(0) | records["production_tonnes"].isna())
             & records["production_unit_status"].eq("ASSUMED_TONNES"))
    records["yield_kg_ha"] = (records["yield_tonnes_per_hectare"] * 1000).where(valid)
    report = {
        "Source crop rows": source_rows,
        "Identical extra observations removed": identical,
        "Conflicting observations excluded": conflict_rows,
        "Conflicting keys excluded": conflict_keys,
        "Retained crop observations": len(records),
        "Observations with usable yield": int(records["yield_kg_ha"].notna().sum()),
    }
    return records.sort_values(KEY).reset_index(drop=True), report


def load_crop_data(directory=None):
    """Return only Punjab Wheat/Rabi and Rice/Kharif, including scoped checks."""
    directory = Path(directory) if directory else ROOT / "data/raw/normalised"
    records = pd.read_csv(directory / "crop_statistics.csv")
    for table, key in [("districts", "district_id"), ("states", "state_id"),
                       ("crops", "crop_id"), ("seasons", "season_id"), ("years", "year_id")]:
        reference = pd.read_csv(directory / f"{table}.csv")
        records = records.merge(reference, on=key, how="left", validate="many_to_one", indicator=True)
        if records["_merge"].ne("both").any():
            raise ValueError(f"Unresolved reference in {table}")
        records = records.drop(columns="_merge")
    in_scope = records["state_name"].eq("PUNJAB") & (
        records["season_name"] == records["crop_name"].map(CROP_SEASONS)
    )
    return prepare_crop_records(records.loc[in_scope])
