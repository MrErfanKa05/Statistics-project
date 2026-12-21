"""Build the processed adult NHANES 2021–2023 dataset for Phase 3+.

This script keeps data preparation out of Phase 3 notebooks so that
``notebooks/phase3.ipynb`` remains dedicated strictly to statistical inference.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

try:
    from .data_loader import load_data, merge_data
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data_loader import load_data, merge_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "nhanes_2021_2023_adults.csv"

SELECTED_COLUMNS = [
    "SEQN",
    "RIDAGEYR",
    "RIAGENDR",
    "BMXBMI",
    "WTMEC2YR",
    "SDMVPSU",
    "SDMVSTRA",
]


def build_adults_dataset(
    raw_dir: Path = RAW_DIR,
    output_path: Path = PROCESSED_PATH,
    min_age: int = 20,
    save: bool = True,
) -> pd.DataFrame:
    """Merge DEMO_L and BMX_L on SEQN, filter adults, and save processed CSV."""
    demo, bmx = load_data(raw_dir=raw_dir)
    merged = merge_data(demo, bmx)

    adults = merged.loc[merged["RIDAGEYR"] >= min_age, SELECTED_COLUMNS].copy()
    adults = adults.reset_index(drop=True)

    # Light validation checks without altering raw analytic values
    if not adults["SEQN"].is_unique:
        raise ValueError("Duplicate SEQN detected in processed adult dataset.")
    if (adults["WTMEC2YR"] <= 0).any() or adults["WTMEC2YR"].isna().any():
        raise ValueError("WTMEC2YR contains nonpositive or missing values.")

    if save:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        adults.to_csv(output_path, index=False)

    return adults


if __name__ == "__main__":
    result = build_adults_dataset()
    valid_bmi = int(result["BMXBMI"].notna().sum())
    missing_bmi = int(result["BMXBMI"].isna().sum())
    print(f"Saved {len(result)} adult records to {PROCESSED_PATH}")
    print(f"Valid BMXBMI: {valid_bmi} | Missing BMXBMI: {missing_bmi}")
