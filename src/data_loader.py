"""Dataset loading utilities for the Dermatology Disease Classification dataset.

Supports both:
1. The Kaggle CSV file (`dermatology_database_1.csv` from olcaybolat1/dermatology-dataset-classification)
2. Automatic conversion / fallback from the identical UCI Dermatology dataset (`uci_dermatology.data`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import urllib.request

import numpy as np
import pandas as pd

# Exact 35-column schema matching Kaggle `olcaybolat1/dermatology-dataset-classification`
COLUMN_NAMES = [
    # Clinical attributes (1-11)
    "erythema",
    "scaling",
    "definite_borders",
    "itching",
    "koebner_phenomenon",
    "polygonal_papules",
    "follicular_papules",
    "oral_mucosal_involvement",
    "knee_and_elbow_involvement",
    "scalp_involvement",
    "family_history",
    # Histopathological attributes (12-33)
    "melanin_incontinence",
    "eosinophils_infiltrate",
    "PNL_infiltrate",
    "fibrosis_papillary_dermis",
    "exocytosis",
    "acanthosis",
    "hyperkeratosis",
    "parakeratosis",
    "clubbing_rete_ridges",
    "elongation_rete_ridges",
    "thinning_suprapapillary_epidermis",
    "spongiform_pustule",
    "munro_microabcess",
    "focal_hypergranulosis",
    "disappearance_granular_layer",
    "vacuolisation_damage_basal_layer",
    "spongiosis",
    "saw_tooth_appearance_retes",
    "follicular_horn_plug",
    "perifollicular_parakeratosis",
    "inflammatory_mononuclear_infiltrate",
    "band_like_infiltrate",
    # Demographic / clinical attribute (34)
    "age",
    # Target class (35)
    "class",
]

CLINICAL_FEATURES = [
    "erythema",
    "scaling",
    "definite_borders",
    "itching",
    "koebner_phenomenon",
    "polygonal_papules",
    "follicular_papules",
    "oral_mucosal_involvement",
    "knee_and_elbow_involvement",
    "scalp_involvement",
    "family_history",
    "age",
]

HISTOPATHOLOGICAL_FEATURES = [
    "melanin_incontinence",
    "eosinophils_infiltrate",
    "PNL_infiltrate",
    "fibrosis_papillary_dermis",
    "exocytosis",
    "acanthosis",
    "hyperkeratosis",
    "parakeratosis",
    "clubbing_rete_ridges",
    "elongation_rete_ridges",
    "thinning_suprapapillary_epidermis",
    "spongiform_pustule",
    "munro_microabcess",
    "focal_hypergranulosis",
    "disappearance_granular_layer",
    "vacuolisation_damage_basal_layer",
    "spongiosis",
    "saw_tooth_appearance_retes",
    "follicular_horn_plug",
    "perifollicular_parakeratosis",
    "inflammatory_mononuclear_infiltrate",
    "band_like_infiltrate",
]

ALL_FEATURES = [c for c in COLUMN_NAMES if c != "class"]
CLINICAL_INDICES = [ALL_FEATURES.index(f) for f in CLINICAL_FEATURES]
HISTO_INDICES = [ALL_FEATURES.index(f) for f in HISTOPATHOLOGICAL_FEATURES]

CLASS_NAMES = {
    1: "Psoriasis",
    2: "Seborrheic Dermatitis",
    3: "Lichen Planus",
    4: "Pityriasis Rosea",
    5: "Chronic Dermatitis",
    6: "Pityriasis Rubra Pilaris",
}

SHORT_CLASS_NAMES = {
    1: "Psoriasis",
    2: "Seborrheic Derm.",
    3: "Lichen Planus",
    4: "Pityriasis Rosea",
    5: "Chronic Derm.",
    6: "PRP",
}

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "dermatology/dermatology.data"
)


def ensure_dataset_csv(data_dir: str | Path = "data") -> Path:
    """Ensure `dermatology_database_1.csv` exists in `data_dir`."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    csv_path = data_path / "dermatology_database_1.csv"
    if csv_path.exists():
        return csv_path

    raw_path = data_path / "uci_dermatology.data"
    if not raw_path.exists():
        urllib.request.urlretrieve(UCI_URL, raw_path)

    df = pd.read_csv(raw_path, header=None, names=COLUMN_NAMES)
    df.to_csv(csv_path, index=False)
    return csv_path


def load_dermatology_data(
    csv_path: str | Path | None = None,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load the dermatology dataset with missing `?` parsed as NaN.

    Returns
    -------
    df : pd.DataFrame
        Full DataFrame including numeric features (with NaN for missing age) and `class`.
    X : np.ndarray, shape (n_samples, 34)
        Feature matrix ordered according to `ALL_FEATURES`.
    y : np.ndarray, shape (n_samples,)
        Integer class labels in {1, 2, 3, 4, 5, 6}.
    """
    path = Path(csv_path) if csv_path is not None else ensure_dataset_csv()
    df = pd.read_csv(path, na_values=["?", "", "NA", "NaN"])

    # Normalize column names in case a slightly different header casing is used
    if list(df.columns) != COLUMN_NAMES and df.shape[1] == len(COLUMN_NAMES):
        df.columns = COLUMN_NAMES

    for col in ALL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["class"] = df["class"].astype(int)

    X = df[ALL_FEATURES].to_numpy(dtype=float)
    y = df["class"].to_numpy(dtype=int)
    return df, X, y


if __name__ == "__main__":
    df, X, y = load_dermatology_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values per column:\n{df.isna().sum()[df.isna().sum() > 0]}")
    print(f"Duplicate feature rows: {df[ALL_FEATURES].duplicated().sum()}")
    print("\nClass distribution:")
    counts = df["class"].value_counts().sort_index()
    for cid, cnt in counts.items():
        print(f"  Class {cid} ({CLASS_NAMES[cid]}): {cnt} ({cnt / len(df) * 100:.1f}%)")
    print(f"\nAge stats: min={df['age'].min()}, median={df['age'].median()}, mean={df['age'].mean():.2f}, max={df['age'].max()}")
