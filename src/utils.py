# src/utils.py

import re
import json
import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict
from collections import Counter

# --------- Constants (you can adjust as needed) ---------
TARGET_CANDIDATES = ["price", "Price", "target"]
CANDIDATE_PROP_COLS = ["property_type"]
CANDIDATE_ROOM_COLS = ["room_type"]
CANDIDATE_NEIGH_COLS = ["neighbourhood", "neighborhood", "city", "location"]

# --------- Helpers ---------
def first_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Return the first column in df that matches candidate list."""
    for c in candidates:
        if c in df.columns:
            return c
    return None

def clean_price_series(series: pd.Series) -> pd.Series:
    """Clean a price column into numeric values."""
    return (
        series.astype(str)
        .str.replace(r"[^0-9.]", "", regex=True)
        .replace("", np.nan)
        .astype(float)
    )

# --------- Amenities parsing ---------
def parse_amenities_cell(cell: object) -> List[str]:
    """Parse amenities cell to a list of normalized amenity names."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return []
    text = str(cell)
    # Remove braces/quotes
    text = text.strip().strip('{}[]()')
    # split by comma
    parts = [p.strip().strip('\"\'').lower() for p in text.split(',') if p.strip()]
    # normalize common variants
    norm = []
    for p in parts:
        p = re.sub(r"\s+", " ", p)
        p = p.replace('wi-fi', 'wifi').replace('wireless internet', 'wifi')
        norm.append(p)
    return norm

def get_top_amenities(df: pd.DataFrame, top_k: int = 30, amen_col: str = 'amenities') -> List[str]:
    if amen_col not in df.columns:
        return []
    ctr = Counter()
    for cell in df[amen_col].head(200000):  # cap for speed
        ctr.update(parse_amenities_cell(cell))
    top = [a for a, _ in ctr.most_common(top_k)]
    return top

def add_amenity_features(df: pd.DataFrame, top_amenities: List[str], amen_col: str = 'amenities') -> pd.DataFrame:
    out = df.copy()
    # count
    if amen_col in out.columns:
        out['amenity_count'] = out[amen_col].apply(lambda x: len(parse_amenities_cell(x)))
    else:
        out['amenity_count'] = 0
    # binary flags for top amenities
    if top_amenities and amen_col in out.columns:
        parsed = out[amen_col].apply(parse_amenities_cell)
        amen_sets = parsed.apply(set)
        for a in top_amenities:
            col = f"amenity__{a}"
            out[col] = amen_sets.apply(lambda s: 1 if a in s else 0)
    return out

# --------- Feature matrix builder ---------
def build_feature_matrix(df: pd.DataFrame, top_amenities: List[str]) -> Tuple[pd.DataFrame, Optional[pd.Series], Dict[str, List[str]]]:
    """Return X, y, and a schema dict of chosen columns."""
    df = df.copy()

    # detect target
    target_col = first_col(df, TARGET_CANDIDATES)
    y = None
    if target_col is not None:
        y = clean_price_series(df[target_col])

    # add amenities features
    df = add_amenity_features(df, top_amenities)

    # categorical columns
    prop_col = first_col(df, CANDIDATE_PROP_COLS)
    room_col = first_col(df, CANDIDATE_ROOM_COLS)
    neigh_col = first_col(df, CANDIDATE_NEIGH_COLS)
    cat_cols = [c for c in [prop_col, room_col, neigh_col] if c is not None]

    # schema
    schema = {
        "categorical": cat_cols,
        "numeric": [c for c in df.columns if c not in cat_cols + [target_col, 'amenities']],
    }

    return df, y, schema

# --------- JSON Utilities ---------
def save_json(obj: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def load_json(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
