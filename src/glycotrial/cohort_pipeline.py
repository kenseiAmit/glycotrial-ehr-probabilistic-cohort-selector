"""Longitudinal EHR cohort preprocessing, NDC medication rollup, and leakage-free patient splitting."""

import numpy as np
import pandas as pd


def reduce_dimension_ndc(df: pd.DataFrame, ndc_df: pd.DataFrame) -> pd.DataFrame:
    """Map high-cardinality NDC drug codes onto canonical generic non-proprietary medication names."""
    ndc_lookup = ndc_df[["NDC_Code", "Non-proprietary Name"]].drop_duplicates(subset=["NDC_Code"])
    merged_df = pd.merge(df, ndc_lookup, left_on="ndc_code", right_on="NDC_Code", how="left")
    merged_df = merged_df.rename(columns={"Non-proprietary Name": "generic_drug_name"})
    return merged_df.drop(columns=["ndc_code", "NDC_Code"])


def select_first_encounter(df: pd.DataFrame) -> pd.DataFrame:
    """Retain strictly the earliest encounter_id per patient_nbr to prevent longitudinal patient leakage."""
    sorted_df = df.sort_values("encounter_id")
    first_encounter_values = sorted_df.groupby("patient_nbr")["encounter_id"].head(1).values
    return sorted_df[sorted_df["encounter_id"].isin(first_encounter_values)].copy()


def patient_dataset_splitter(
    df: pd.DataFrame, patient_key: str = "patient_nbr", seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform 60/20/20 patient-disjoint train/validation/test partitioning."""
    rng = np.random.RandomState(seed)
    unique_patients = df[patient_key].unique()
    shuffled = rng.permutation(unique_patients)

    n_total = len(shuffled)
    train_end = int(round(0.6 * n_total))
    val_end = int(round(0.8 * n_total))

    train_ids = set(shuffled[:train_end])
    val_ids = set(shuffled[train_end:val_end])
    test_ids = set(shuffled[val_end:])

    train = df[df[patient_key].isin(train_ids)].reset_index(drop=True)
    validation = df[df[patient_key].isin(val_ids)].reset_index(drop=True)
    test = df[df[patient_key].isin(test_ids)].reset_index(drop=True)
    return train, validation, test


def compute_binary_eligibility(df: pd.DataFrame, col: str = "pred_mean", min_days: float = 5.0) -> np.ndarray:
    """Convert continuous predicted hospitalization duration (days) to binary eligibility (>= 5 days)."""
    return (df[col].to_numpy().flatten() >= min_days).astype(int)
