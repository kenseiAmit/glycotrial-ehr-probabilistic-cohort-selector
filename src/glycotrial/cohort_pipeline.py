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

