from pathlib import Path
import numpy as np
import pandas as pd
from glycotrial.cohort_pipeline import (
    compute_binary_eligibility,
    patient_dataset_splitter,
    reduce_dimension_ndc,
    select_first_encounter,
)
from glycotrial.metrics import compute_classification_metrics

ROOT = Path(__file__).resolve().parents[1]


def test_ndc_lookup_rollup_and_patient_disjoint_split():
    ndc_df = pd.read_csv(ROOT / "data/ndc_lookup_table.csv")
    sample_codes = ndc_df["NDC_Code"].dropna().head(4).tolist()
    df = pd.DataFrame(
        {
            "encounter_id": [101, 102, 103, 104, 105, 106],
            "patient_nbr": [1, 1, 2, 3, 4, 5],
            "ndc_code": [sample_codes[0], sample_codes[1], sample_codes[0], sample_codes[2], sample_codes[3], sample_codes[0]],
        }
    )
    reduced = reduce_dimension_ndc(df, ndc_df)
