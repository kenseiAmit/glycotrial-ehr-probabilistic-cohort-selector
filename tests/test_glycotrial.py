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
    assert "generic_drug_name" in reduced.columns and "ndc_code" not in reduced.columns

    first = select_first_encounter(reduced)
    assert len(first) == first["patient_nbr"].nunique() == 5

    tr, va, te = patient_dataset_splitter(first)
    assert len(tr) + len(va) + len(te) == 5
    assert set(tr["patient_nbr"]).isdisjoint(set(va["patient_nbr"]))
    assert set(tr["patient_nbr"]).isdisjoint(set(te["patient_nbr"]))


def test_probabilistic_outputs_match_reported_benchmarks():
    df = pd.read_csv(ROOT / "data/prob_output_df.csv")
    assert len(df) == 14304
    y_true = (df["actual_value"].to_numpy() >= 5.0).astype(int)
    y_pred = compute_binary_eligibility(df, "pred_mean", min_days=5.0)
    metrics = compute_classification_metrics(y_true, y_pred, df["pred_mean"].to_numpy())
    assert metrics["roc_auc"] >= 0.8350
    assert metrics["recall_include"] >= 0.7000
    assert metrics["weighted_f1"] >= 0.7000
    assert (df["pred_std"] > 0).all()
