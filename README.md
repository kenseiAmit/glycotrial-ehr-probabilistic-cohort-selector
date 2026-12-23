<div align="center">
  <img src="assets/hero-banner.svg" alt="GlycoTrial: Probabilistic EHR Selector" width="100%" />
  <br/><br/>
  <p>
    <a href="https://github.com/kenseiAmit/glycotrial-ehr-probabilistic-cohort-selector/actions/workflows/ci.yml"><img src="https://github.com/kenseiAmit/glycotrial-ehr-probabilistic-cohort-selector/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/TensorFlow%20Probability-Variational%20Regression-FF6F00?style=flat-square&amp;logo=tensorflow&amp;logoColor=white" alt="TFP" />
    <img src="https://img.shields.io/badge/ROC--AUC-0.8408%20%2879%25%20Recall%29-16A34A?style=flat-square" alt="AUC" />
    <img src="https://img.shields.io/badge/Fairness-Aequitas%2080%25%20Parity-7C3AED?style=flat-square" alt="Aequitas" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="License" /></a>
  </p>
  <img src="assets/live-demo.svg" alt="Live Execution Trace" width="96%" />
</div>

---

![GlycoTrial Enterprise Architecture Blueprint](docs/images/architecture_blueprint.png)

Probabilistic clinical trial patient selection engine over **`71,518` unique diabetic EHR encounters**, combining zero-leakage patient-disjoint partitioning, NDC-to-generic drug rollup, **TensorFlow Probability** variational uncertainty regression (`pred_mean ± 1.96 * pred_std`), and **Aequitas** demographic parity auditing across `race` and `gender`.

---

## 1. Held-Out Test Set Benchmarks (`N = 14,304` Patients)

| Evaluation Metric | Score | Clinical Role |
| :--- | :---: | :--- |
| **ROC-AUC (Continuous `pred_mean`)** | **`0.8408`** | Ranking patients by expected hospitalization duration (`>= 5` days) |
| **Include Class Recall (`>= 5` days)** | **`79.00%`** | Capturing eligible diabetes trial candidates without under-enrollment |
| **Include Class Precision / F1** | `62.92%` / `0.7005` | Controlling screening cost per enrolled patient |
| **Weighted F1 Score** | **`0.7549`** | Balanced binary inclusion performance (`0.7590` binary AUC) |

---

## 2. Uncertainty Calibration, ROC-AUC & Aequitas Fairness Audit

| ROC-AUC Calibration (`0.8408`) | Uncertainty Intervals (`±1.96σ`) |
| :---: | :---: |
| ![ROC Curve](docs/images/roc_auc_calibration_curve.png) | ![Uncertainty](docs/images/epistemic_uncertainty_intervals.png) |
| **TPR & FPR Across Race and Sex** | **Aequitas 80% Parity Disparity** |
| ![Demographic Rates](docs/images/demographic_tpr_fpr_by_race_sex.png) | ![Aequitas](docs/images/aequitas_disparity_audit.png) |

---

## 3. Quickstart & Offline Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```


### Additional Empirical Telemetry

![Predicted Mean Length-of-Stay (>=5d Inclusion Gate) vs. Observed Stay](docs/images/predicted_los_vs_observed_cohort_gate.png)

![Variational Negative Log-Likelihood & MAE Convergence](docs/images/tfp_training_loss_and_mae.png)
