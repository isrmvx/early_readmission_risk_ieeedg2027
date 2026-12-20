# Early readmission risk in diabetes care: how much do clinical data change follow-up lists?

Code, data and results for the paper of the same title (I. Raimbayev, Z. Lamasheva and M. Sergaziyev, Astana IT University). The manuscript is in `paper/`.

The study asks what happens to a fixed-length follow-up list when laboratory and medication fields are added to a discharge-time readmission model that already uses prior utilization and diagnoses. On the public UCI "Diabetes 130-US Hospitals" data, with three classifiers and 10% capacity:

- The added fields did not change the number of early readmissions captured in any detectable way.
- They still replaced 9.6% to 17.0% of the selected discharges.
- More than half of that turnover also appeared when the added fields were shuffled, so that each discharge received the fields of another patient.

## Reproduce

Python 3.12 is required. The package versions are pinned in `requirements.txt`.

    python -m venv .venv
    .venv\Scripts\activate            (Linux and macOS: source .venv/bin/activate)
    python -m pip install -r requirements.txt
    python reproduce.py

`reproduce.py` rebuilds everything from `uci.zip` and finishes with a check. The last line should read:

    PASS - 18 result files match expected/ and 117 table cells match the paper (Tables II-V).

The run took 16 minutes on a 20-core Windows 11 machine. It needs no network access and no GPU.

To check the committed results without retraining, run `python verify.py` alone.

## Contents

| Path | What it is |
|---|---|
| `uci.zip` | The unmodified UCI archive (`diabetic_data.csv`, `IDS_mapping.csv`). `run.py` checks its SHA-256. |
| `reproduce.py` | Runs all steps below in order. |
| `run.py` | Cohort, patient-level split, preprocessing and the 15 fitted models (3 classifiers × 5 feature sets). |
| `evaluate.py` | Capture at five capacities, list changes between feature sets, calibration groups, paired patient-bootstrap intervals. |
| `checks.py` | Consistency checks on the saved scores; two post hoc analyses that the paper does not report. |
| `baselines.py` | Shuffled-field baselines (across all encounters and within strata), seed and training-resample baselines, one discharge per patient, 20 further patient splits. |
| `figures.py` | Figures 1 and 2 of the paper. |
| `review_csv.py` | Spreadsheet export of the main comparison (one row per test discharge). |
| `verify.py` | Compares `results/` with `expected/` and recomputes every cell of Tables II–V of the paper. |
| `results/` | Output of the run: result tables (CSV, JSON), the saved predictions of every model and the partition indices. |
| `figures/` | Figures 1 and 2 as PNG and PDF. |
| `expected/` | Reference copies of the result tables, and the tables of the paper as printed (`manuscript_tables.json`). |
| `paper/` | The manuscript (Word and PDF). |

## Where each table and figure comes from

| In the paper | File in `results/` |
|---|---|
| Cohort and partition counts (Sections III-A, III-C, IV-A) | `flow.csv` |
| Table I (feature sets) | `features.json` |
| Table II | `metrics.csv`, `capacity.csv` |
| Table III, Fig. 1 | `changes.csv`, `paired_bootstrap.csv` |
| Table IV, Fig. 2 | `baseline_placebo.csv`, `baseline_seed.csv`, `baseline_resample.csv`, `splits.csv` |
| Table V | `one_per_patient.csv` |
| One random encounter per patient (Section IV-D) | `one_per_patient_random.csv` |
| Feature ablation (Section IV-E) | `capacity.csv` |
| Predicted and observed risk among the selected discharges (Section IV-E) | `calibration.csv`, decile 10 |
| Slot concentration, correlations kept by each shuffling scheme | `supplement.json` |
| Summary of the figures quoted in the text | `baselines_summary.json` |

In `baseline_placebo.csv` the column `scheme` is `shuffled` (fields shuffled across all encounters) or `conditional` (shuffled within strata). `sensitivity.csv` holds two post hoc analyses that are not reported in the paper: discharges to home (`draw` = −1) and an earlier set of one-encounter-per-patient draws (`draw` ≥ 0).

Saved predictions are in `results/<partition>_<model>_<set>.npy`, aligned with the arrays `y`, `groups`, `tie` and `index` in `results/<partition>.npz`. `index` refers to the eligible cohort in the original file order.

Two files are produced by the run but not kept in the repository, because they are large and regenerated: `results/eligible.csv.gz` (the eligible cohort) and `results/review_test.csv` (scores and ranks of every test discharge).

## Data

The data are the "Diabetes 130-US Hospitals for Years 1999–2008" dataset from the UCI Machine Learning Repository, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

- Source: https://doi.org/10.24432/C5230J
- Citation: J. Clore, K. Cios, J. DeShazo and B. Strack, "Diabetes 130-US Hospitals for Years 1999–2008," UCI Machine Learning Repository, 2014.
- Original description: B. Strack et al., "Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records," BioMed Research International, 2014, Art. 781670, https://doi.org/10.1155/2014/781670.
- `uci.zip` is the archive as distributed by UCI, unchanged. SHA-256: `f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a`.

The result tables and predictions in this repository are our own computations on these data.

## Licence

The code is released under the GNU General Public License v3.0 (see `LICENSE`). The dataset in `uci.zip` remains under CC BY 4.0, as described above.

## Method in brief

- **Cohort.** 101,766 encounters; excluded are death dispositions (codes 11, 19, 20, 21), hospice dispositions (13, 14) and three records with an invalid gender entry, leaving 99,340 encounters from 69,987 patients. The outcome is a recorded readmission in fewer than 30 days.
- **Feature sets.** A: basic discharge data. B: A plus prior utilization and diagnoses. C: B plus laboratory fields. D: C plus medication fields. B+M (`Bmed` in the files): B plus medication fields.
- **Models.** Logistic regression, random forest and XGBoost with fixed settings and no tuning. Logistic regression is solved to convergence (`newton-cholesky`, tolerance 1e-8).
- **Split.** Patients are split 70% / 15% / 15% into training, validation and test partitions; all encounters of a patient stay in one partition.
- **Selection.** Each model selects the 10% of test discharges with the highest score (1,495 of 14,948); 1%, 5%, 20% and 30% are secondary.

## Random seeds

| Use | Seed |
|---|---|
| Main patient split (two steps) | 42, 43 |
| Random forest and XGBoost | 42 |
| Tie-breaking permutation | 45 |
| Paired patient bootstrap (1,000 draws) | 1042 |
| Shuffled fields across all encounters, 10 permutations | 500–509 |
| Shuffled fields within strata, 10 permutations | 600–609 |
| Random forest seed baseline | 42–51 |
| Training-patient bootstrap resamples | 900–919 |
| 20 further patient splits (first step; second step adds 1000) | 100–119 |
| One random encounter per patient, 100 draws | 321 |
| Post hoc draws in `checks.py` | 143 |

## Reproducibility notes

- The complete pipeline was run on Windows 11 with Python 3.12.16. It has not been rerun on Linux or macOS.
- Tree-based scores can differ in the last bits between platforms. `verify.py` allows an absolute difference of 1e-8 in the result tables; a difference beyond that on another platform should be reported with the output of `verify.py`.
- The patient split depends on the patient identifier being read as an integer, which is what the scripts do.
- The scripts rely on `assert` statements, so Python must not be started with `-O`.
