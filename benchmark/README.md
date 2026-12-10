# eAutoMLLite 1.0 — benchmark scripts

**Release:** `v1.0-peerj`  
**Study:** *eAutoMLLite: a lightweight, cost-aware AutoML system for clinical tabular classification*  
**Authors:** Ersin Enes Eryılmaz and Erdal Kılıç

This directory contains 26 Python modules and scripts (plus the package initializer) for preparing clinical tabular datasets, comparing AutoML workflows, analysing Scout–Final selection experiments, and evaluating computational and deployment costs. The scripts are intended to be used from the root of the eAutoMLLite repository, not as a standalone Python package.

## Research scope

The accompanying article evaluates a configurable Scout–Final workflow: screening a candidate portfolio on full or subsampled training data, selecting near-optimal candidates with a cost-aware tie-break, and refitting on all outer training data. It distinguishes predictive accuracy, selection-stage CPU cost, end-to-end runtime, training memory and deployment footprint. The independent validation and deployment studies have separate pre-registrations.

Some scripts in this directory support other research on meta-learning and class imbalance. Their inclusion in the code repository does not imply that their hypotheses or results are reported in the accompanying article.

## Source, data and citation

- Software archive: [Zenodo DOI 10.5281/zenodo.25061159](https://doi.org/10.5281/zenodo.25061159).
- Development repository: [eAutoMLLite](https://github.com/ersineneseryilmaz/eAutoMLLite).
- Pre-registration collection: [OSF read-only link](https://osf.io/s4wkn/overview?view_only=356c17117e6e42c0a20d73b4b0b9d8fb).
- Research outcomes: **Supplementary Data S1**, supplied with the manuscript. It includes dataset-level comparisons, ablations, deployment and large-data outcome records, statistical summaries and numerical audit notes.

Original datasets and detailed raw run logs are omitted from the GitHub repository to limit its size. Obtain the datasets from the original providers identified in the article and Supplementary Data S1, respecting their access and redistribution terms (including PhysioNet credentials where applicable). The supplementary workbook does not contain individual patient records and must not be mistaken for a complete set of original per-split JSON logs. The registered analysis commands that consume raw run logs require those logs or new runs under the same protocol. Access to a public registration record does not itself guarantee access to restricted files.

Use the repository's root `LICENSE` (Apache License 2.0) and `CITATION.cff` for licensing and machine-readable citation information. Cite both the research article and the archived software version when using the method.

## Directory contents

The complete benchmark package contains the following files. The primary article does not report all experiments supported by the repository.

| Script | Purpose |
| --- | --- |
| `datasets.py` | Development dataset registry, cleaning, leakage handling, and group metadata. |
| `run.py` | Core Scout–Final experiment runner; full-data and fractional screening, outer splits, inner CV and per-run JSON output. |
| `analyze.py` | Scout and portfolio analyses, non-inferiority, Friedman/Nemenyi tests and optional meta-learning analyses. |
| `tables.py` | Selection-stage metrics and workbook/table generation from run records. |
| `portfolio.py` | Learns candidate portfolios from previous tasks; also used by shared analysis routines. |
| `compare_automl.py` | Matched-family and native AutoML comparisons, subprocess resource measurement, result summaries and package footprint. |
| `secilen_modeller.py` | Summarises selected model families from comparison run records. |
| `confirm.py` | Independent small-data validation: pre-registration, verification, intake, checks and registered analysis. |
| `buyuk_veri.py` | Large-data validation: intake, leakage audit, eligibility checks, pre-registration and analysis. |
| `scaling.py` | Cardiovascular data scaling experiment at six dataset sizes. |
| `hpo_compare.py` | Tuned-model comparison using the same outer split and candidate-level trial budgets. |
| `duyarlilik_analizi.py` | Reanalyses screening results across metrics and dataset exclusions using run JSON files. |
| `iki_yonlu_esdegerlik.py` | Exploratory two-sided equivalence (TOST) analysis requiring its original input tables and large-data outputs; distinct from one-sided non-inferiority. |
| `hafiflik.py` | Registered Docker deployment evaluation: build, checks, budgets, memory caps, cold start and statistical analysis. |
| `hafiflik_duzeltme.py` | Post hoc reruns of original TabPFN timeouts, disabling latency measurement. |
| `openml_sources.py` | Downloads and prepares OpenML-CC18 source tasks for meta-learning. |
| `meta_eval.py` | Meta-learning evaluation using clinical target and OpenML source run profiles. |
| `add_landmarks.py` | Adds outer-training-only landmark meta-features to existing JSON profiles. |
| `hpo_warmstart.py` | Cold versus warm-started hyperparameter optimisation experiments. |
| `neural_meta_case.py` | Multicentre cardiac neural meta-learning case study. |
| `sinirsel_meta_onkayit.py` | Registered multicentre neural meta-learning replication. |
| `meta_dengesiz.py` | Registered meta-recommendation validation on large imbalanced clinical datasets. |
| `dengesizlik.py` | Exploratory class-weighting and threshold-sensitive model selection. |
| `dengesizlik_onkayit.py` | Registered validation of class-imbalance/threshold-sensitive selection. |
| `xai_eval.py` | SHAP-based feature selection evaluation, including predictive performance and resource cost. |
| `portfolio_eval_script_ornek.py` | Historical example of portfolio evaluation; contains hard-coded local paths, not a general-purpose entry point. |
| `__init__.py` | Package initializer. |
| `requirements.txt` | Benchmark-specific additional dependencies: matplotlib 3.10.8 and openpyxl 3.1.5. |
| `README.md` | This documentation. |

## Environment and required supporting files

Use the archived release rather than a later development version. The matched-family experiment was conducted with Python 3.12.6 on Windows 11; the deployment protocol defines a Python 3.11 slim Debian base image. Install the core environment with the root dependency file:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell (instead of the preceding command):
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r benchmark/requirements.txt
```

The benchmark also uses NumPy, pandas, SciPy, scikit-learn, joblib, psutil, matplotlib and, for spreadsheet intake, an Excel reader such as openpyxl. Frameworks may require separate virtual environments or containers. The experimental framework versions include FLAML 2.8.0, AutoGluon 1.6.3, H2O 3.46.0.12 (with Java), TPOT 1.1.0, and TabPFN 10.2.0 for the deployment study. The Docker build definitions, when available, are the authoritative deployment environment specifications. TabPFN requires compatible model weights/cache and compliance with its access terms.

**Prerequisites.** The benchmark package includes `run.py`, `tables.py`, `portfolio.py`, `meta_eval.py` and the other modules listed above. It is part of the full eAutoMLLite project, not a standalone distribution: the root `eautomllite/` package and root dependency file are required. Container experiments additionally require the six framework Dockerfiles under `docker/hafiflik/`, the original registration files, dataset specifications, and model weights where applicable. These root-level resources are not part of the benchmark subdirectory itself. Preserve the exact experimental release and registration checksums; do not re-lock a historical experiment. Verify the prepared dataset identities and configurations before running a full replication.


## 1. Prepare development datasets

Download the original files and place them in a local directory (e.g. `raw_data/`). The `DATASETS` registry in `datasets.py` defines expected filenames, target columns, dataset families and dataset-specific processing. Among other rules, it handles grouped Parkinson's voice records, removes selected post-outcome variables, and uses registry-specific duplicate policies. The preparation script skips files that are absent: verify that the generated registry and dataset summary contain the intended 19 tasks before running a complete comparison.

```bash
python -m benchmark.datasets --raw-dir raw_data --out-dir benchmark_data
```

Outputs: processed CSV files, `benchmark_data/registry.json` and `benchmark_data/dataset_summary.csv`. Do not enable `--keep-leaky` for the primary experiment.

## 2. AutoML comparison

The experiment uses three outer splits (seeds 0, 1, 2), one thread, weighted F1 and the same broad candidate families where applicable. The nominal competitor budget in equal-budget mode is the eAutoMLLite wall time for the corresponding split, floored at 30 seconds; it is not a guarantee of observed wall-time equality. Exploratory AutoGluon bagging is separately represented by `autogluon_bag`.

```bash
python -m benchmark.compare_automl run --data-dir benchmark_data --out-dir automl_comparison --setting kontrollu --frameworks eautomllite flaml autogluon h2o tpot autogluon_bag --seeds 0 1 2 --threads 1 --budget-mode esit --min-budget 30
python -m benchmark.compare_automl run --data-dir benchmark_data --out-dir automl_comparison --setting varsayilan --frameworks eautomllite flaml autogluon h2o tpot autogluon_bag --seeds 0 1 2 --threads 1 --budget-mode esit --min-budget 30
python -m benchmark.compare_automl analyze --out-dir automl_comparison
python -m benchmark.compare_automl footprint --frameworks eautomllite flaml autogluon h2o tpot --out-dir automl_comparison
```

For incompatible framework dependencies, use the `--python-map` option with a JSON mapping from framework identifier to the corresponding Python executable. The analysis consumes `automl_comparison/raw/*.json`, and exports status counts, per-dataset means and a Markdown summary. In particular, the exported `veri_kumesi_bazinda.csv` rounds numeric means to four decimal places, whereas the Friedman test in the script uses the in-memory means before that export. Rounding may introduce ties and affect ranks.

## 3. Scout and portfolio ablation

The included `run.py` evaluates the full reference and Scout fractions in one experiment. The following example sets the recorded development split count, fractions, weighted F1 and inner CV explicitly. The model list defaults to the release configuration; confirm that it matches the manuscript's twelve-model experimental library, and use `--models` to specify the recorded list if necessary. A small smoke test is not a substitute for the full protocol. Each dataset/seed result is saved independently; use a new output directory if changing settings.

```bash
# Smoke test (separate output folder)
python -m benchmark.run --data-dir benchmark_data --out-dir benchmark_smoke --datasets diabetes heart_cleveland --seeds 0 --cv-repeats 1

# Full development experiment
python -m benchmark.run --data-dir benchmark_data --out-dir benchmark_results --seeds 0 1 2 3 4 --fractions 15 20 25 30 --metric f1_weighted --test-size 0.2 --cv-splits 5 --cv-repeats 5
python -m benchmark.analyze --results-dir benchmark_results --metric f1_weighted --delta 0.01 --skip-meta
python -m benchmark.duyarlilik_analizi --raw-dir benchmark_results/raw_f1_weighted --out duyarlilik_tablosu.csv
```

The statistical unit is the dataset, not individual seeds. Non-inferiority uses a 0.01 weighted F1 loss margin and paired dataset-level analysis. Preserve the registered protocol and distinguish original results from any later recalculations using released summaries.

## 4. Independent validation

The small-data workflow uses `confirm.py` and its original dataset specification `validation_datasets.json`. The large-data workflow uses `buyuk_veri.py`, `buyuk_veri_spec.json` and the original prepared-data scripts or equivalent source intake under the registered rules. Use the existing registrations for historical replication; the `lock` commands are only for a genuinely new prospective study before data inspection.

```bash
python -m benchmark.confirm verify
python -m benchmark.confirm intake --spec validation_datasets.json
python -m benchmark.confirm check
python -m benchmark.run --data-dir benchmark_data_validation --out-dir validation_results --seeds 0 1 2 3 4 --fractions 15 20 25 30 --metric f1_weighted --test-size 0.2 --cv-splits 5 --cv-repeats 5
python -m benchmark.confirm analyze

python -m benchmark.buyuk_veri intake --spec buyuk_veri_spec.json
python -m benchmark.buyuk_veri audit
python -m benchmark.buyuk_veri check
python -m benchmark.run --data-dir benchmark_data_buyuk --out-dir buyuk_results --seeds 0 1 2 --cv-repeats 1
python -m benchmark.buyuk_veri analyze
```

These steps require the registered input data, reference datasets and results where needed for overlap checks or code/data fingerprint verification.

## 5. Scaling and tuned-model comparisons

The scaling script uses the original cardiovascular source CSV and the same configured portfolio; the default sizes are 1,000, 2,000, 5,000, 10,000, 20,000 and all cleaned rows (`0`). Use the same preparation rules and recorded configuration as in the article.

```bash
python -m benchmark.scaling prepare --raw cardio_train.csv --out-dir benchmark_scaling
python -m benchmark.scaling run --out-dir benchmark_scaling --sizes 1000 2000 5000 10000 20000 0 --seeds 0 1 2 3 4 --cv-repeats 1
python -m benchmark.scaling analyze --out-dir benchmark_scaling
```

The tuned-model comparison uses a separate protocol: three outer splits, 15 trials per model, and a 100% versus 25% screening comparison. Confirm the same candidate set and reference results before executing.

```bash
python -m benchmark.hpo_compare run --data-dir benchmark_data --out-dir hpo_compare --seeds 0 1 2 --fractions 100 25 --trials 15 --workers 1
python -m benchmark.hpo_compare analyze --out-dir hpo_compare --default-dir benchmark_results/raw_f1_weighted
```

For model-selection frequencies from the AutoML comparison:

```bash
python -m benchmark.secilen_modeller --out-dir automl_comparison
```

## 6. Docker deployment benchmark

The six systems are eAutoMLLite, FLAML, AutoGluon, H2O, TPOT and TabPFN. The primary workflow uses one CPU core and one thread, nominal budgets of 10, 30, 60 and 180 s for budgeted competitors, a 4 GB cap for the primary comparisons, and constrained runs at 512 MB, 1 GB and 2 GB. The original Docker definitions and TabPFN weights/cache must be available before use. The local engine is a smoke-test option, not equivalent to the registered container comparison.

```bash
python -m benchmark.hafiflik verify
python -m benchmark.hafiflik build
python -m benchmark.hafiflik check
python -m benchmark.hafiflik butce
python -m benchmark.hafiflik bellek
python -m benchmark.hafiflik soguk
python -m benchmark.hafiflik analyze
```

Defaults: `benchmark_data_validation/` for prepared datasets, `hafiflik_sonuclar/` for output and `tabpfn_agirliklar/` for the TabPFN cache. Original registered failed accuracy runs use majority-class fallback scores.

### TabPFN sensitivity analysis

The original timing protocol consumed part of TabPFN's 1,800 s run limit. The separate script reruns only original timed-out cases without latency measurement, retaining the same split, image, memory cap and time limit. It does not overwrite the primary registered results.

```bash
python -m benchmark.hafiflik_duzeltme run
python -m benchmark.hafiflik_duzeltme analyze
```

This requires original deployment timeout records; the separate output directory defaults to `hafiflik_sonuclar_duzeltme/`.

## 7. Recalculate the native-configuration Friedman test from released summary data

For a lightweight statistical check without patient data or raw per-split logs, use the `System comparisons` worksheet in Supplementary Data S1. The following snippet uses the six native configurations, including exploratory bagging, on the 19 development datasets.

```python
import pandas as pd
from scipy.stats import friedmanchisquare

df = pd.read_excel("Supplementary_Data_S1.xlsx", sheet_name="System comparisons")
native = df[df["Configuration"].str.lower() == "native"]
wide = native.pivot(index="Dataset", columns="System", values="Weighted F1").dropna()
assert wide.shape == (19, 6)
stat, p = friedmanchisquare(*(wide[col].to_numpy() for col in wide))
print(f"Friedman chi-square = {stat:.4f}; p = {p:.5f}")
```

Use the actual downloaded workbook filename if it differs. Expected summary-data result: chi-square = 10.4773; p = 0.06279. The original reported analysis gave chi-square = 10.99; p = 0.052. Both results are non-significant at 0.05. The numerical audit in Supplementary Data S1 distinguishes the two results; the original full-precision run-level scores are needed for an exact replication of the original statistic.

## 8. Additional research modules (outside the primary article)

The repository also includes code for meta-learning, neural adaptation, class-imbalance and threshold-sensitive selection, and explainability experiments. These modules are documented for navigation and reproducibility; their experimental findings are not part of the lightweight AutoML article. Some use additional source datasets, model packages (such as OpenML, Optuna or SHAP), raw run profiles, and pre-registration specifications. Use the appropriate archived protocol and original inputs.

| Area | Entry points |
| --- | --- |
| OpenML source preparation | `python -m benchmark.openml_sources --help` |
| Meta-learning evaluation | `python -m benchmark.meta_eval --help` |
| Landmarker features | `python -m benchmark.add_landmarks --help` |
| Warm-start HPO | `python -m benchmark.hpo_warmstart --help` (cold, warm, analyze) |
| Neural case study | `python -m benchmark.neural_meta_case --help` |
| Registered neural replication | `python -m benchmark.sinirsel_meta_onkayit --help` (lock, check, run, analyze) |
| Meta-learning on imbalanced data | `python -m benchmark.meta_dengesiz --help` |
| Exploratory imbalance | `python -m benchmark.dengesizlik --help` (smoke, run, analyze) |
| Registered imbalance validation | `python -m benchmark.dengesizlik_onkayit --help` |
| Explainability | `python -m benchmark.xai_eval --help` |
| Exploratory two-sided equivalence | `python -m benchmark.iki_yonlu_esdegerlik --help` |

The `portfolio_eval_script_ornek.py` example takes a seed argument and uses hard-coded local paths; it needs adaptation to the actual result directories before execution. The `portfolio.py` and `tables.py` modules are imported by other scripts; they are not independent CLI commands.

## Reproducibility notes

Keep original pre-registration files and checksums unchanged. Generated `__pycache__/` directories, `*.pyc` files, virtual environments, dataset downloads and result caches should not be tracked in Git. The directory can be distributed without generated bytecode; Python regenerates it as needed. Record software versions, hardware, prepared dataset identities, split seeds, resource limits, failures, and outputs when rerunning experiments. Timing and resource measurements are hardware/environment-specific; exact time values are not guaranteed on other machines. The primary article is a benchmark of model selection and computational costs, not a clinical validation of patient-level deployment.
