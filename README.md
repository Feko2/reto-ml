# NPFC multimodal temporal analysis

Analysis workspace for the **NPFC** cognitive-affective dataset: synchronized **EEG** band powers, **EDA**, **BVP** / heart rate, **temperature**, **facial emotion** probabilities, task segmentation, and demographics. The code focuses on **temporal structure** (transitions, lag, cross-modal agreement), not task classification as the main outcome.

Teaser data ships as a spreadsheet; a full CSV can be used locally for heavier pipelines. See `docs/context.md` for research questions and planned analysis phases, and `docs/data-10-00103-v2.pdf` for the dataset descriptor (MDPI *Data*).

## Requirements

- Python **3.9+** (see `pyproject.toml`)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

For a slimmer install (library only, no Jupyter stack), use `pip install -e .` and optionally `pip install -e ".[dev]"`.

Point your IDE or Jupyter at the `.venv` kernel when opening notebooks under `notebooks/`.

## Data

Place files under `data/`:

| File | Role |
|------|------|
| `NPFCtest_DataTeaser.xlsx` | Public teaser slice (default for `load_teaser()`) |
| `NPFC-Test_Database_V2.csv` | Full database CSV (optional; **gitignored** — keep local) |

Paths are also exposed as `npfc.DEFAULT_TEASER_PATH` and `npfc.DEFAULT_FULL_CSV_PATH`.

## Notebooks

Notebooks are ordered for a linear read-through:

| Notebook | Topic |
|----------|--------|
| `notebooks/00_data_loading_and_inspection.ipynb` | Load data, schema, quick inspection |
| `notebooks/01_phenomenon_1_temporal_asynchrony.ipynb` | Temporal asynchrony across modalities |
| `notebooks/02_phenomenon_2_algorithm_disagreement.ipynb` | Disagreement between change-detection views |
| `notebooks/03_preliminary_transition_cost.ipynb` | Preliminary transition-cost analysis |
| `notebooks/04_phenomenon_4_math_load.ipynb` | Math-task load |
| `notebooks/05_phenomenon_5_writing_tasks.ipynb` | Writing-task repetition and load |

Figures are written under `outputs/figures/` (versioned as project deliverables).

### Regenerating notebooks from scripts

Executable notebooks can be rebuilt from `scripts/build_notebooks/` (each script assembles cells and runs them via `nbclient`). From the repo root, with the same environment as above:

```bash
python scripts/build_notebooks/build_00_data_loading_and_inspection.py
# … or any other `build_NN_*.py` in that folder
```

## Repository layout

- `data/` — local spreadsheets / CSV (large files not committed; see `.gitignore`)
- `docs/` — research context (`context.md`) and dataset paper PDF
- `notebooks/` — analysis notebooks
- `outputs/figures/` — exported figures
- `scripts/build_notebooks/` — notebook builders and `_common.py`
- `src/npfc/` — loading (`load_teaser`, `load_full_database`), schema (`COLUMN_GROUPS`, task helpers), `preprocessing`, `metrics`, and `viz` plotting helpers

## Python API

```python
from npfc import (
    load_teaser,
    load_full_database,
    COLUMN_GROUPS,
    feature_columns,
    plot_multimodal_timeline,
)

df_teaser = load_teaser()
# df_full = load_full_database()  # requires data/NPFC-Test_Database_V2.csv locally
```
