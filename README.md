# NPFC multimodal study (teaser data)

Workspace for analyzing the public **NPFCtest_DataTeaser** slice: EEG band powers, EDA, BVP, temperature, facial emotion probabilities, task segmentation, and demographics.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Open `notebooks/01_data_exploration.ipynb` and select the `.venv` kernel.

## Layout

- `data/` — teaser spreadsheet (not versioned if you add full data; keep large files local).
- `docs/context.md` — research questions and analysis phases.
- `docs/data-10-00103-v2.pdf` — dataset descriptor (MDPI *Data*).
- `src/npfc/` — `load_teaser`, column groups, plotting helpers.

## Python API

```python
from npfc import load_teaser, COLUMN_GROUPS, feature_columns, plot_multimodal_timeline

df = load_teaser()
```
