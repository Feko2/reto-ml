from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

DEFAULT_TEASER_PATH = DATA_DIR / "NPFCtest_DataTeaser.xlsx"
TEASER_SHEET = "npfc_alldata_teaser"

DEFAULT_FULL_CSV_PATH = DATA_DIR / "NPFC-Test_Database_V2.csv"
