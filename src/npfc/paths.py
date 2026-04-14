from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
DEFAULT_TEASER_PATH = PROJECT_ROOT / "data" / "NPFCtest_DataTeaser.xlsx"
TEASER_SHEET = "npfc_alldata_teaser"
