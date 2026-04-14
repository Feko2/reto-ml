from pathlib import Path


def project_root() -> Path:
    """Repository root (parent of ``src``)."""
    return Path(__file__).resolve().parents[2]


def default_teaser_path() -> Path:
    return project_root() / "data" / "NPFCtest_DataTeaser.xlsx"
