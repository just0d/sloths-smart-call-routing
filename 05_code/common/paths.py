"""Shared paths and file-name helpers for the Sloths Project.

Usage (first cell of every notebook):
    from google.colab import drive; drive.mount("/content/drive")
    import sys; sys.path.append("/content/drive/MyDrive/Sloths Project/05_code/common")
    from paths import *
"""
import zipfile
from pathlib import Path

ROOT = Path("/content/drive/MyDrive/Sloths Project")
PLAN = ROOT / "01_plan"
RAW = ROOT / "02_raw_data"
PROC = ROOT / "03_processed"
CONFIG = ROOT / "04_config"
CODE = ROOT / "05_code"
MODELS = ROOT / "06_models"
OUT = ROOT / "07_outputs"
ASR_OUT = OUT / "asr"
PREDS = OUT / "preds"
RESULTS = OUT / "results"
FIGS = ROOT / "08_figures"
DEMO = ROOT / "09_demo"
REPORT = ROOT / "10_report"

LOCAL = Path("/content/local")  # fast disk on the Colab machine, wiped each session
SEED = 42

DATASETS = {"b77_test", "hvb_val", "hvb_test", "minds_en"}
ASR_NAMES = {"gold", "whisper_base_en_zs", "whisper_small_en_zs",
             "whisper_small_en_prompt", "whisper_small_en_ft", "whisper_base_en_ft"}
CLF_NAMES = {"tfidf_b77", "distilbert_b77", "distilbert_aug", "llm"}
DEPARTMENTS = ["Card Services", "Transfers & Payments", "Cash, Top-ups & FX",
               "Account & Security", "General & Branch"]


def _check(value, allowed, kind):
    if value not in allowed:
        raise ValueError(f"{kind} '{value}' is not one of {sorted(allowed)}")


def asr_file(asr, dataset):
    """07_outputs/asr/{asr}__{dataset}.csv"""
    _check(asr, ASR_NAMES, "asr"); _check(dataset, DATASETS, "dataset")
    return ASR_OUT / f"{asr}__{dataset}.csv"


def preds_file(clf, asr, dataset):
    """07_outputs/preds/{clf}__{asr}__{dataset}.csv"""
    _check(clf, CLF_NAMES, "clf"); _check(asr, ASR_NAMES, "asr"); _check(dataset, DATASETS, "dataset")
    return PREDS / f"{clf}__{asr}__{dataset}.csv"


def fig_file(wp, what):
    """08_figures/{wp}_{what}.png"""
    return FIGS / f"{wp}_{what}.png"


def unzip_clips(name):
    """Copy 03_processed/clips_{name}.zip to the Colab disk once per session; return the clip folder."""
    target = LOCAL / f"clips_{name}"
    if not target.exists():
        target.mkdir(parents=True)
        with zipfile.ZipFile(PROC / f"clips_{name}.zip") as z:
            z.extractall(target)
    return target


def check_setup():
    missing = [p.name for p in [PLAN, RAW, PROC, CONFIG, CODE, MODELS, OUT, FIGS, DEMO, REPORT] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Not found under {ROOT}: {missing}. Did you add the Drive shortcut to My Drive?")
    print("Sloths Project OK")
