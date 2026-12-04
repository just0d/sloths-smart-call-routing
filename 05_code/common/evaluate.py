"""Shared evaluation for the Sloths Project.

Evaluate classifier predictions on BANKING77, HVB, or MInDS without retraining.

Examples (after the normal Colab setup):
    from evaluate import evaluate
    result = evaluate(preds_file('distilbert_b77', 'gold', 'b77_test'),
                      PROC / 'banking77.parquet')

    result = evaluate(preds_file('distilbert_b77', 'gold', 'hvb_test'),
                      PROC / 'hvb_routing.parquet')

Predictions must identify utterances by utt_id. Supported columns are
utt_id, pred_dept, pred_intent, confidence; legacy predicted_department and
predicted_intent also work, with a warning.

The file never writes or modifies trained models or prediction CSVs.
It only optionally writes a confusion-matrix PNG to 08_figures.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

try:
    from paths import DATASETS, DEPARTMENTS, FIGS, SEED
except ImportError:
    # Permit local/synthetic tests without mounting the shared Drive.
    DEPARTMENTS = [
        "Card Services", "Transfers & Payments", "Cash, Top-ups & FX",
        "Account & Security", "General & Branch",
    ]
    DATASETS = {"b77_test", "hvb_val", "hvb_test", "minds_en"}
    FIGS = Path(".")
    SEED = 42

__all__ = ["evaluate"]
logger = logging.getLogger(__name__)
PathLike = Union[str, Path]

_SPLIT_FOR_DATASET = {
    "b77_test": "test", "hvb_val": "val", "hvb_test": "test", "minds_en": "test"
}
# BANKING77 is the only dataset where the gold intents and B77 model intents
# are directly comparable by default. HVB and MInDS use different label sets.
_INTENT_COMPARABLE = {"b77_test"}


def _dataset_from_filename(path: Path) -> Optional[str]:
    """Infer a dataset from {clf}__{asr}__{dataset}.csv, when possible.

    Accept descriptive HVB first-30s suffixes as the *hvb_test* gold split.
    The filename is retained in the figure name, so segment/30s figures differ.
    """
    token = path.stem.split("__")[-1].lower()
    if token in DATASETS:
        return token
    if token.startswith(("hvb_test_", "hvb_first30", "hvb_30s")):
        return "hvb_test"
    return None


def _clean_ids(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Normalise utt_id and reject blanks, missing values, and duplicates."""
    if df["utt_id"].isna().any():
        raise ValueError(f"{name} has missing utt_id values")
    df = df.copy()
    df["utt_id"] = df["utt_id"].astype(str).str.strip()
    if (df["utt_id"] == "").any():
        raise ValueError(f"{name} has blank utt_id values")
    duplicates = df.loc[df["utt_id"].duplicated(), "utt_id"]
    if not duplicates.empty:
        raise ValueError(
            f"{name} has {len(duplicates)} duplicate utt_id values, "
            f"e.g. {duplicates.head(3).tolist()}"
        )
    return df


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(
            f"{name} file missing column(s) {missing}; found {list(df.columns)}"
        )


def _standardise_prediction_columns(predictions: pd.DataFrame) -> pd.DataFrame:
    """Accept the earlier file naming without silently choosing between both."""
    aliases = {
        "predicted_department": "pred_dept",
        "predicted_intent": "pred_intent",
    }
    predictions = predictions.copy()
    for older, current in aliases.items():
        if older in predictions.columns:
            if current in predictions.columns:
                raise ValueError(
                    f"Prediction CSV contains both '{older}' and '{current}'; "
                    "keep only the current column to avoid ambiguity."
                )
            logger.warning(
                "Column '%s' is an older name; using '%s'. "
                "Confirm you have the latest predictions CSV.", older, current
            )
            predictions = predictions.rename(columns={older: current})
    return predictions


def _bootstrap_accuracy_ci(actual, predicted, n_resamples: int = 1000,
                           seed: int = SEED, alpha: float = 0.05) -> tuple[float, float]:
    """95%% percentile bootstrap confidence interval for department accuracy."""
    if not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    correct = (np.asarray(actual) == np.asarray(predicted)).astype(float)
    n = len(correct)
    if n == 0:
        raise ValueError("Cannot bootstrap an empty sample")
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    chunk = max(1, 2_000_000 // n)
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        sample_indices = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = correct[sample_indices].mean(axis=1)
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def _save_confusion_matrix(y_true, y_pred, output_png: Path, title: str) -> None:
    output_png.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=DEPARTMENTS)
    fig, ax = plt.subplots(figsize=(10, 8))
    try:
        ConfusionMatrixDisplay(matrix, display_labels=DEPARTMENTS).plot(
            ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False, values_format="d"
        )
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(output_png, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def _verify_decoding(predictions: pd.DataFrame, asr_csv: Optional[PathLike],
                     required_decoding: Optional[str]) -> None:
    """Optionally verify that predictions come only from v2 ASR transcripts.

    Pass asr_csv for the shared 07_outputs/asr file when the predictions CSV
    does not itself include a 'decoding' column. Human/gold transcripts do not
    have a Whisper decoding version, so leave this check off for asr='gold'.
    """
    if required_decoding is None:
        return
    if "decoding" in predictions.columns:
        used = predictions["decoding"].astype(str).str.strip()
    elif asr_csv is not None:
        src = Path(asr_csv)
        if not src.is_file():
            raise FileNotFoundError(f"ASR transcript CSV not found: {src}")
        asr = pd.read_csv(src, dtype={"utt_id": str})
        _require_columns(asr, ["utt_id", "decoding"], "ASR transcript")
        asr = _clean_ids(asr, "ASR transcripts")
        check = predictions[["utt_id"]].merge(
            asr[["utt_id", "decoding"]], on="utt_id", how="left", validate="one_to_one"
        )
        if check["decoding"].isna().any():
            raise ValueError("Some prediction utt_id values have no matching ASR transcript")
        used = check["decoding"].astype(str).str.strip()
    else:
        raise ValueError(
            "Cannot verify decoding version: pass asr_csv=... or use "
            "a prediction CSV containing a 'decoding' column."
        )
    if not used.eq(required_decoding).all():
        wrong = used[used != required_decoding]
        raise ValueError(
            f"Found {len(wrong)} predictions not marked decoding='{required_decoding}'. "
            "Use only the approved ASR transcript version."
        )


def evaluate(preds_csv: PathLike, gold_parquet: PathLike,
             output_png: Optional[PathLike] = None, *,
             save_figure: bool = True, intent_metrics: Optional[bool] = None,
             n_resamples: int = 1000, dataset: Optional[str] = None,
             asr_csv: Optional[PathLike] = None,
             required_decoding: Optional[str] = None) -> dict:
    """Evaluate shared prediction CSV against the corresponding gold Parquet.

    Parameters:
      preds_csv: predictions with utt_id and pred_dept (pred_intent optional).
      gold_parquet: gold labels with utt_id, department (intent/split optional).
      output_png: optional confusion-matrix path. Defaults to a *model- and
                  dataset-specific* path in 08_figures; existing PNG at this
                  exact path is replaced on rerun, never appended.
      save_figure: False for quick evaluation without writing a PNG.
      intent_metrics: by default only on BANKING77, since other datasets have
                      noncomparable intent labels.
      n_resamples: default 1000 for the 95% accuracy bootstrap interval.
      dataset: optional explicit dataset (b77_test/hvb_val/hvb_test/minds_en)
               when a prediction filename does not follow the naming convention.
      asr_csv/required_decoding: optionally check v2 for Whisper predictions,
                                 e.g. asr_csv=asr_file(...), required_decoding='v2'.
                                 Not needed for gold/human transcripts.

    Returns the original metrics plus a per_department breakdown (precision,
    recall, f1, support, predicted), useful for diagnosing General & Branch.
    """
    preds_csv, gold_parquet = Path(preds_csv), Path(gold_parquet)
    for source in (preds_csv, gold_parquet):
        if not source.is_file():
            raise FileNotFoundError(f"File not found: {source}")
    if dataset is not None and dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'; allowed values: {sorted(DATASETS)}")

    predictions = pd.read_csv(preds_csv, dtype={"utt_id": str})
    gold = pd.read_parquet(gold_parquet)
    predictions = _standardise_prediction_columns(predictions)
    _require_columns(predictions, ["utt_id", "pred_dept"], "Prediction")
    _require_columns(gold, ["utt_id", "department"], "Gold")

    dataset = dataset or _dataset_from_filename(preds_csv)
    if "split" in gold.columns:
        if dataset is not None:
            gold = gold.loc[
                gold["split"].astype(str).str.strip() == _SPLIT_FOR_DATASET[dataset]
            ]
        elif gold["split"].dropna().astype(str).nunique() > 1:
            raise ValueError(
                "Cannot determine which gold split to evaluate from the CSV filename. "
                "Use dataset='b77_test', 'hvb_test', 'hvb_val', or 'minds_en'."
            )
    if gold.empty:
        raise ValueError(f"No gold rows left for dataset '{dataset}' in {gold_parquet.name}")
    if predictions.empty:
        raise ValueError("No predictions found")

    predictions = _clean_ids(predictions, "predictions")
    gold = _clean_ids(gold, "gold")
    _verify_decoding(predictions, asr_csv, required_decoding)

    pred_cols = ["utt_id", "pred_dept"] + (
        ["pred_intent"] if "pred_intent" in predictions.columns else []
    )
    gold_cols = ["utt_id", "department"] + (
        ["intent"] if "intent" in gold.columns else []
    )
    merged = predictions[pred_cols].merge(
        gold[gold_cols], on="utt_id", how="left", validate="one_to_one", indicator=True
    )
    missing_gold = merged.loc[merged["_merge"] != "both", "utt_id"]
    if not missing_gold.empty:
        raise ValueError(
            f"{len(missing_gold)} predictions have no matching gold utt_id "
            f"(e.g. {missing_gold.head(3).tolist()}). Wrong gold file or split?"
        )
    if merged[["department", "pred_dept"]].isna().any().any():
        raise ValueError("Missing department labels in predictions or gold")

    y_true = merged["department"].astype(str).str.strip().to_numpy()
    y_pred = merged["pred_dept"].astype(str).str.strip().to_numpy()
    unknown = (set(y_true) | set(y_pred)) - set(DEPARTMENTS)
    if unknown:
        raise ValueError(f"Unknown department names: {sorted(unknown)}")

    n, n_gold = len(merged), len(gold)
    coverage = n / n_gold
    if coverage < 1:
        logger.warning(
            "%s covers %d of %d gold rows (%.1f%%). Scores are on covered rows only.",
            preds_csv.name, n, n_gold, 100 * coverage
        )

    # Exclude entirely absent categories from the macro-F1, preserving the
    # project's Banking77 convention where General & Branch is not represented.
    present_labels = [d for d in DEPARTMENTS if d in set(y_true) | set(y_pred)]
    low, high = _bootstrap_accuracy_ci(y_true, y_pred, n_resamples=n_resamples)

    png_path = None
    if save_figure:
        png_path = (
            Path(output_png) if output_png is not None
            else Path(FIGS) / f"wp6_cm_{preds_csv.stem}.png"
        )
        _save_confusion_matrix(
            y_true, y_pred, png_path,
            f"Department routing confusion matrix ({preds_csv.stem}, n={n})"
        )

    precision, recall, f1, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=DEPARTMENTS, zero_division=0
    )
    counts = pd.Series(y_pred).value_counts()
    per_department = {
        dept: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(supports[i]),
            "predicted": int(counts.get(dept, 0)),
        }
        for i, dept in enumerate(DEPARTMENTS)
    }

    result = {
        "dataset": dataset,
        "n": n,
        "n_gold": n_gold,
        "coverage": float(coverage),
        "dept_accuracy": float(accuracy_score(y_true, y_pred)),
        "dept_macro_f1": float(
            f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
        ),
        "dept_ci_low": low,
        "dept_ci_high": high,
        "confusion_matrix_png": str(png_path) if png_path else None,
        "per_department": per_department,
    }

    if intent_metrics is None:
        intent_metrics = dataset in _INTENT_COMPARABLE
    if intent_metrics:
        _require_columns(merged, ["intent", "pred_intent"], "Merged gold/prediction")
        if merged[["intent", "pred_intent"]].isna().any().any():
            raise ValueError("Missing intent labels; cannot calculate intent metrics")
        true_intents = merged["intent"].astype(str).str.strip().to_numpy()
        pred_intents = merged["pred_intent"].astype(str).str.strip().to_numpy()
        result["intent_accuracy"] = float(accuracy_score(true_intents, pred_intents))
        result["intent_macro_f1"] = float(
            f1_score(true_intents, pred_intents, average="macro", zero_division=0)
        )
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate department routing predictions")
    parser.add_argument("preds_csv")
    parser.add_argument("gold_parquet")
    parser.add_argument("--output-png", default=None)
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--dataset", choices=sorted(DATASETS), default=None)
    parser.add_argument("--asr-csv", default=None)
    parser.add_argument("--required-decoding", default=None)
    args = parser.parse_args()
    result = evaluate(
        args.preds_csv, args.gold_parquet, args.output_png,
        save_figure=not args.no_figure, dataset=args.dataset,
        asr_csv=args.asr_csv, required_decoding=args.required_decoding,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _main()
