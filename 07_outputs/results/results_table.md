# Sloths Project — E1–E7 Evaluation Results

## E1–E6: Department Classification

| Experiment | Dataset | Input | Classifier | N | Dept Accuracy | Dept Macro-F1 | 95% Accuracy CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | BANKING77 | Gold | distilbert_b77 | 3080 | 97.24% | 97.36% | 96.66%–97.82% |
| E2 | HVB | Gold | distilbert_b77 | 202 | 42.57% | 31.56% | 35.64%–49.01% |
| E3 | HVB | Whisper Small Zero-shot | distilbert_b77 | 202 | 44.55% | 32.81% | 37.13%–51.49% |
| E4 | HVB | Whisper Small Fine-tuned | distilbert_b77 | 202 | 40.59% | 30.77% | 33.17%–47.03% |
| E5 | MInDS English | Gold | distilbert_b77 | 1809 | 47.71% | 41.84% | 45.05%–49.92% |
| E5 | MInDS English | Whisper Small Zero-shot | distilbert_b77 | 1809 | 48.20% | 42.67% | 45.66%–50.41% |
| E5 | MInDS English | Whisper Base Zero-shot | distilbert_b77 | 1809 | 47.87% | 42.47% | 45.44%–50.14% |
| E5 | MInDS English | Whisper Small Fine-tuned | distilbert_b77 | 1809 | 48.48% | 42.97% | 45.99%–50.64% |
| E6 | HVB | Gold | distilbert_aug | 202 | 83.17% | 84.07% | 77.72%–88.12% |
| E6 | HVB | Whisper Small Zero-shot | distilbert_aug | 202 | 74.26% | 60.80% | 68.32%–80.20% |
| E6 | HVB | Whisper Small Fine-tuned | distilbert_aug | 202 | 81.19% | 82.62% | 75.74%–86.63% |
| E6 | MInDS English | Gold | distilbert_aug | 1809 | 48.42% | 43.11% | 46.10%–50.75% |
| E6 | MInDS English | Whisper Small Zero-shot | distilbert_aug | 1809 | 48.42% | 43.52% | 46.10%–50.64% |
| E6 | MInDS English | Whisper Base Zero-shot | distilbert_aug | 1809 | 47.37% | 42.54% | 45.00%–49.64% |
| E6 | MInDS English | Whisper Small Fine-tuned | distilbert_aug | 1809 | 49.75% | 44.44% | 47.48%–52.08% |

## E7: Confidence-Based Routing

| Condition | Threshold | Auto-routed | Human fallback | Coverage | Auto Accuracy | 95% Auto Accuracy CI |
| --- | --- | --- | --- | --- | --- | --- |
| Whisper Small Fine-tuned | 0.80 | 129 | 73 | 63.86% | 100.00% | 97.11%–100.00% |
| Whisper Small Zero-shot | 0.80 | 56 | 146 | 27.72% | 100.00% | 93.58%–100.00% |

## Notes

- E1–E6 confidence intervals use bootstrap estimation.
- E7 auto-routing accuracy is measured only on automatically routed calls.
- E7 department accuracy in results.csv is measured before fallback.
- Accent breakdown: `accent_comparison.csv`.
- Threshold sweep: `e7_threshold_curve.csv`.
- WER analysis: `wer_bins_asr.csv`.

## E5–E6: Accent Breakdown

These rows break down MInDS English results by accent.
They are subsets of E5 and E6, not additional experiments.

| Experiment | Classifier | Input | Accent | N | Dept Accuracy | Dept Macro-F1 |
|---|---|---|---|---:|---:|---:|
| E5 | distilbert_b77 | Gold | en-AU | 654 | 48.01% | 42.05% |
| E5 | distilbert_b77 | Gold | en-GB | 592 | 47.80% | 41.92% |
| E5 | distilbert_b77 | Gold | en-US | 563 | 47.25% | 41.51% |
| E5 | distilbert_b77 | Whisper Base Zero-shot | en-AU | 654 | 47.86% | 42.16% |
| E5 | distilbert_b77 | Whisper Base Zero-shot | en-GB | 592 | 48.31% | 43.46% |
| E5 | distilbert_b77 | Whisper Base Zero-shot | en-US | 563 | 47.42% | 41.72% |
| E5 | distilbert_b77 | Whisper Small Zero-shot | en-AU | 654 | 47.86% | 42.25% |
| E5 | distilbert_b77 | Whisper Small Zero-shot | en-GB | 592 | 48.99% | 43.67% |
| E5 | distilbert_b77 | Whisper Small Zero-shot | en-US | 563 | 47.78% | 42.12% |
| E5 | distilbert_b77 | Whisper Small Fine-tuned | en-AU | 654 | 48.17% | 42.64% |
| E5 | distilbert_b77 | Whisper Small Fine-tuned | en-GB | 592 | 50.00% | 44.87% |
| E5 | distilbert_b77 | Whisper Small Fine-tuned | en-US | 563 | 47.25% | 41.40% |
| E6 | distilbert_aug | Gold | en-AU | 654 | 49.69% | 43.82% |
| E6 | distilbert_aug | Gold | en-GB | 592 | 48.48% | 43.34% |
| E6 | distilbert_aug | Gold | en-US | 563 | 46.89% | 41.82% |
| E6 | distilbert_aug | Whisper Base Zero-shot | en-AU | 654 | 47.09% | 42.12% |
| E6 | distilbert_aug | Whisper Base Zero-shot | en-GB | 592 | 48.48% | 44.04% |
| E6 | distilbert_aug | Whisper Base Zero-shot | en-US | 563 | 46.54% | 41.32% |
| E6 | distilbert_aug | Whisper Small Zero-shot | en-AU | 654 | 48.78% | 43.67% |
| E6 | distilbert_aug | Whisper Small Zero-shot | en-GB | 592 | 49.16% | 44.43% |
| E6 | distilbert_aug | Whisper Small Zero-shot | en-US | 563 | 47.25% | 42.25% |
| E6 | distilbert_aug | Whisper Small Fine-tuned | en-AU | 654 | 50.46% | 44.86% |
| E6 | distilbert_aug | Whisper Small Fine-tuned | en-GB | 592 | 50.51% | 45.71% |
| E6 | distilbert_aug | Whisper Small Fine-tuned | en-US | 563 | 48.13% | 42.45% |

### E1 Intent-Level Evaluation

E1 was additionally evaluated at the 77-intent level
using 3,080 BANKING77 test samples.

| Metric | Value |
|---|---:|
| Intent accuracy | 87.82% |
| Intent macro-F1 | 87.23% |

These intent-level metrics are reported for E1 because
the other datasets use different intent taxonomies.
