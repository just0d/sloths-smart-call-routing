# E7 — Confidence-based routing (HVB test)

Threshold τ = **0.80**, selected on **HVB validation**, not by this test.

Primary pipeline: augmented DistilBERT + Whisper Small **fine-tuned**, HVB **single-request test**, n=202.

- Auto-routing coverage: **63.86%** (129/202 calls).
- Accuracy among auto-routed: **100.00%** (129/129 auto-routed calls).
- Human-agent fallback: **73** calls.
- Wrong automatic department decisions: **0**.
- 95% Wilson CI for auto-routed accuracy : **97.11%–100.00%** (1,000 resamples).

Matched zero-shot comparison at same τ: coverage **27.72%**, auto-routed accuracy **100.00%**.

**Interpretation:** This experiment measures selective routing, not overall correctness including human agents. Higher τ trades coverage for selectivity. Confidence is the classifier's **summed department probability**, not a guarantee that any particular prediction is correct.

Files: `e7_summary.csv`, `e7_threshold_curve.csv`, `wp6_e7_threshold_curve.png`.
