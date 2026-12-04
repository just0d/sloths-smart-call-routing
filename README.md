# Smart Call Routing

**Speech-to-Text and Intent Classification for Banking Customer Calls**

Term project for **SOI4012 Unstructured Data Analysis** (Fall 2026), Department of Data Science, Hanyang University.
Team **Sloths (Team 1)**: Irdina Danisha, Nurnisa Humaira, Od Sukh-Ochir, Shannon Nathania.

[Report (PDF)](docs/Report_Team01_Sloths.pdf) · [Slides (PDF)](docs/Presentation_Team01_Sloths.pdf)

---

## What it does

A customer's call is transcribed, the banking intent is predicted, and the call is sent to one of five departments. When the model is unsure, the call goes to a human agent instead.

```
call audio ──► Whisper small.en (fine-tuned) ──► transcript
           ──► augmented DistilBERT ──► 85 intent probabilities
           ──► sum per department ──► department + confidence
           ──► confidence ≥ 0.80 ? route automatically : human agent
```

**Departments:** Card Services · Transfers & Payments · Cash, Top-ups & FX · Account & Security · General & Branch

## Datasets

| Dataset | Content | Used for |
|---|---|---|
| [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) | 13,083 typed banking queries, 77 intents | classifier training and evaluation |
| [HarperValleyBank (HVB)](https://arxiv.org/abs/2010.13929) | simulated bank call-centre calls with audio and transcripts | Whisper fine-tuning, classifier training and evaluation |
| [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14) (en-US, en-GB, en-AU) | 1,809 spoken banking queries, 14 intents | independent test set only |

The datasets are **not** included in this repository. Download them from the links above (check each dataset's license).

All 99 dataset intents are mapped to the five departments in `04_config/intent2dept.csv`.
HVB keeps caller speech only (6,476 segments, about 4.3 hours) with a speaker-independent 70/15/15 split. Two ways of choosing the routing input were compared:

- **Single segment:** the first problem-description utterance (fallback: the earliest utterance with at least 5 words)
- **First 30 seconds:** all complete caller utterances within the first 30 seconds of the call

## Key results

### Speech-to-text (Whisper)

| Model | HVB test WER | MInDS-14 WER | Banking keyword recall (HVB) |
|---|---|---|---|
| base.en, zero-shot | 0.136 | 0.243 | 90.5% |
| small.en, zero-shot | 0.107 | 0.235 | 93.2% |
| small.en + banking prompt | 0.110 | – | 96.9% |
| **small.en, fine-tuned on HVB** | **0.073** | 0.252 | **97.2%** |

Fine-tuning cut HVB transcription errors by about a third. MInDS-14 reference text comes from Google ASR, so WER there measures disagreement with another system.

### Department routing (HVB test, 202 calls)

| Experiment | Classifier | Input text | Accuracy |
|---|---|---|---|
| E1 | DistilBERT (BANKING77 only) | BANKING77 test set | 97.24% |
| E2 | DistilBERT (BANKING77 only) | HVB human transcript | 42.57% |
| E3 | DistilBERT (BANKING77 only) | HVB zero-shot Whisper | 44.55% |
| E4 | DistilBERT (BANKING77 only) | HVB fine-tuned Whisper | 40.59% |
| E6 | **Augmented DistilBERT** (BANKING77 + HVB) | HVB human transcript | **83.17%** |
| E6 | **Augmented DistilBERT** | HVB fine-tuned Whisper | **81.19%** |
| E6 | Augmented DistilBERT | MInDS-14, fine-tuned Whisper | 49.75% |

- **Domain shift:** a classifier trained on typed queries collapses on spoken calls; adding HVB training data fixes most of it.
- **More context helps:** using the first 30 seconds of a call raises accuracy to 99.5% with human transcripts and 98.0% with fine-tuned Whisper.
- **Confidence threshold (E7):** at τ = 0.80 with fine-tuned Whisper, 129 of 202 calls (63.9%) were routed automatically, all correctly; the rest went to a human agent.

## Repository structure

```
├── docs/                    report and slides (PDF)
├── 04_config/               intent2dept.csv, hvb_split.json, banking_keywords.txt, threshold.json
├── 05_code/                 notebooks (see below)
│   └── common/              shared modules: paths, asr_utils, classifier, evaluate, route
├── 07_outputs/results/      final result tables (CSV / Markdown)
└── 08_figures/              charts used in the report and slides
```

The folder numbers match the project layout in `05_code/common/paths.py`. Folders that held data, models and per-call outputs (`02_raw_data`, `03_processed`, `06_models`, `07_outputs/asr`, `07_outputs/preds`) are not included.

### Notebooks

| Notebook | Content |
|---|---|
| `wp1_hvb_processing` | HVB parsing, caller clips, quality filtering, speaker split, routing inputs |
| `wp2_text_sets` | BANKING77 and MInDS-14 preparation, intent-to-department mapping, EDA |
| `wp3_whisper_zeroshot` | Whisper base.en / small.en zero-shot and prompt-biased transcription |
| `wp3_wer_keywords` | WER and banking keyword recall |
| `wp4_whisper_finetune` | Fine-tuning Whisper small.en on HVB |
| `wp5_tfidf` | TF-IDF + logistic regression baseline |
| `wp5_distilbert` | DistilBERT on BANKING77, evaluated on HVB and MInDS-14 |
| `wp5_classifier_interface` | Shared `predict()` interface for all classifiers |
| `wp5_distilbert_augmented` | Augmented DistilBERT (BANKING77 + HVB) |
| `wp5_threshold` | Confidence threshold selection (τ = 0.80) |
| `wp6_evaluation` | Evaluation module: accuracy, macro-F1, bootstrap CIs, confusion matrices |
| `wp6_experiments` | Experiments E1–E5 and final result tables |
| `wp6_asr_routing` | Routing on Whisper transcripts (E6–E7), WER vs routing |
| `wp6_error_analysis` | Manual analysis of 30 misrouted calls |
| `wp6_figures` | Result figures |
| `wp6_route_test` | End-to-end tests of `route.py` and optional text cleaning |
| `wp7_demo` | Gradio demo |

## Running it

The notebooks were written for **Google Colab** (T4 GPU) with the project folder on Google Drive (`/content/drive/MyDrive/Sloths Project`). To run them elsewhere, recreate the folder layout above, add the data and models, and change `ROOT` in `05_code/common/paths.py`.

```bash
pip install -r requirements.txt
```

Routing a single recording from the command line (requires the trained models in `06_models/`):

```bash
cd 05_code/common
python route.py call.wav --asr ft --clf distilbert_aug
```

Trained models (fine-tuned Whisper small.en, augmented DistilBERT) are not stored here because of GitHub's file-size limits.

## Team

| Member | Role |
|---|---|
| Irdina Danisha | Data preprocessing, dataset preparation, intent-to-department mapping, EDA |
| Nurnisa Humaira | Classifier training, intent and department classification, threshold tuning, error analysis |
| Od Sukh-Ochir | Project coordination, Whisper ASR pipeline, fine-tuning, ASR evaluation |
| Shannon Nathania | System integration, experimental evaluation, confidence-based routing, Gradio demo |

## References

1. Casanueva et al., "Efficient Intent Detection with Dual Sentence Encoders," NLP4ConvAI 2020 (BANKING77).
2. Wu et al., "HarperValleyBank: A Domain-Specific Spoken Dialog Corpus," arXiv:2010.13929, 2020.
3. Gerz et al., "Multilingual and Cross-Lingual Intent Detection from Spoken Data," EMNLP 2021 (MInDS-14).
4. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision," ICML 2023 (Whisper).
5. Sanh et al., "DistilBERT, a distilled version of BERT," arXiv:1910.01108, 2019.
6. Abid et al., "Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild," arXiv:1906.02569, 2019.
