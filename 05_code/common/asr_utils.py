"""Shared speech-to-text helpers: Whisper transcription and WER.

Lives in 05_code/common/ next to paths.py. In a notebook, after the setup cell:
    from asr_utils import *

Everything that turns audio into text, or text into a WER, goes through here,
so every notebook uses the same clips, the same normalizer and the same file names.
"""
import json
import re
import time
import zipfile
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm.auto import tqdm

from paths import PROC, CONFIG, ASR_OUT, SEED, asr_file, unzip_clips

# Column names we expect, with fallbacks in case a file uses a different name
ID_COLS = ["utt_id"]
TEXT_COLS = ["text_gold", "human_transcript", "transcription", "text"]
AUDIO_COLS = ["audio_path", "clip", "file", "path"]

# ------------------------------------------------------------------ decoding settings
# v1 = plain greedy decoding. v2 = loop protection (temperature fallback).
# Every transcript file records the version it was made with; transcribe() redoes older files automatically.
DECODING = "v2"
GEN_KWARGS = dict(
    temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),   # greedy first; re-decode a clip with more randomness only if it fails a check
    compression_ratio_threshold=1.35,             # output repeats itself too much  -> re-decode
    logprob_threshold=-1.0,                       # model is very unsure            -> re-decode
    max_new_tokens=128,                           # hard cap: no clip can run away past 128 tokens
)

_LOOP_WORD = re.compile(r"(\b\S+?\b)(?:[\s,.\-]+\1){5,}")
_LOOP_DOTS = re.compile(r"(?:\. ){10,}")


def is_loop(text):
    """True if a transcript is stuck repeating itself ("852-852-852-...", ". . . . .")."""
    text = "" if not isinstance(text, str) else text
    return bool(_LOOP_WORD.search(text) or _LOOP_DOTS.search(text))


# ------------------------------------------------------------------ text + WER
NORM_MODEL = "openai/whisper-small.en"   # its tokenizer carries Whisper's spelling map
_NORM = None


_DIGIT_GAP = re.compile(r"(?<=\d) (?=\d)")
_RAW_DIGIT_GAP = re.compile(r"(?<=\d)[ \-](?=\d)")


def normalize(text):
    """Whisper's English normalizer (lowercase, no punctuation, "it's" -> "it is", US spelling, number words -> digits),
    then digit groups are joined: "7 7 4 8" -> "7748", so "seven seven four eight" and "7-7-4-8" score the same."""
    global _NORM
    if _NORM is None:
        from transformers import WhisperTokenizer
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        tok = WhisperTokenizer.from_pretrained(NORM_MODEL)
        _NORM = EnglishTextNormalizer(getattr(tok, "english_spelling_normalizer", None) or {})
    raw = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
    raw = _RAW_DIGIT_GAP.sub("", raw)          # "1 2 3" / "7-7-4-8" -> "123" / "7748" before the normalizer sees them
    return _DIGIT_GAP.sub("", _NORM(raw))


def utt_wer(ref, hyp):
    r, h = normalize(ref), normalize(hyp)
    if not r.strip():
        return np.nan
    return jiwer.wer(r, h)


def corpus_wer(refs, hyps):
    pairs = [(normalize(r), normalize(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    if not pairs:
        return np.nan
    return jiwer.wer([r for r, _ in pairs], [h for _, h in pairs])


# ------------------------------------------------------------------ data tables
def pick(df, options, what):
    for c in options:
        if c in df.columns:
            return c
    raise KeyError(f"No {what} column. Looked for {options}; file has {list(df.columns)}")


def wav_name(row, audio_col, id_col):
    """File name of a clip inside its zip. Accepts "x.wav", "folder/x.wav" and "03_processed/clips_hvb.zip::x.wav"."""
    v = row[audio_col] if audio_col else None
    if isinstance(v, str) and v.strip():
        return Path(v.split("::")[-1].strip()).name
    return f"{row[id_col]}.wav"


HVB_SPLITS = {"hvb_train": "train", "hvb_val": "val", "hvb_test": "test"}


def load_table(dataset):
    """Rows for a dataset as utt_id, text_gold, wav_name (+ accent for MInDS), and the clip zip name.

    dataset: minds_en | hvb_train | hvb_val | hvb_test
    """
    if dataset == "minds_en":
        df, zip_name = pd.read_parquet(PROC / "minds_en.parquet"), "minds"
    elif dataset in HVB_SPLITS:
        df, zip_name = pd.read_parquet(PROC / "hvb_segments.parquet"), "hvb"
        if "split" not in df.columns:   # fall back to the split file
            sp = json.loads((CONFIG / "hvb_split.json").read_text())
            spk2split = {str(s): k for k, ids in sp.items() for s in ids}
            df["split"] = df["speaker_id"].astype(str).map(spk2split)
        df = df[df["split"] == HVB_SPLITS[dataset]]
        for role_col in ("speaker_role", "role"):
            if role_col in df.columns:
                df = df[df[role_col] == "caller"]
    else:
        raise ValueError(f"unknown dataset '{dataset}' (use minds_en, hvb_train, hvb_val or hvb_test)")
    if len(df) == 0:
        raise ValueError(f"{dataset}: no rows. Check the 'split' column of hvb_segments.parquet")
    id_col, text_col = pick(df, ID_COLS, "utt_id"), pick(df, TEXT_COLS, "gold text")
    audio_col = next((c for c in AUDIO_COLS if c in df.columns), None)
    out = pd.DataFrame({
        "utt_id": df[id_col].astype(str).values,
        "text_gold": df[text_col].fillna("").astype(str).values,
        "wav_name": df.apply(lambda r: wav_name(r, audio_col, id_col), axis=1).values,
    })
    if "accent" in df.columns:
        out["accent"] = df["accent"].values
    return out.reset_index(drop=True), zip_name


def read_asr(asr, dataset):
    """An existing 07_outputs/asr file, with utt_id kept as text and its decoding version ("v1" if not recorded)."""
    d = pd.read_csv(asr_file(asr, dataset), dtype={"utt_id": str})
    d["hyp_text"] = d["hyp_text"].fillna("").astype(str)
    if "decoding" not in d.columns:
        d["decoding"] = "v1"
    return d


def asr_version(asr, dataset):
    """Decoding version of a saved transcript file, or None if it doesn't exist."""
    f = asr_file(asr, dataset)
    if not f.exists():
        return None
    cols = pd.read_csv(f, nrows=1).columns
    return pd.read_csv(f, usecols=["decoding"])["decoding"].iloc[0] if "decoding" in cols else "v1"


def saved_asr_files():
    """(asr, dataset) for every file in 07_outputs/asr/ named {asr}__{dataset}.csv."""
    found = []
    for f in sorted(Path(ASR_OUT).glob("*__*.csv")):
        asr, dataset = f.stem.split("__", 1)
        found.append((asr, dataset))
    return found


# ------------------------------------------------------------------ audio
_CLIPS = {}


def clip_paths(zip_name):
    """Unzip once per session to the Colab disk; return {wav file name: local path}."""
    if zip_name not in _CLIPS:
        folder = unzip_clips(zip_name)
        _CLIPS[zip_name] = {p.name: p for p in Path(folder).rglob("*.wav")}
    return _CLIPS[zip_name]


def read_16k(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    return audio


# ------------------------------------------------------------------ Whisper
_PIPE = {}


def get_pipe(model_ref):
    """Load one Whisper model (Hugging Face id or a folder in 06_models) and keep it."""
    import torch
    from transformers import pipeline
    model_ref = str(model_ref)
    if model_ref not in _PIPE:
        _PIPE.clear()                       # free the previous model first
        gpu = torch.cuda.is_available()
        if gpu:
            torch.cuda.empty_cache()
        _PIPE[model_ref] = pipeline("automatic-speech-recognition", model=model_ref,
                                    device=0 if gpu else -1)
    return _PIPE[model_ref]


def transcribe(asr, dataset, model_ref, limit=None, batch_size=16, overwrite=False, prompt=None):
    """Run Whisper on every clip of a dataset and save 07_outputs/asr/{asr}__{dataset}.csv.

    asr:       the name in the file, e.g. whisper_small_en_zs (checked by paths.py)
    model_ref: Hugging Face id ("openai/whisper-small.en") or a model folder
    limit:     run on that many random clips and do NOT save (for testing)
    prompt:    text given to Whisper as context (prompt biasing)
    """
    out_path = asr_file(asr, dataset)          # also checks the names are allowed
    if limit is None and out_path.exists() and not overwrite:
        version = asr_version(asr, dataset)
        if version == DECODING:
            print(f"skip: {out_path.name} already exists ({DECODING}; overwrite=True to redo)")
            return read_asr(asr, dataset)
        print(f"redo: {out_path.name} was made with decoding {version}, current is {DECODING}")
    table, zip_name = load_table(dataset)
    if limit:
        table = table.sample(min(limit, len(table)), random_state=SEED).reset_index(drop=True)
    paths = clip_paths(zip_name)
    missing = ~table["wav_name"].isin(paths.keys())
    if missing.any():
        raise FileNotFoundError(f"{missing.sum()} clips missing from clips_{zip_name}.zip, "
                                f"e.g. {table.loc[missing, 'wav_name'].iloc[0]}")

    import torch
    torch.manual_seed(SEED)                    # re-decoding uses sampling: fixed seed keeps runs repeatable
    pipe = get_pipe(model_ref)
    gen = dict(GEN_KWARGS)
    if prompt:
        gen["prompt_ids"] = pipe.tokenizer.get_prompt_ids(prompt, return_tensors="pt").to(pipe.device)
    hyps, t0, step = [], time.time(), 128
    for i in tqdm(range(0, len(table), step), desc=f"{asr} | {dataset}"):
        chunk = table.iloc[i:i + step]
        # the pipeline consumes these dicts, so they are rebuilt for every call
        audio = [{"raw": read_16k(paths[n]), "sampling_rate": 16000} for n in chunk["wav_name"]]
        # chunk_length_s=30: clips longer than Whisper's 30 s window are cut into pieces and joined
        outs = pipe(audio, batch_size=batch_size, chunk_length_s=30, generate_kwargs=gen)
        texts = [o["text"].strip() for o in outs]
        if prompt:   # safety: never let the prompt itself count as transcript
            texts = [t[len(prompt):].strip() if t.startswith(prompt) else t for t in texts]
        hyps += texts
    table["hyp_text"] = hyps
    table["wer"] = [utt_wer(r, h) for r, h in zip(table["text_gold"], table["hyp_text"])]
    table["decoding"] = DECODING
    cw = corpus_wer(table["text_gold"], table["hyp_text"])
    loops = sum(is_loop(h) for h in table["hyp_text"])
    print(f"{asr} on {dataset}: {len(table):,} clips in {time.time() - t0:.0f}s | corpus WER {cw:.3f} | loops {loops}")

    if limit:
        print("(test run: not saved)")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table[["utt_id", "hyp_text", "wer", "decoding"]].to_csv(out_path, index=False)
        print(f"saved -> 07_outputs/asr/{out_path.name}")
    return table
