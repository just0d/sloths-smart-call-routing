"""
Smart Call Routing: one entry point from audio to routing decision.

Lives in 05_code/common/ next to paths.py, asr_utils.py and classifier.py.

    Command line:   python route.py call.wav
    In a notebook:  from route import route
                    route("call.wav")
                    # {'transcript': ..., 'intent': ..., 'department': ...,
                    #  'confidence': ..., 'routed_to': ...}

Pipeline: audio -> Whisper -> transcript -> classifier.predict -> department
          -> confidence >= tau ? department queue : Human agent

Models are loaded once per session and kept, so the Gradio demo only pays the
load time on the first call. The final models and tau are read from the frozen folders:
    06_models/whisper_small_en_ft/   fine-tuned Whisper (needs processor files; otherwise zero-shot)
    06_models/distilbert_aug/        best classifier   (falls back to distilbert_b77, then tfidf_b77)
    04_config/threshold.json         confidence threshold tau (falls back to 0.5)
Pin a choice with the constants below or with route(..., asr=..., clf=..., tau=...).
Optional text cleaning: route(..., clean=True) for experiments/demo; default False retains old behavior.
"""
import argparse
import json
import sys
from pathlib import Path

from paths import MODELS, CONFIG

# ------------------------------------------------------------------ settings
HUMAN_AGENT = "Human agent"

ASR_ZERO_SHOT = "openai/whisper-small.en"          # zero-shot model, decoded with the v2 settings in asr_utils
ASR_FINE_TUNED = MODELS / "whisper_small_en_ft"    # E4 model (frozen Nov 19)
ASR_CHOICE = "auto"                                # "auto" | "zs" | "ft"

CLF_ORDER = ["distilbert_aug", "distilbert_b77", "tfidf_b77"]   # "auto" takes the first that exists
CLF_CHOICE = "auto"                                # "auto" | one of CLF_ORDER

TAU_FALLBACK = 0.5                                 # used only if threshold.json is missing

_ASR_REF = {}      # cache: resolved Whisper reference
_CLF = {}          # cache: {name: loaded classifier}


def _warn(msg):
    print(f"[route] {msg}", file=sys.stderr)


# ------------------------------------------------------------------ threshold
def _as_number(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def load_tau(clf_name=None):
    """Confidence threshold from 04_config/threshold.json.

    Accepts a bare number (0.62), {"tau": 0.62}, {"threshold": 0.62},
    or per classifier {"distilbert_aug": 0.62, ...} / {"distilbert_aug": {"tau": 0.62}}.
    """
    f = CONFIG / "threshold.json"
    if not f.exists():
        _warn(f"{f.name} not found, using tau={TAU_FALLBACK}")
        return TAU_FALLBACK
    data = json.loads(f.read_text(encoding="utf-8"))
    if clf_name and isinstance(data, dict) and clf_name in data:
        data = data[clf_name]
    if _as_number(data) is not None:
        return float(data)
    if isinstance(data, dict):
        for key in ("tau", "threshold", "τ", "value"):
            if _as_number(data.get(key)) is not None:
                return float(data[key])
    raise ValueError(f"Cannot read a threshold from {f.name}: {data!r}")


# ------------------------------------------------------------------ model loading
def _has_model_folder(path):
    return Path(path, "config.json").exists()


def missing_whisper_files(path):
    """Files a saved Whisper folder needs before it can load its processor."""
    required = ("config.json", "preprocessor_config.json", "tokenizer_config.json")
    return [name for name in required if not (Path(path) / name).is_file()]


def resolve_asr(choice=None):
    """Hugging Face id or folder of the Whisper model to use."""
    choice = choice or ASR_CHOICE
    if choice == "zs":
        return ASR_ZERO_SHOT
    if choice == "ft":
        missing = missing_whisper_files(ASR_FINE_TUNED)
        if missing:
            raise FileNotFoundError(
                f"Fine-tuned Whisper is incomplete at {ASR_FINE_TUNED}: "
                f"missing {', '.join(missing)}"
            )
        return str(ASR_FINE_TUNED)
    if choice == "auto":
        missing = missing_whisper_files(ASR_FINE_TUNED)
        if not missing:
            return str(ASR_FINE_TUNED)
        if ASR_FINE_TUNED.is_dir():
            _warn(f"whisper_small_en_ft is incomplete (missing {', '.join(missing)}); "
                  "using zero-shot whisper-small.en")
        else:
            _warn("whisper_small_en_ft not found, using zero-shot whisper-small.en")
        return ASR_ZERO_SHOT
    raise ValueError(f"asr must be 'auto', 'zs' or 'ft', got {choice!r}")


def _clf_available(name):
    if name == "tfidf_b77":
        return (MODELS / "tfidf_b77.joblib").exists()
    return _has_model_folder(MODELS / name)


class _AliasedClassifier:
    """Gives a model's class names the spelling used in intent2dept.csv.

    The augmented model's HVB labels may be "hvb_replace_card" while the mapping file says
    "replace card". The model is untouched; only classes_ is renamed for predict().
    """

    def __init__(self, base, alias):
        self.base = base
        self.alias = alias
        self.classes_ = [alias.get(c, c) for c in base.classes_]

    def predict_proba(self, texts):
        return self.base.predict_proba(texts)


def _alias_for_mapping(model):
    """{model label: mapping label} for labels missing from intent2dept.csv, or {} if none."""
    from classifier import load_intent_mapping
    known = set(load_intent_mapping())
    alias = {}
    for label in model.classes_:
        label = str(label)
        if label in known:
            continue
        guess = label[4:] if label.startswith("hvb_") else label
        guess = guess.replace("_", " ")
        if guess in known:
            alias[label] = guess
    return alias


def load_classifier(choice=None):
    """Return (name, classifier object that works with classifier.predict)."""
    choice = choice or CLF_CHOICE
    if choice == "auto":
        name = next((n for n in CLF_ORDER if _clf_available(n)), None)
        if name is None:
            raise FileNotFoundError(f"No classifier found in {MODELS} (looked for {CLF_ORDER})")
    elif choice in CLF_ORDER:
        name = choice
        if not _clf_available(name):
            raise FileNotFoundError(f"Classifier '{name}' not found in {MODELS}")
    else:
        raise ValueError(f"clf must be 'auto' or one of {CLF_ORDER}, got {choice!r}")

    if name not in _CLF:
        if name == "tfidf_b77":
            import joblib
            _CLF[name] = joblib.load(MODELS / "tfidf_b77.joblib")
        else:
            from classifier import DistilBERTAdapter
            _CLF[name] = DistilBERTAdapter(MODELS / name)
    return name, _CLF[name]


def _wrap_if_needed(model):
    alias = _alias_for_mapping(model)
    return (_AliasedClassifier(model, alias), {v: k for k, v in alias.items()}) if alias else (model, {})


# ------------------------------------------------------------------ speech to text
def transcribe_file(wav_path, asr=None, prompt=None):
    """Transcript of one audio file (resampled to 16 kHz, same decoding settings as asr_utils)."""
    from asr_utils import read_16k, get_pipe, GEN_KWARGS

    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    pipe = get_pipe(resolve_asr(asr))          # keeps the model between calls
    gen = dict(GEN_KWARGS)
    if prompt:
        gen["prompt_ids"] = pipe.tokenizer.get_prompt_ids(prompt, return_tensors="pt").to(pipe.device)

    out = pipe({"raw": read_16k(str(wav_path)), "sampling_rate": 16000},
               chunk_length_s=30, generate_kwargs=gen)
    text = out["text"].strip()
    if prompt and text.startswith(prompt):     # never let the prompt count as transcript
        text = text[len(prompt):].strip()
    return text


# ------------------------------------------------------------------ routing
def route(wav_path, asr=None, clf=None, tau=None, prompt=None, clean=False):
    """Route one call.

    Args:
        wav_path: audio file (any rate; resampled to 16 kHz).
        asr:      "auto" (default) | "zs" | "ft".
        clf:      "auto" (default) | "tfidf_b77" | "distilbert_b77" | "distilbert_aug".
        tau:      override the threshold from 04_config/threshold.json.
        prompt:   optional Whisper prompt text (prompt biasing).
        clean:    normalize text before intent classification (default False).

    Returns:
        dict with transcript, intent, department, confidence, routed_to.
        routed_to is the department if confidence >= tau, otherwise "Human agent".
        If the transcript is empty or Whisper looped, intent and department are None,
        confidence is 0.0 and the call goes to a human agent.
    """
    from asr_utils import is_loop
    from classifier import predict, clean_text

    transcript = transcribe_file(wav_path, asr=asr, prompt=prompt)
    clf_name, model = load_classifier(clf)
    tau = float(tau) if tau is not None else load_tau(clf_name)

    if not transcript.strip() or (clean and not clean_text(transcript)) or is_loop(transcript):
        return {"transcript": transcript, "intent": None, "department": None,
                "confidence": 0.0, "routed_to": HUMAN_AGENT}

    model, original = _wrap_if_needed(model)
    pred = predict(model, [transcript], clean=clean)[0]
    confidence = float(pred["confidence"])
    return {
        "transcript": transcript,
        "intent": original.get(pred["pred_intent"], pred["pred_intent"]),
        "department": pred["pred_dept"],
        "confidence": confidence,
        "routed_to": pred["pred_dept"] if confidence >= tau else HUMAN_AGENT,
    }


# ------------------------------------------------------------------ command line
def main(argv=None):
    ap = argparse.ArgumentParser(description="Route a call recording to a department.")
    ap.add_argument("wav", help="path to the audio file, e.g. call.wav")
    ap.add_argument("--asr", default=None, choices=["auto", "zs", "ft"], help="Whisper model (default: auto)")
    ap.add_argument("--clf", default=None, choices=["auto"] + CLF_ORDER, help="classifier (default: auto)")
    ap.add_argument("--tau", type=float, default=None, help="confidence threshold (default: threshold.json)")
    ap.add_argument("--prompt", default=None, help="Whisper prompt text")
    ap.add_argument("--clean", action="store_true", help="normalize text before classification (default: off)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)

    r = route(args.wav, asr=args.asr, clf=args.clf, tau=args.tau, prompt=args.prompt, clean=args.clean)
    if args.json:
        print(json.dumps(r, indent=2))
    else:
        conf = f"{r['confidence']:.3f}"
        print(f"Transcript : {r['transcript']}")
        print(f"Intent     : {r['intent']}")
        print(f"Department : {r['department']}")
        print(f"Confidence : {conf}")
        print(f"Routed to  : {r['routed_to']}")
    return r


if __name__ == "__main__":
    main()
