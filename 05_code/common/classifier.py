"""
Shared intent classifier for the Sloths Project.
"""

import re
import pandas as pd
from paths import CONFIG


def load_intent_mapping():
    """Load intent-to-department mappings."""
    mapping_path = CONFIG / "intent2dept.csv"
    mapping_df = pd.read_csv(mapping_path)

    mapping_df["intent"] = mapping_df["intent"].str.strip()
    mapping_df["department"] = mapping_df["department"].str.strip()

    conflicts = mapping_df.groupby("intent")["department"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Conflicting department mappings found.")

    return dict(zip(mapping_df["intent"], mapping_df["department"]))


def clean_text(text):
    """Text normalization for optional cleaned-text inference.

    Preserves apostrophes; removes other punctuation and repeated whitespace.
    """
    text = "" if not isinstance(text, str) else text.lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", text)).strip()


def predict(clf, texts, clean=False):
    """
    Predict intent, department, and department confidence.

    Args:
        clf: Loaded TF-IDF sklearn Pipeline.
        texts: List of input strings.
        clean: When True, normalize text before inference. Default False
            preserves the previously evaluated classifier behavior.

    Returns:
        List of dictionaries with:
        pred_intent, pred_dept, confidence
    """
    if isinstance(texts, str):
        raise TypeError("texts must be a list of strings.")

    if not isinstance(texts, list):
        raise TypeError("texts must be a list of strings.")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("Every input must be a string.")

    if not texts:
        return []

    intent_to_dept = load_intent_mapping()

    # Cleaning is opt-in. Old notebook calls to predict(clf, texts) behave identically.
    model_texts = [clean_text(text) for text in texts] if clean else texts

    # Get probability for each intent.
    probabilities = clf.predict_proba(model_texts)
    intent_labels = clf.classes_

    # Check that all model intents have a department.
    missing = set(intent_labels) - set(intent_to_dept)

    if missing:
        raise ValueError(
            f"Missing department mappings: {sorted(missing)}"
        )

    results = []

    for row in probabilities:
        # Select the most likely intent.
        best_index = int(row.argmax())
        pred_intent = str(intent_labels[best_index])

        # Sum probabilities for every department.
        dept_probabilities = {}

        for prob, intent in zip(row, intent_labels):
            dept = intent_to_dept[intent]
            dept_probabilities[dept] = (
                dept_probabilities.get(dept, 0.0) + float(prob)
            )

        # Select the department with the highest summed probability.
        pred_dept = max(dept_probabilities, key=dept_probabilities.get)
        confidence = dept_probabilities[pred_dept]

        results.append({
            "pred_intent": pred_intent,
            "pred_dept": pred_dept,
            "confidence": float(confidence)
        })

    return results

class DistilBERTAdapter:
    """Make a saved DistilBERT model compatible with predict(clf, texts)."""

    def __init__(self, model_path):
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path)
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.model.eval()

        self.classes_ = [
            self.model.config.id2label[i]
            for i in range(self.model.config.num_labels)
        ]

    def predict_proba(self, texts):
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=64,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        with self.torch.inference_mode():
            logits = self.model(**encoded).logits
            probabilities = self.torch.softmax(logits, dim=-1)

        return probabilities.cpu().numpy()
