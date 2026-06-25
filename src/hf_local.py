from typing import List, Tuple
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

_MODEL = None
_TOKENIZER = None


def _load_model(model_name: str = "ProsusAI/finbert", device: str = "cpu"):
    global _MODEL, _TOKENIZER
    if _MODEL is None or _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        _MODEL = AutoModelForSequenceClassification.from_pretrained(model_name)
        _MODEL.to(device)
    return _MODEL, _TOKENIZER


def predict_batch(texts: List[str], model_name: str = "ProsusAI/finbert", device: str = "cpu", batch_size: int = 8) -> Tuple[np.ndarray, List[str]]:
    """Run model inference on a list of texts and return (probs, labels).

    probs: numpy array shape (N, C)
    labels: list of label names in model order (lowercased)
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = _load_model(model_name=model_name, device=device)
    all_probs = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
    if all_probs:
        all_probs = np.vstack(all_probs)
    else:
        all_probs = np.zeros((0, model.config.num_labels), dtype=float)
    # id2label may map ints to labels like 'LABEL_0' or 'negative'
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    return all_probs, labels
