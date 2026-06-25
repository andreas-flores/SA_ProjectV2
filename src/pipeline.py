from typing import List, Dict
from .fetch_posts import fetch_discussion_posts
from .hf_local import predict_batch
from .utils import write_raw_csv, write_final_csv


def run_pipeline(subreddit: str = "wallstreetbets", flair: str = "Discussion", target: int = 25, out_raw: str = "raw.csv", out_final: str = "final.csv", device: str = "cpu", batch_size: int = 8):
    posts = fetch_discussion_posts(subreddit_name=subreddit, flair=flair, target=target)
    write_raw_csv(posts, out_raw)
    texts = [(p.get("text") or p.get("title") or "") for p in posts]
    probs, labels = predict_batch(texts, device=device, batch_size=batch_size)
    # normalize label names to negative/neutral/positive if possible
    label_map = {i: labels[i] for i in range(len(labels))}
    rows: List[Dict] = []
    for p, prob in zip(posts, probs):
        named = {label_map[i]: float(prob[i]) for i in range(len(prob))}
        # Ensure we have negative/neutral/positive keys
        neg = named.get("negative") or named.get("neg") or named.get("label_0") or 0.0
        neu = named.get("neutral") or named.get("neu") or named.get("label_1") or 0.0
        pos = named.get("positive") or named.get("pos") or named.get("label_2") or 0.0
        pred = "negative"
        if pos >= neg and pos >= neu:
            pred = "positive"
        elif neu >= neg and neu >= pos:
            pred = "neutral"
        rows.append({"title": p.get("title", ""), "text": p.get("text", ""), "neg": neg, "neu": neu, "pos": pos, "predicted": pred})
    write_final_csv(rows, out_final)
    return out_raw, out_final
