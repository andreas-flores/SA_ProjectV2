import csv
from typing import List, Dict


def write_raw_csv(posts: List[Dict], out_path: str):
    fields = ["id", "title", "text"]
    with open(out_path, "w", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in posts:
            writer.writerow({k: p.get(k, "") for k in fields})


def write_final_csv(rows: List[Dict], out_path: str):
    # expected keys in rows: title, text, neg, neu, pos, predicted
    fields = list(rows[0].keys()) if rows else ["title", "text", "neg", "neu", "pos", "predicted"]
    with open(out_path, "w", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
