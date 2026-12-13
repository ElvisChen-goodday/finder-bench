"""Build the mixed, un-pre-sorted evaluation set used for the 679-question run.

Inputs (each built earlier in the pipeline, see README §5):
    test_locked.jsonl   574 narrative questions, 30 held-out companies   (build_train.py)
    test_num.jsonl      105 numeric questions, same held-out companies   (make_ragnum.py)

Outputs:
    items_mixed.jsonl   what run_batch.py consumes: qid + question text
    gold_mixed.jsonl    what ragas_batch.py consumes: qid + gold answer + references

The shuffle is seeded so the order — and therefore the run — is reproducible.
Numeric and narrative questions are interleaved, never pre-classified: the router
sees them in the order a real user would.
"""
import json
import random

SEED = 42
OUT_ITEMS = "items_mixed.jsonl"
OUT_GOLD = "gold_mixed.jsonl"


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    nar = load("test_locked.jsonl")
    num = load("test_num.jsonl")
    rows = []
    for r in nar:
        rows.append(dict(r, kind="narrative"))
    for r in num:
        rows.append(dict(r, kind="numeric"))
    random.Random(SEED).shuffle(rows)

    with open(OUT_ITEMS, "w", encoding="utf-8") as fi, open(OUT_GOLD, "w", encoding="utf-8") as fg:
        for r in rows:
            fi.write(json.dumps({"qid": r["qid"], "text": r["text"],
                                 "category": r.get("category")}, ensure_ascii=False) + "\n")
            fg.write(json.dumps({k: r[k] for k in ("qid", "text", "category", "gold", "references")
                                 if k in r}, ensure_ascii=False) + "\n")

    print(f"{OUT_ITEMS} / {OUT_GOLD}: {len(rows)} questions "
          f"({sum(1 for r in rows if r['kind'] == 'narrative')} narrative + "
          f"{sum(1 for r in rows if r['kind'] == 'numeric')} numeric), seed={SEED}")


if __name__ == "__main__":
    main()
