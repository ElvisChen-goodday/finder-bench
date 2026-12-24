"""从 FinDER 的金标答案里抽出"最终数值"，供 Tol/EM 打分用（Qwen4 抽取，缓存）。"""
import json
import re

import pyarrow.parquet as pq

import q4

SYS = ("Extract the single final numeric answer from a reference answer. Output ONLY JSON: "
       '{"number": <float>, "unit": "million|billion|percent|ratio|absolute|other", '
       '"basis": "<one clause>"}. If the answer is a percentage, give the percent value '
       "(0.18 for 0.18%), not the fraction.")


def main():
    import entity as E
    rows = pq.ParquetFile("finder.parquet").read().to_pylist()
    hold = set(json.load(open("results/label_report.json", encoding="utf-8"))["holdout_tickers"])
    ents = E.Entity()
    num = [r for r in rows if (r.get("type") or "None") != "None"
           and (ents.find(r["text"])[0] & hold)]
    print(f"数值题 {len(num)}", flush=True)
    out = open("gold_numbers.jsonl", "w", encoding="utf-8")
    for i, r in enumerate(num, 1):
        p = f"QUESTION: {r['text']}\n\nREFERENCE ANSWER:\n{r['answer'][:1500]}"
        o, _ = q4.chat([{"role": "system", "content": SYS}, {"role": "user", "content": p}],
                       max_tokens=200)
        j = o[o.find("{"):o.rfind("}") + 1]
        try:
            d = json.loads(j)
        except Exception:
            m = re.search(r"-?\d[\d,]*(?:\.\d+)?", r["answer"])
            d = {"number": float(m.group(0).replace(",", "")) if m else None, "unit": "other"}
        d["qid"] = r["_id"]
        out.write(json.dumps(d, ensure_ascii=False) + "\n")
        out.flush()
        if i % 20 == 0:
            print(f"  {i}/{len(num)}", flush=True)
    out.close()
    print("done", flush=True)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(
        description="Extract the final numeric gold answer per question from finder.parquet "
                    "using the LLM (cached in gold_numbers.jsonl). Needed by export_results.py "
                    "and the score_*.py scripts.").parse_args()
    main()
