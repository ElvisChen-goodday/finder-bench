"""RAGAS 四指标的批处理实现（每题 4 次调用），定义与 RAGAS 一致。

为什么不直接用 ragas 库：本机 30 rpm、单请求串行，ragas 每题要发 15+ 次请求
（instructor 结构化输出 + 重试），折合 ~40 秒/题，200×2 臂要 4.5 小时。
这里把"拆句 + 逐条判定"合并成一次调用，语义不变，调用数 4 倍下降。

四个指标：
  faithfulness        = 答案陈述中被上下文支持的比例
  context_recall      = 金标陈述中被上下文支持的比例
  context_precision   = 按相关性排序的加权平均精度（RAGAS 口径）
  answer_correctness  = 0.75·factual(TP/(TP+FP/FN 综合)) + 0.25·embedding 余弦

用法：python ragas_batch.py --arm gold|ret --n 200 [--chunk 20]
输出：batch_{arm}.jsonl（逐题）+ batch_summary_{arm}.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import q4

SYS = ("You are a strict evaluation judge. Output ONLY a compact JSON object, no prose, "
       "no markdown fences.")


def _json(text):
    """容错解析：取第一个 { 到最后一个 } 之间的 JSON。"""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(text[i:j + 1])
    except Exception:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", text[i:j + 1]))
        except Exception:
            return None


def faithfulness(answer, ctx):
    p = (f"CONTEXT:\n{ctx[:14000]}\n\nANSWER:\n{answer[:3000]}\n\n"
         "Split the ANSWER into atomic factual claims (max 8). For each claim decide whether "
         "it can be directly supported by the CONTEXT.\n"
         'Output JSON: {"claims":[{"text":"...","supported":true|false}]}')
    out, u = q4.chat([{"role": "system", "content": SYS}, {"role": "user", "content": p}],
                     max_tokens=1300)
    d = _json(out) or {}
    cl = d.get("claims") or []
    if not cl:
        t = len(re.findall(r'"supported"\s*:\s*true', out))
        f = len(re.findall(r'"supported"\s*:\s*false', out))
        return ((t / (t + f)) if t + f else None), out
    return sum(1 for c in cl if c.get("supported")) / len(cl), out


def context_recall(ref, ctx):
    p = (f"CONTEXT:\n{ctx[:14000]}\n\nREFERENCE ANSWER:\n{ref[:3000]}\n\n"
         "Split the REFERENCE ANSWER into atomic factual claims (max 8). For each claim decide "
         "whether it can be attributed to the CONTEXT.\n"
         'Output JSON: {"claims":[{"text":"...","attributed":true|false}]}')
    out, u = q4.chat([{"role": "system", "content": SYS}, {"role": "user", "content": p}],
                     max_tokens=1300)
    d = _json(out) or {}
    cl = d.get("claims") or []
    if not cl:
        t = len(re.findall(r'"attributed"\s*:\s*true', out))
        f = len(re.findall(r'"attributed"\s*:\s*false', out))
        return ((t / (t + f)) if t + f else None), out
    return sum(1 for c in cl if c.get("attributed")) / len(cl), out


def context_precision(q, ref, ctxs):
    blocks = "\n\n".join(f"[{i+1}] {c[:2500]}" for i, c in enumerate(ctxs))
    p = (f"QUESTION: {q}\n\nREFERENCE ANSWER:\n{ref[:1500]}\n\nCONTEXTS:\n{blocks[:14000]}\n\n"
         "For each context, decide whether it is useful for producing the REFERENCE ANSWER.\n"
         'Output JSON: {"useful":[true|false, ...]} in the same order as contexts.')
    out, u = q4.chat([{"role": "system", "content": SYS}, {"role": "user", "content": p}],
                     max_tokens=300)
    d = _json(out) or {}
    flags = d.get("useful") or []
    if len(flags) != len(ctxs):
        return None, out
    # RAGAS 口径：只在"命中位置"求 precision@k 的均值（AP），不除以候选总数
    hits, prec = 0, []
    for k, f in enumerate(flags, 1):
        if f:
            hits += 1
            prec.append(hits / k)
    return (sum(prec) / len(prec) if prec else 0.0), out


def answer_correctness(answer, ref):
    p = (f"REFERENCE ANSWER:\n{ref[:2500]}\n\nMODEL ANSWER:\n{answer[:2500]}\n\n"
         "Compare the two answers on their factual statements. Classify each model-answer "
         "statement as TP (matches reference), FP (not in reference / contradicts); and list "
         "facts in the reference that the model answer missed as FN.\n"
         'Output JSON: {"tp":n,"fp":n,"fn":n}')
    out, u = q4.chat([{"role": "system", "content": SYS}, {"role": "user", "content": p}],
                     max_tokens=300)
    d = _json(out) or {}
    try:
        tp, fp, fn = int(d.get("tp", 0)), int(d.get("fp", 0)), int(d.get("fn", 0))
    except Exception:
        return None, out
    denom = tp + fp + fn
    f1 = (2 * tp / (2 * tp + fp + fn)) if denom else 0.0
    return f1, out


_EMB = {}


def emb_sim(a, b):
    if "m" not in _EMB:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("BAAI/bge-m3")
        mdl = AutoModel.from_pretrained("BAAI/bge-m3", dtype=torch.bfloat16, device_map="cuda").eval()
        _EMB.update(tok=tok, mdl=mdl, torch=torch)
    tok, mdl, torch = _EMB["tok"], _EMB["mdl"], _EMB["torch"]
    with torch.no_grad():
        e = tok([a[:2000], b[:2000]], padding=True, truncation=True, max_length=512,
                return_tensors="pt").to("cuda")
        v = mdl(**e).last_hidden_state[:, 0].float()
        v = torch.nn.functional.normalize(v, dim=-1)
    return float((v[0] * v[1]).sum())


def evaluate_one(row, gold):
    q, ans, ctxs = row["question"], row["answer"], row["contexts"]
    ctx = "\n\n".join(ctxs)
    ref = gold[row["qid"]]["gold"]
    rec = {"qid": row["qid"], "category": row["category"]}
    rec["faithfulness"], r1 = faithfulness(ans, ctx)
    rec["context_recall"], r2 = context_recall(ref, ctx)
    rec["context_precision"], r3 = context_precision(q, ref, ctxs)
    f1, r4 = answer_correctness(ans, ref)
    sim = emb_sim(ans, ref)
    rec["answer_correctness"] = (0.75 * f1 + 0.25 * sim) if f1 is not None else None
    rec["_raw"] = {"faith": r1[:400], "recall": r2[:400], "prec": r3[:200], "corr": r4[:200]}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="ret")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--gold", default="sampled_qual.jsonl")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(f"arm_{a.arm}.jsonl", encoding="utf-8") if json.loads(l)["answer"]][:a.n]
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open(a.gold, encoding="utf-8")}
    out_path = Path(f"batch_{a.arm}.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["qid"] for l in out_path.open(encoding="utf-8")}
    todo = [r for r in rows if r["qid"] not in done]
    print(f"臂={a.arm}｜总 {len(rows)}｜待评 {len(todo)}", flush=True)

    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            rec = evaluate_one(r, gold)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % a.chunk == 0:
                el = (time.time() - t0) / 60
                print(f"  {i}/{len(todo)}｜{el:.1f} min｜eta {el/i*(len(todo)-i):.1f} min", flush=True)

    allr = [json.loads(l) for l in out_path.open(encoding="utf-8")]
    keys = ["faithfulness", "context_recall", "context_precision", "answer_correctness"]
    summ = {"arm": a.arm, "n": len(allr), "judge": q4.MODEL, "generator": q4.MODEL,
            "impl": "ragas-equivalent batched",
            "scores": {k: sum(x[k] for x in allr if isinstance(x.get(k), (int, float))) /
                          max(1, sum(1 for x in allr if isinstance(x.get(k), (int, float)))) for k in keys},
            "coverage": {k: sum(1 for x in allr if isinstance(x.get(k), (int, float))) for k in keys}}
    json.dump(summ, open(f"batch_summary_{a.arm}.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(summ, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
