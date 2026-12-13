"""题型路由：判断一个问题是否需要"计算数值"。

规则只做高置信快路径，其余交给 Qwen4 二分类（1 次调用），结果缓存到 route_cache.json。
"""
import json
import os
import re

import q4

NUM_STRONG = re.compile(
    r"what (percentage|percent|ratio|fraction)|how much|how many|by what percentage|"
    r"cagr|compound annual|yoy|y/y|qoq|per share|times|fold|margin|rate of|"
    r"increase[d]? by|decrease[d]? by|%\s*(change|of)|delta|" r"what was the (total|amount|number)",
    re.I)
NAR_STRONG = re.compile(
    r"describe|explain|summari[sz]e|discuss|what are the (risks?|policies|procedures)|"
    r"governance|board|compensation philosophy|legal proceedings|"
    r"how does .* (work|operate|affect)|why |strategy|outlook", re.I)

SYS = ('Decide whether the CORRECT ANSWER to this 10-K question must contain a COMPUTED number '
       '(percentage, ratio, difference, growth rate, per-share figure, average, count).\n'
       'numeric = the answer requires arithmetic on figures (e.g. "3 of 1,647 employees = 0.18%").\n'
       'narrative = the answer explains, describes, compares qualitatively, or lists\n'
       '  risks/policies/strategy, even when the wording mentions margins, costs or trends.\n\n'
       'Examples:\n'
       'Q: Impact of labor cost/flexibility on ORLY\'s union workforce %.\n'
       'A: {"needs_calculation": true, "confidence": 0.85, "reason": "asks for a percentage share"}\n'
       'Q: Effects of COST 2024 unionization on labor negs & SG&A impacts.\n'
       'A: {"needs_calculation": true, "confidence": 0.8, "reason": "asks for % of employees"}\n'
       'Q: VST, collective bargaining impacts on employee % vs. labor cost risk.\n'
       'A: {"needs_calculation": true, "confidence": 0.8, "reason": "asks for share vs. cost"}\n'
       'Q: INTU cost structure, margins, investor risk, & growth in CyberCRAFT.\n'
       'A: {"needs_calculation": false, "confidence": 0.9, "reason": "asks to describe structure"}\n'
       'Q: Cost variation of share repurchase at Roper from 2021 to 2023.\n'
       'A: {"needs_calculation": false, "confidence": 0.7, "reason": "asks why cost moved"}\n'
       'Q: Profitability ratios, pricing, cost control trends, and future outlook.\n'
       'A: {"needs_calculation": false, "confidence": 0.85, "reason": "asks for trends"}\n\n'
       'Output ONLY JSON: {"needs_calculation": true|false, "confidence": 0-1, "reason": "<short>"}')

VERSION = 4
BIAS = os.environ.get("ROUTE_BIAS", "0") == "1"      # 偏置：强数值标记 → 强制数值路
MODE = os.environ.get("ROUTE_MODE", "llm")           # llm | clf | deberta
STRONG_NUM = re.compile(r"%|ratio|tax rate|rate of|margin|per[- ]share|headcount|"
                        r"how much|how many|delta|cagr|yoy|y/y|qoq", re.I)
DEB_THR = float(os.environ.get("ROUTE_DEB_THR", "0.5"))
DEB_DIRS = ("deberta_route", "deberta_bal")          # 偏置版 + 平衡版，取平均
_clf = None
_deb = None


def _load_deberta():
    global _deb
    if _deb is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(DEB_DIRS[0])
        models = [AutoModelForSequenceClassification.from_pretrained(
            p, num_labels=2, dtype=torch.float32).eval().cuda() for p in DEB_DIRS]
        _deb = (tok, models, torch)
    return _deb


def _deberta_proba(question):
    tok, models, torch = _load_deberta()
    enc = tok(question, truncation=True, max_length=128, return_tensors="pt").to("cuda")
    ps = []
    with torch.no_grad():
        for m in models:
            lg = m(**enc).logits
            ps.append(float(torch.softmax(lg, -1)[0, 1]))
    return sum(ps) / len(ps), DEB_THR


def _load_clf():
    global _clf
    if _clf is None:
        import pickle
        _clf = pickle.load(open("route_clf.pkl", "rb"))
    return _clf


def _clf_proba(question):
    import numpy as np
    import search as S
    m = _load_clf()
    v = S.embed([question])[0].reshape(1, -1).astype(np.float32)
    return float(m["clf"].predict_proba(m["scaler"].transform(v))[0, 1]), float(m["thr"])

_cache = {}
CACHE = "route_cache.json"


def _load():
    global _cache
    if not _cache and os.path.exists(CACHE):
        _cache = json.loads(open(CACHE, encoding="utf-8").read())


def _save():
    json.dump(_cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)


def route(qid, question, use_llm=True, conf_thr=0.7):
    """返回 (最终路由, 原始路由, 依据强度, 依据)。

    v3：让模型写出所需算式；formula == NONE → 论述题，否则数值题。
    conf 在这里取 1.0（判出算式）/ 0.0（NONE），仅用于日志兼容。
    """
    _load()
    if qid in _cache and _cache[qid].get("v") == VERSION and _cache[qid].get("mode") == MODE:
        c = _cache[qid]
        raw, conf, how = c["raw"], c["conf"], c["how"]
    else:
        if MODE == "deberta":
            p, thr = _deberta_proba(question)
            raw = "numeric" if p >= thr else "narrative"
            conf, how = round(p, 3), "deberta"
        elif MODE == "clf":
            p, thr = _clf_proba(question)
            raw = "numeric" if (p >= thr or STRONG_NUM.search(question)) else "narrative"
            conf, how = round(p, 3), "clf"
        elif NUM_STRONG.search(question):
            raw, conf, how = "numeric", 1.0, "rule_num"
        elif NAR_STRONG.search(question):
            raw, conf, how = "narrative", 0.0, "rule_nar"
        elif not use_llm:
            raw, conf, how = "narrative", 0.0, "default"
        else:
            out, _ = q4.chat([{"role": "system", "content": SYS},
                              {"role": "user", "content": question}], max_tokens=200)
            try:
                d = json.loads(out[out.find("{"):out.rfind("}") + 1])
                raw = "numeric" if d.get("needs_calculation") else "narrative"
                conf = float(d.get("confidence", 0.6))
                how = "llm"
            except Exception:
                raw, conf, how = "narrative", 0.0, "llm_unparsed"
        if BIAS and raw == "narrative" and STRONG_NUM.search(question):
            raw, conf, how = "numeric", 0.6, how + "+bias"
        final = raw
        _cache.setdefault(qid, {}).update({"v": VERSION, "mode": MODE, "raw": raw, "conf": conf,
                                           "how": how, "route": final})
        _save()
    return raw, raw, conf, how


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Question router: numeric or narrative. Mode comes from ROUTE_MODE "
                    "(llm | clf | deberta); `deberta` is the one used in the reported run.")
    ap.add_argument("--demo", action="store_true",
                    help="route three sample questions and print the decisions")
    ap.add_argument("question", nargs="*", help="optionally, questions to route")
    a = ap.parse_args()
    demo = ["Delta in CBOE Data & Access Solutions rev from 2021-23.",
            "What are the main risk factors related to cybersecurity?",
            "Cboe's earnings impact from market data vs reg fees analysis for ticker."]
    for q in (a.question or (demo if a.demo or not a.question else [])):
        print(route(hash(q), q))
