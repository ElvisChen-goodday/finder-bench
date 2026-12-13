"""A15 原版双路召回（表路 + 文路），供统一入口在数值路由上使用。

表路：稠密 / BM25（含表 mask）/ 行标签 三路 RRF → top-30
文路：稠密 / BM25 两路 RRF → top-30
合并：并集，按两路分数之和排序
"""
import collections
import json
import math
import pickle
import re

import numpy as np

import search as S
from pilot_a15 import STOP, TRE, bm25, norm_query

TOPK = 30


class DualPath:
    def __init__(self):
        d = S.load()
        S.encoder()
        self.meta, self.pages, self.V = d["meta"], d["pages"], d["vecs"]
        self.pnums = [set(x.replace(",", "") for x in s) for s in
                      pickle.loads(open("page_nums.pkl", "rb").read())]
        self.rowlab = {}
        for line in open("rowlabels.jsonl", encoding="utf-8"):
            r = json.loads(line)
            self.rowlab[r["doc_id"]] = r["labels"]
        tick = {}
        for i, m in enumerate(self.meta):
            tick.setdefault(m["ticker"], []).append(i)
        self.tick = {t: np.array(v, dtype=np.int32) for t, v in tick.items()}
        self.has_tbl = np.array([p["n_tables"] > 0 for p in self.pages])
        NEGP = re.compile(r"exhibit\s+index|table\s+of\s+contents|^\s*signatures\s*$", re.I | re.M)
        self.bad = np.array([bool(NEGP.search(p["text"])) or (p["n_tables"] == 0 and len(p["text"]) < 900)
                             for p in self.pages])

    def dense_scores(self, q, entity_hit):
        qv = S.embed([q])[0]
        sc = self.V.astype(np.float32) @ qv
        hit = [t for t in entity_hit if t in self.tick]
        if hit:
            sc[np.concatenate([self.tick[t] for t in hit])] += 0.15
        sc[self.bad] -= 0.10
        return sc

    def pool(self, entity_hit, sc, cap=200):
        pl = [int(i) for t in entity_hit for i in self.tick[t]] if entity_hit else []
        pl = pl or [int(i) for i in np.argsort(-sc)[:cap]]
        return pl

    def dual(self, q, entity_hit, sc):
        pl = self.pool(entity_hit, sc)
        s_sub = sc[pl]
        b = bm25(norm_query(q), {p: self.pages[p]["text"] for p in pl}, pl)
        mask = np.array([self.has_tbl[p] for p in pl])
        qts = set(t for t in TRE.findall(norm_query(q)) if t not in STOP and len(t) > 1)
        rowlex = {}
        for p in pl:
            best_r = 0.0
            for lab in self.rowlab.get(self.meta[p]["doc_id"], []):
                lt = set(TRE.findall(lab.lower()))
                if lt and qts:
                    best_r = max(best_r, len(lt & qts) / len(qts))
            rowlex[p] = best_r
        tscore = collections.defaultdict(float)
        for arr in (s_sub, b):
            order = np.argsort(-np.where(mask, arr, -1e9))
            for rr, j in enumerate(order):
                tscore[pl[j]] += 1.0 / (60 + rr)
        for rr, p in enumerate(sorted(rowlex, key=lambda x: -rowlex[x])):
            tscore[p] += 1.0 / (60 + rr)
        table_path = [p for p, _ in sorted(tscore.items(), key=lambda x: -x[1])][:TOPK]
        xscore = collections.defaultdict(float)
        for arr in (s_sub, b):
            order = np.argsort(-arr)
            for rr, j in enumerate(order):
                xscore[pl[j]] += 1.0 / (60 + rr)
        text_path = [p for p, _ in sorted(xscore.items(), key=lambda x: -x[1])][:TOPK]
        return sorted(set(table_path) | set(text_path),
                      key=lambda p: -(tscore.get(p, 0) + xscore.get(p, 0)))
