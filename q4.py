"""Qwen4 客户端：绕开本地代理、默认关思考、30 rpm 全局限速。

环境变量：Q4_BASE / Q4_MODEL / Q4_KEY（或同目录 .q4key）
服务限制（据接入文档）：30 请求/分钟、单请求串行。
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request

BASE = os.environ.get("Q4_BASE", "")


def _require_base():
    """Fail on first call, not on import: --help and GPU-only phases stay usable."""
    if not BASE:
        raise RuntimeError(
            "Q4_BASE is not set. Point it at an OpenAI-compatible chat endpoint, e.g.\n"
            "  export Q4_BASE=http://localhost:8001/v1   export Q4_MODEL=<served model name>\n"
            "(only generation and judging need it; retrieval and reranking do not)")
    return BASE
MODEL = os.environ.get("Q4_MODEL", "Qwen4-35B-A3B-NVFP4")
RPM = int(os.environ.get("Q4_RPM", "28"))       # 留 2 请求余量
THINK = os.environ.get("Q4_THINK", "0") == "1"  # 默认关思考


def _key():
    k = os.environ.get("Q4_KEY", "")
    if k:
        return k
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".q4key")
    if os.path.exists(p):
        return open(p, encoding="utf-8").read().strip()
    return ""


KEY = _key()

# 内网地址一律不走 http_proxy（127.0.0.1:18081 会把 POST body 弄坏）
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_lock = threading.Lock()
_stamps = []


def _limit():
    """滑动窗口限速：每分钟最多 RPM 次。"""
    while True:
        with _lock:
            now = time.time()
            while _stamps and now - _stamps[0] > 60:
                _stamps.pop(0)
            if len(_stamps) < RPM:
                _stamps.append(now)
                return
            wait = 60 - (now - _stamps[0]) + 0.05
        time.sleep(max(wait, 0.05))


def chat(messages, temperature=0.0, max_tokens=1400, retries=6, timeout=300, think=None):
    think = THINK if think is None else think
    payload = {"model": MODEL, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens}
    if not think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode()
    last = None
    for i in range(retries):
        _limit()
        req = urllib.request.Request(_require_base().rstrip("/") + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + KEY})
        try:
            with _opener.open(req, timeout=timeout) as r:
                d = json.loads(r.read().decode())
            m = d["choices"][0]["message"]
            out = (m.get("content") or "").strip()
            if out:
                return out, d.get("usage", {})
            last = "empty content (reasoning only): " + (m.get("reasoning_content") or "")[:80]
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode()[:200]
            except Exception:
                pass
            last = f"HTTP {e.code}: {detail}"
            if e.code == 429:
                time.sleep(20)
            elif e.code in (500, 502, 503, 504):
                time.sleep(15 * (i + 1))     # 服务端排队/重启：退避更久
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 * (i + 1))
    return "", {"error": last}


if __name__ == "__main__":
    t = time.time()
    out, u = chat([{"role": "user", "content": "Say OK"}], max_tokens=50)
    print(repr(out[:60]), u, f"{time.time()-t:.1f}s")
