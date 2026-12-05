"""OpenAI access shared by every experiment: retries, disk caches, token usage.

  chat(messages, model, n=1)   -> {"texts": [...], "usage": {...}, "cached": bool}
  embed(texts)                 -> np.ndarray, one row per text (cached by text)

Caches live in results/cache/ and are keyed by a hash of the exact request, so re-running
a configuration (or an ablation that shares prompts) never pays twice. Cached answers keep
the usage recorded when they were first generated, so cost tables stay correct.
"""
import hashlib
import json
import os
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "results", "cache")
EMBED_MODEL = "text-embedding-3-large"
_client, _lock = None, threading.Lock()


def client():
    global _client
    if _client is None:
        if not os.environ.get("OPENAI_API_KEY"):
            for line in open(os.path.join(ROOT, ".env")):
                if line.strip().startswith("OPENAI_API_KEY="):
                    os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
        from openai import OpenAI
        _client = OpenAI()
    return _client


def with_retry(fn, tries=6):
    for t in range(tries):
        try:
            return fn()
        except Exception as e:  # rate limits / transient errors
            if t == tries - 1:
                raise
            print(f"  retry in {2 ** t}s: {type(e).__name__}: {str(e)[:120]}")
            time.sleep(2 ** t)


def _key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ chat
class _ChatCache:
    def __init__(self, path):
        self.path, self.data = path, {}
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                self.data[r["key"]] = r

    def get(self, k):
        return self.data.get(k)

    def put(self, k, rec):
        with _lock:
            self.data[k] = rec
            with open(self.path, "a") as f:
                f.write(json.dumps({"key": k, **rec}) + "\n")


_chat_cache = None


def _cache():
    global _chat_cache
    if _chat_cache is None:
        os.makedirs(CACHE, exist_ok=True)
        _chat_cache = _ChatCache(os.path.join(CACHE, "chat.jsonl"))
    return _chat_cache


def is_cached(messages, model="gpt-6-luna", n=1):
    return _cache().get(_key({"model": model, "messages": messages, "n": n})) is not None


def chat(messages, model="gpt-6-luna", n=1):
    k = _key({"model": model, "messages": messages, "n": n})
    hit = _cache().get(k)
    if hit:
        return {"texts": hit["texts"], "usage": hit["usage"], "cached": True}
    t0 = time.time()
    r = with_retry(lambda: client().chat.completions.create(model=model, messages=messages, n=n))
    u = r.usage
    usage = {"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens,
             "reasoning_tokens": getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0,
             "calls": 1, "seconds": round(time.time() - t0, 2)}
    rec = {"texts": [c.message.content or "" for c in r.choices], "usage": usage}
    _cache().put(k, rec)
    return {**rec, "cached": False}


# ------------------------------------------------------------------ embeddings
_emb = None


def _emb_store():
    global _emb
    if _emb is None:
        os.makedirs(CACHE, exist_ok=True)
        p = os.path.join(CACHE, "embeddings.npz")
        _emb = dict(np.load(p)) if os.path.exists(p) else {}
    return _emb


def embed(texts, batch=64):
    store = _emb_store()
    keys = [_key([EMBED_MODEL, t]) for t in texts]
    todo = sorted({k: t for k, t in zip(keys, texts) if k not in store}.items())
    for s in range(0, len(todo), batch):
        chunk = todo[s:s + batch]
        r = with_retry(lambda: client().embeddings.create(model=EMBED_MODEL, input=[t for _, t in chunk]))
        for (k, _), d in zip(chunk, r.data):
            store[k] = np.asarray(d.embedding, dtype=np.float32)
    if todo:
        with _lock:
            np.savez(os.path.join(CACHE, "embeddings.npz"), **store)
    return np.stack([store[k] for k in keys]) if keys else np.zeros((0, 3072), np.float32)
