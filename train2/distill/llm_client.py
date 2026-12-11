"""
О29: клиент llama-server + замер скорости и памяти.

Все запросы идут только на 127.0.0.1:8081 (локальный llama-server).
"""
import json
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8081"


def post(path, payload, timeout=600):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(URL + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def health():
    try:
        with urllib.request.urlopen(URL + "/health", timeout=10) as r:
            return r.status
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def props():
    with urllib.request.urlopen(URL + "/props", timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def chat(messages, max_tokens=512, temperature=0.0, top_p=1.0,
         top_k=40, repeat_penalty=1.0, seed=None, stop=None):
    p = {"model": "local", "messages": messages,
         "max_tokens": max_tokens, "temperature": temperature,
         "top_p": top_p, "top_k": top_k,
         "repeat_penalty": repeat_penalty, "stream": False}
    if seed is not None:
        p["seed"] = seed
    if stop:
        p["stop"] = stop
    t0 = time.time()
    r = post("/v1/chat/completions", p)
    dt = time.time() - t0
    u = r.get("usage", {})
    return {"text": r["choices"][0]["message"]["content"],
            "finish": r["choices"][0].get("finish_reason"),
            "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "elapsed": dt,
            "tok_s": (u.get("completion_tokens") or 0) / dt if dt else 0,
            "raw": r}


if __name__ == "__main__":
    print("health:", health())
    try:
        pr = props()
        print("model:", pr.get("model_path"))
        print("n_ctx:", pr.get("default_generation_settings", {})
              .get("n_ctx"))
    except Exception as e:
        print("props:", e)

    print()
    print("=== холодный запрос ===")
    r = chat([{"role": "user",
               "content": "Сколько будет 2+2? Ответь одним числом."}],
             max_tokens=64)
    print(f"  текст: {r['text']!r}")
    print(f"  prompt={r['prompt_tokens']} completion={r['completion_tokens']} "
          f"{r['elapsed']:.1f} с  {r['tok_s']:.1f} ток/с")

    print()
    print("=== тёплый запрос ===")
    r = chat([{"role": "user",
               "content": "Сколько будет 17*23? Ответь одним числом."}],
             max_tokens=64)
    print(f"  текст: {r['text']!r}")
    print(f"  {r['elapsed']:.1f} с  {r['tok_s']:.1f} ток/с")
