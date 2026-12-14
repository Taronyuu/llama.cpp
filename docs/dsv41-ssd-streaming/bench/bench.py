#!/usr/bin/env python3
import argparse
import http.client
import json
import threading
import time


def run_session(host, port, system, turns, max_tokens, rows, idx):
    msgs = [{"role": "system", "content": system}]
    for turn in range(turns):
        msgs.append({"role": "user", "content": f"Turn {turn}: continue the diagnosis with one more paragraph."})
        body = json.dumps({
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "cache_prompt": True,
        })
        conn = http.client.HTTPConnection(host, port, timeout=7200)
        t0 = time.time()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        payload = resp.read()
        wall = time.time() - t0
        conn.close()
        if resp.status != 200:
            rows.append({"session": idx, "turn": turn, "error": payload[:400].decode("utf-8", "replace")})
            return
        data = json.loads(payload)
        tim = data.get("timings", {})
        text = (data["choices"][0]["message"].get("content") or "")
        rows.append({
            "session": idx,
            "turn": turn,
            "wall_s": round(wall, 2),
            "prompt_n": tim.get("prompt_n"),
            "cache_n": tim.get("cache_n"),
            "prefill_s": round((tim.get("prompt_ms") or 0) / 1000, 2),
            "prefill_tps": round(tim.get("prompt_per_second") or 0, 2),
            "predicted_n": tim.get("predicted_n"),
            "decode_tps": round(tim.get("predicted_per_second") or 0, 2),
            "chars": len(text),
        })
        msgs.append({"role": "assistant", "content": text})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--prefix-words", type=int, default=6000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()

    system = " ".join(
        f"Rule {i}: the operator must verify the deployment before the shift ends."
        for i in range(max(1, a.prefix_words // 12))
    )
    rows = []
    threads = [
        threading.Thread(target=run_session, args=(a.host, a.port, system, a.turns, a.max_tokens, rows, i))
        for i in range(a.sessions)
    ]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - t0

    rows.sort(key=lambda r: (r["session"], r["turn"]))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    errors = [r for r in rows if "error" in r]
    ok = [r for r in rows if r.get("predicted_n")]
    total_tokens = sum(r["predicted_n"] for r in ok)
    print(f"sessions={a.sessions} turns={a.turns} wall={elapsed:.1f}s output_tokens={total_tokens}")
    if elapsed and total_tokens:
        print(f"aggregate decode: {total_tokens / elapsed:.2f} tok/s across all sessions")
    print(f"{'sess':>4} {'turn':>4} {'prompt_n':>8} {'cache_n':>7} {'prefill_s':>9} {'decode_tps':>10} {'wall_s':>7}")
    for r in rows:
        if "error" in r:
            print(f"{r['session']:>4} {r['turn']:>4}  ERROR {r['error']}")
            continue
        print(f"{r['session']:>4} {r['turn']:>4} {r['prompt_n']:>8} {r['cache_n']:>7} "
              f"{r['prefill_s']:>9} {r['decode_tps']:>10} {r['wall_s']:>7}")
    if errors:
        print(f"FAILED requests: {len(errors)}")
    print(json.dumps({"sessions": a.sessions, "turns": a.turns, "wall_s": round(elapsed, 1),
                      "output_tokens": total_tokens,
                      "aggregate_decode_tps": round(total_tokens / elapsed, 2) if elapsed and total_tokens else 0}))


if __name__ == "__main__":
    main()
