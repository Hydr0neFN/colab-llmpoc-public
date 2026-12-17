"""OpenAI-compatible streaming load generator for colab-llmpoc."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.server
import itertools
import json
from pathlib import Path
import threading
import time
from typing import Any

import requests


def _load_prompts(prompts: dict[str, Any] | str | Path) -> dict[str, list[dict[str, str]]]:
    if isinstance(prompts, dict):
        return prompts
    with open(prompts, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_set_prompts(data: dict[str, list[dict[str, str]]], set_name: str, conc: int) -> list[str]:
    code = [item["text"] for item in data.get("code", [])]
    prose = [item["text"] for item in data.get("prose", [])]
    if set_name == "code":
        items = code
    elif set_name == "prose":
        items = prose
    elif set_name == "mix":
        items = []
        for c, p in itertools.zip_longest(code, prose):
            if c is not None:
                items.append(c)
            if p is not None:
                items.append(p)
    else:
        raise ValueError(f"Unknown prompt set: {set_name}")

    if not items:
        return []
    if conc <= 1:
        return items

    out: list[str] = []
    for i in range(conc):
        text = items[i % len(items)]
        if i >= len(items):
            text = f"Variant {i}.\n{text}"
        out.append(text)
    return out


def _send_one(
    url: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    extra: dict[str, Any] | None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if extra:
        body.update(extra)

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    chunk_count = 0
    usage_tokens: int | None = None
    timings: dict[str, Any] | None = None
    sample_parts: list[str] = []
    sample_len = 0

    try:
        with requests.post(url, json=body, stream=True, timeout=timeout_s) as resp:
            if resp.status_code != 200:
                return {"ok": False, "error": f"HTTP {resp.status_code}"}
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                if not raw_line.startswith("data:"):
                    continue
                payload = raw_line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content") or delta.get("reasoning_content") or ""
                    if text:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        last_tok_t = now
                        chunk_count += 1
                        if sample_len < 300:
                            need = 300 - sample_len
                            piece = text[:need]
                            sample_parts.append(piece)
                            sample_len += len(piece)

                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    usage_tokens = int(usage["completion_tokens"])

                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    approx = usage_tokens is None
    tokens = usage_tokens if usage_tokens is not None else chunk_count
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else None
    per_req_tps: float | None = None
    if tokens > 1 and first_tok_t is not None and last_tok_t is not None and last_tok_t > first_tok_t:
        per_req_tps = (tokens - 1) / (last_tok_t - first_tok_t)

    return {
        "ok": True,
        "tokens": tokens,
        "approx": approx,
        "ttft_s": ttft_s,
        "per_req_tps": per_req_tps,
        "timings": timings,
        "sample": "".join(sample_parts),
    }


def _run_set(
    url: str,
    model: str,
    prompt_list: list[str],
    conc: int,
    max_tokens: int,
    reps: int,
    extra: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, int] | None, list[str]]:
    results: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    for _ in range(reps):
        if conc <= 1:
            for p in prompt_list:
                results.append(_send_one(url, model, p, max_tokens, extra))
        else:
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(_send_one, url, model, p, max_tokens, extra) for p in prompt_list]
                for fut in futs:
                    results.append(fut.result())
    wall_s = max(time.perf_counter() - t_start, 1e-9)

    ok_res = [r for r in results if r["ok"]]
    errors = len(results) - len(ok_res)
    total_tokens = sum(r["tokens"] for r in ok_res)
    ttfts = [r["ttft_s"] for r in ok_res if r["ttft_s"] is not None]
    tps_list = [r["per_req_tps"] for r in ok_res if r["per_req_tps"] is not None]
    any_approx = any(r["approx"] for r in ok_res)

    set_metrics: dict[str, Any] = {
        "agg_tps": round(total_tokens / wall_s, 3),
        "per_req_tps": round(sum(tps_list) / len(tps_list), 3) if tps_list else 0.0,
        "ttft_s": round(sum(ttfts) / len(ttfts), 4) if ttfts else 0.0,
        "tokens": total_tokens,
        "wall_s": round(wall_s, 4),
        "errors": errors,
    }
    if any_approx:
        set_metrics["approx"] = True

    draft_n_sum = 0
    predicted_n_sum = 0
    accepted_sum = 0
    saw_timings = False
    for r in ok_res:
        t = r.get("timings")
        if isinstance(t, dict) and ("predicted_n" in t or "draft_n" in t or "draft_n_accepted" in t):
            saw_timings = True
            predicted_n_sum += int(t.get("predicted_n") or 0)
            draft_n_sum += int(t.get("draft_n") or 0)
            accepted_sum += int(t.get("draft_n_accepted") or 0)

    draft_info = (
        {"n": predicted_n_sum, "accepted": accepted_sum, "draft_n": draft_n_sum}
        if saw_timings
        else None
    )
    samples = [r["sample"] for r in ok_res if r.get("sample")]
    return set_metrics, draft_info, samples


def run(
    base: str,
    model: str,
    prompts: dict[str, Any] | str | Path,
    conc: int,
    max_tokens: int = 512,
    reps: int = 1,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run load generation across code, prose, and mix prompt sets."""
    data = _load_prompts(prompts)
    url = f"{base.rstrip('/')}/v1/chat/completions"

    sets_out: dict[str, dict[str, Any]] = {}
    draft_out: dict[str, dict[str, int]] = {}
    all_samples: list[str] = []

    for set_name in ("code", "prose", "mix"):
        plist = _build_set_prompts(data, set_name, conc)
        metrics, draft_info, samples = _run_set(url, model, plist, conc, max_tokens, reps, extra)
        sets_out[set_name] = metrics
        if draft_info is not None:
            draft_out[set_name] = draft_info
        for s in samples:
            if len(all_samples) < 2:
                all_samples.append(s[:300])

    return {
        "conc": conc,
        "reps": reps,
        "sets": sets_out,
        "draft": draft_out if draft_out else None,
        "samples": all_samples[:2],
    }


def _selftest() -> int:
    state = {"count": 0, "mode": "usage_timings", "seen_prompts": []}
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            prompt_text = body["messages"][0]["content"]
            with lock:
                state["count"] += 1
                idx = state["count"]
                mode = state["mode"]
                state["seen_prompts"].append(prompt_text)

            if mode == "with_500" and idx == 1:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"internal error")
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            chunks: list[dict[str, Any]] = [
                {"choices": [{"delta": {"reasoning_content": "think "}}]},
                {"choices": [{"delta": {"content": "hello "}}]},
                {"choices": [{"delta": {"content": "world"}}]},
            ]
            last: dict[str, Any] = {"choices": [{"delta": {}}]}
            if mode in ("usage_timings", "with_500"):
                last["usage"] = {"completion_tokens": 10}
                last["timings"] = {"predicted_n": 10, "draft_n": 8, "draft_n_accepted": 6}
            chunks.append(last)

            for c in chunks:
                time.sleep(0.01)
                line = f"data: {json.dumps(c)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        prompts = {
            "code": [{"id": "C1", "text": "code1"}],
            "prose": [{"id": "P1", "text": "prose1"}],
        }

        # 1. usage + timings present, conc=1
        res1 = run(base, "test-model", prompts, conc=1, max_tokens=32, reps=1)
        assert res1["sets"]["code"]["tokens"] == 10, res1
        assert "approx" not in res1["sets"]["code"], res1
        assert res1["draft"]["code"] == {"n": 10, "accepted": 6, "draft_n": 8}, res1
        assert len(res1["samples"]) == 2 and "think hello world" in res1["samples"][0], res1

        # 2. usage missing, conc=4 (tests Variant prefix and approx fallback)
        state["mode"] = "no_usage"
        state["seen_prompts"].clear()
        res2 = run(base, "test-model", prompts, conc=4, max_tokens=32, reps=1)
        assert res2["sets"]["code"]["approx"] is True, res2
        assert res2["sets"]["code"]["tokens"] == 12, res2  # 4 reqs * 3 content/reasoning chunks
        assert res2["draft"] is None, res2
        assert any(p.startswith("Variant ") for p in state["seen_prompts"]), state["seen_prompts"]

        # 3. one HTTP 500
        state["mode"] = "with_500"
        state["count"] = 0
        res3 = run(base, "test-model", prompts, conc=1, max_tokens=32, reps=1)
        assert res3["sets"]["code"]["errors"] == 1, res3
        assert res3["sets"]["prose"]["errors"] == 0, res3
    finally:
        server.shutdown()
        server.server_close()

    print("loadgen.py selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI-API streaming load generator")
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="model")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--extra", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    extra = json.loads(args.extra) if args.extra else None
    result = run(
        base=args.base,
        model=args.model,
        prompts=args.prompts,
        conc=args.conc,
        max_tokens=args.max_tokens,
        reps=args.reps,
        extra=extra,
    )
    text = json.dumps(result)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
