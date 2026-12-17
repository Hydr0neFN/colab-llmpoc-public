#!/usr/bin/env python3
"""k3_think.py: evaluate thinking off / low / on on Polyglot Python and HumanEval+."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_PR_REF = "pull/33695/head"
LLAMA_DEFAULT_COMMIT = "b50ae14ff36d3ffaafd098a4782bda202a6d96a0"
MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
POLYGLOT_REPO = "https://github.com/Aider-AI/polyglot-benchmark"
HUMANEVAL_PLUS_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
)
DEFAULT_PORT = 18302

MODES = {
    "off": {"chat_template_kwargs": {"enable_thinking": False}},
    "low": {"reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": True}},
    "on": {"chat_template_kwargs": {"enable_thinking": True}},
}

CELL_SPECS = [
    ("IQ2_XXS", "off", "A"),
    ("IQ2_XXS", "off", "B"),
    ("IQ2_XXS", "low", "A"),
    ("IQ2_XXS", "low", "B"),
    ("IQ2_XXS", "on", "A"),
    ("IQ2_XXS", "on", "B"),
    ("IQ3_XXS", "off", "A"),
    ("IQ3_XXS", "off", "B"),
    ("IQ3_XXS", "low", "A"),
    ("IQ3_XXS", "low", "B"),
]


def cell_name(quant, mode, suite):
    return f"{quant}.{mode}.{suite}"


ALL_CELLS = [cell_name(q, m, s) for q, m, s in CELL_SPECS]


def get_dirs():
    work = Path(os.environ.get("POC_WORK", "/content/work"))
    out = Path(os.environ.get("POC_OUT", "/content/out"))
    return work, out


def run_cmd(cmd, cwd=None, timeout=None, check=True):
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        timeout=timeout,
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def detect_cuda_arch():
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return "75"
    cap = res.stdout.strip().splitlines()[0].strip()
    return cap.replace(".", "")


def build_llama_cpp(work_dir, ref):
    llama_dir = work_dir / "llama.cpp"
    server_bin = llama_dir / "build" / "bin" / "llama-server"
    if server_bin.exists():
        return server_bin
    work_dir.mkdir(parents=True, exist_ok=True)
    if not llama_dir.exists():
        run_cmd(["git", "clone", LLAMA_REPO, str(llama_dir)])
    run_cmd(["git", "fetch", "origin", LLAMA_PR_REF], cwd=llama_dir)
    # The PR was force-pushed (12-07): the pinned commit is no longer on its head, so fetch it by SHA.
    run_cmd(["git", "fetch", "origin", ref], cwd=llama_dir)
    run_cmd(["git", "checkout", ref], cwd=llama_dir)
    arch = detect_cuda_arch()
    run_cmd(
        [
            "cmake",
            "-B",
            "build",
            "-DGGML_CUDA=ON",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        ],
        cwd=llama_dir,
    )
    nproc = str(os.cpu_count() or 4)
    run_cmd(
        [
            "cmake",
            "--build",
            "build",
            "--config",
            "Release",
            "--target",
            "llama-server",
            "-j",
            nproc,
        ],
        cwd=llama_dir,
    )
    return server_bin


def download_models(work_dir, quants):
    from huggingface_hub import hf_hub_download

    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    shard1_paths = {}
    for q in quants:
        f1 = f"UD-{q}/Qwen4-35B-A3B-UD-{q}-00001-of-00002.gguf"
        f2 = f"UD-{q}/Qwen4-35B-A3B-UD-{q}-00002-of-00002.gguf"
        p1 = hf_hub_download(repo_id=MODEL_REPO, filename=f1, local_dir=str(models_dir))
        hf_hub_download(repo_id=MODEL_REPO, filename=f2, local_dir=str(models_dir))
        shard1_paths[q] = Path(p1)
    return shard1_paths


def gpu_used_mib():
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return 0
    return int(float(res.stdout.strip().splitlines()[0].strip()))

FIT_VRAM_MIB = 40000


def fit_mode():
    """True on a GPU under 40 GB (e.g. L4 24 GB).

    In fit mode the drivers omit -ngl and -ot, so llama.cpp --fit (default on)
    places the weights itself: it moves MoE expert tensors to CPU RAM until the
    model fits in VRAM. K3_FIT=1/0 forces the mode (selftests, manual runs).
    """
    forced = os.environ.get("K3_FIT", "").strip()
    if forced in ("0", "1"):
        return forced == "1"
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if res.returncode != 0 or not res.stdout.strip():
        return False
    return int(float(res.stdout.strip().splitlines()[0].strip())) < FIT_VRAM_MIB


def gpu_placement_flags():
    """-ngl 99 on a big GPU; nothing in fit mode (llama.cpp --fit decides)."""
    return [] if fit_mode() else ["-ngl", "99"]


def wait_vram_free(baseline_mib, timeout_s=60):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if gpu_used_mib() <= baseline_mib + 256:
            return
        time.sleep(0.5)


def start_server(server_bin, shard1_path, port, log_path):
    cmd = [
        str(server_bin),
        "-m",
        str(shard1_path),
        *gpu_placement_flags(),
        "-np",
        "4",
        "-c",
        "98304",
        "-kvu",
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "--jinja",
        "--reasoning",
        "auto",
        *([] if fit_mode() else ["-ot", "per_layer_token_embd=CPU"]),
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    kwargs = {"stdout": log_file, "stderr": subprocess.STDOUT}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    return proc, log_file


def stop_server(proc, log_file, baseline_mib=None):
    if proc is not None and proc.poll() is None:
        if os.name != "nt":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        else:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    if log_file is not None:
        log_file.close()
    if baseline_mib is not None and os.name != "nt":
        wait_vram_free(baseline_mib)


def tail_text(path, n_chars=400):
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-n_chars:]


def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, json.loads(raw)


def wait_for_server(base_url, proc, timeout_s=300):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            status, body = http_json(f"{base_url}/health", timeout=5)
            if status == 200 and body.get("status", "ok") in ("ok", "no slot available"):
                return
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass
        time.sleep(1.0)
    raise TimeoutError("server health check timed out")


def parse_completion(resp_json):
    choices = resp_json.get("choices") or []
    if not choices:
        raise ValueError("missing choices in response")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or ""
    finish_reason = choice.get("finish_reason") or ""
    cut = finish_reason == "length"
    usage = resp_json.get("usage") or {}
    tokens = int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    rt = details.get("reasoning_tokens")
    if rt is None:
        rt = usage.get("reasoning_tokens")
    reasoning_tokens = int(rt or 0)
    return {
        "content": content,
        "reasoning_content": reasoning_content,
        "finish_reason": finish_reason,
        "cut": cut,
        "tokens": tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def chat_complete(base_url, prompt, mode, max_tokens, timeout=600):
    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    payload.update(MODES[mode])
    _, resp_json = http_json(f"{base_url}/v1/chat/completions", payload, timeout=timeout)
    return parse_completion(resp_json)


def inspect_props_template(base_url):
    try:
        _, props = http_json(f"{base_url}/props", timeout=15)
    except Exception as exc:
        return f"props_error:{exc}"
    tmpl = props.get("chat_template") or ""
    if not tmpl:
        return "no_chat_template"
    candidates = []
    for key in ("reasoning_effort", "thinking_budget", "enable_thinking", "effort", "thinking"):
        if key in tmpl:
            candidates.append(key)
    return f"template_fields={','.join(candidates) or 'none'}"


def check_modes(base_url):
    probe_prompt = "Write a Python function is_prime(n) returning bool. Think step by step."
    results = {}
    for mode in ("off", "low", "on"):
        parsed = chat_complete(base_url, probe_prompt, mode, max_tokens=1024, timeout=180)
        results[mode] = parsed["reasoning_tokens"]
    info = f"mode_check reasoning_tokens: off={results['off']} low={results['low']} on={results['on']}"
    if results["low"] == results["on"]:
        tmpl_info = inspect_props_template(base_url)
        info += f" | low==on -> {tmpl_info}"
    print(info, flush=True)
    return info


def extract_code_block(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1]
    return text


def clean_subproc_env(tmpdir):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmpdir),
        "TMPDIR": str(tmpdir),
        "TEMP": str(tmpdir),
        "TMP": str(tmpdir),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def set_mem_limit_2gb():
    if os.name != "nt":
        import resource

        limit = 2 * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def run_sandboxed_python(cmd, cwd, timeout_s):
    kwargs = {
        "cwd": str(cwd),
        "env": clean_subproc_env(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "timeout": timeout_s,
    }
    if os.name != "nt":
        kwargs["preexec_fn"] = set_mem_limit_2gb
    try:
        res = subprocess.run(cmd, **kwargs)
        return res.returncode == 0, res.stdout or ""
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return False, f"TIMEOUT after {timeout_s}s\n{out}"


def load_polyglot_tasks(work_dir):
    repo_dir = work_dir / "polyglot-benchmark"
    if not repo_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", POLYGLOT_REPO, str(repo_dir)])
    practice_dir = repo_dir / "python" / "exercises" / "practice"
    tasks = []
    for ex_dir in sorted(p for p in practice_dir.iterdir() if p.is_dir()):
        cfg_path = ex_dir / ".meta" / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        sol_files = cfg.get("files", {}).get("solution", [])
        if not sol_files:
            continue
        sol_rel = sol_files[0]
        stub_path = ex_dir / sol_rel
        if not stub_path.exists():
            continue
        instr = ""
        for doc_name in ("instructions.md", "instructions.append.md"):
            doc_path = ex_dir / ".docs" / doc_name
            if doc_path.exists():
                instr += doc_path.read_text(encoding="utf-8", errors="replace") + "\n"
        stub = stub_path.read_text(encoding="utf-8", errors="replace")
        tasks.append(
            {
                "task_id": ex_dir.name,
                "ex_dir": ex_dir,
                "sol_rel": sol_rel,
                "instructions": instr,
                "stub": stub,
            }
        )
    return tasks


def eval_polyglot_task(task, code):
    with tempfile.TemporaryDirectory() as tmp:
        work_ex = Path(tmp) / task["ex_dir"].name
        shutil.copytree(task["ex_dir"], work_ex)
        (work_ex / task["sol_rel"]).write_text(code, encoding="utf-8")
        return run_sandboxed_python([sys.executable, "-m", "pytest", "-q"], work_ex, timeout_s=60)


def run_polyglot_one(base_url, task, mode):
    max_tokens = 8192 if mode == "off" else 16384
    prompt = (
        f"{task['instructions']}\n"
        f"Complete the following Python file `{task['sol_rel']}`. "
        f"Return the full file inside a ```python``` code block.\n\n"
        f"```python\n{task['stub']}\n```"
    )
    t0 = time.monotonic()
    total_tokens = 0
    total_rt = 0

    resp1 = chat_complete(base_url, prompt, mode, max_tokens=max_tokens)
    total_tokens += resp1["tokens"]
    total_rt += resp1["reasoning_tokens"]
    if resp1["cut"]:
        dt = time.monotonic() - t0
        return {
            "task": task["task_id"],
            "pass": False,
            "try": 1,
            "tokens": total_tokens,
            "reasoning_tokens": total_rt,
            "seconds": round(dt, 3),
            "cut": True,
        }

    code1 = extract_code_block(resp1["content"])
    ok1, out1 = eval_polyglot_task(task, code1)
    if ok1:
        dt = time.monotonic() - t0
        return {
            "task": task["task_id"],
            "pass": True,
            "try": 1,
            "tokens": total_tokens,
            "reasoning_tokens": total_rt,
            "seconds": round(dt, 3),
            "cut": False,
        }

    prompt2 = (
        f"{prompt}\n\n"
        f"Your previous solution failed pytest with the following output (last 3000 chars):\n"
        f"```\n{out1[-3000:]}\n```\n"
        f"Fix the solution and return the full file `{task['sol_rel']}` inside a ```python``` code block."
    )
    resp2 = chat_complete(base_url, prompt2, mode, max_tokens=max_tokens)
    total_tokens += resp2["tokens"]
    total_rt += resp2["reasoning_tokens"]
    if resp2["cut"]:
        dt = time.monotonic() - t0
        return {
            "task": task["task_id"],
            "pass": False,
            "try": 2,
            "tokens": total_tokens,
            "reasoning_tokens": total_rt,
            "seconds": round(dt, 3),
            "cut": True,
        }

    code2 = extract_code_block(resp2["content"])
    ok2, _ = eval_polyglot_task(task, code2)
    dt = time.monotonic() - t0
    return {
        "task": task["task_id"],
        "pass": bool(ok2),
        "try": 2,
        "tokens": total_tokens,
        "reasoning_tokens": total_rt,
        "seconds": round(dt, 3),
        "cut": False,
    }


def load_humaneval_plus_tasks(work_dir):
    gz_path = work_dir / "HumanEvalPlus.jsonl.gz"
    if not gz_path.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        last_err = None
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(HUMANEVAL_PLUS_URL, str(gz_path))
                break
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(5)
        else:
            raise RuntimeError(
                f"Failed to download HumanEval+ from {HUMANEVAL_PLUS_URL}: {last_err}"
            ) from last_err
    tasks = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def build_humaneval_harness(task, code):
    entry = task["entry_point"]
    if f"def {entry}" not in code:
        candidate_src = task["prompt"] + "\n" + code
    else:
        candidate_src = code
    harness = {
        "entry_point": entry,
        "test": task.get("test", ""),
        "prompt": task.get("prompt", ""),
        "canonical_solution": task.get("canonical_solution", ""),
        "base_input": task.get("base_input", []),
        "plus_input": task.get("plus_input", []),
        "atol": task.get("atol", 0),
    }
    runner = (
        "import json, math, sys\n"
        "def eq_val(a, b, atol):\n"
        "    if isinstance(a, float) or isinstance(b, float):\n"
        "        try:\n"
        "            if math.isnan(a) and math.isnan(b): return True\n"
        "            return abs(a - b) <= max(atol, 1e-9)\n"
        "        except Exception:\n"
        "            return False\n"
        "    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):\n"
        "        return len(a) == len(b) and all(eq_val(x, y, atol) for x, y in zip(a, b))\n"
        "    return a == b\n"
        "with open('solution.py', 'r', encoding='utf-8') as f:\n"
        "    sol_src = f.read()\n"
        "with open('harness.json', 'r', encoding='utf-8') as f:\n"
        "    h = json.load(f)\n"
        "ns = {}\n"
        "exec(sol_src, ns)\n"
        "fn = ns[h['entry_point']]\n"
        "if h['test']:\n"
        "    tns = dict(ns)\n"
        "    exec(h['test'], tns)\n"
        "    tns['check'](fn)\n"
        "inputs = (h.get('base_input') or []) + (h.get('plus_input') or [])\n"
        "if inputs and h.get('canonical_solution'):\n"
        "    rns = {}\n"
        "    exec(h['prompt'] + h['canonical_solution'], rns)\n"
        "    ref = rns[h['entry_point']]\n"
        "    atol = float(h.get('atol') or 0)\n"
        "    for inp in inputs:\n"
        "        args = inp if isinstance(inp, list) else [inp]\n"
        "        got = fn(*args)\n"
        "        exp = ref(*args)\n"
        "        if not eq_val(got, exp, atol):\n"
        "            raise AssertionError(f'mismatch for {args}: {got!r} != {exp!r}')\n"
    )
    return candidate_src, harness, runner


def eval_humaneval_task(task, code):
    candidate_src, harness, runner = build_humaneval_harness(task, code)
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        (tdir / "solution.py").write_text(candidate_src, encoding="utf-8")
        (tdir / "harness.json").write_text(json.dumps(harness), encoding="utf-8")
        (tdir / "run_test.py").write_text(runner, encoding="utf-8")
        return run_sandboxed_python([sys.executable, "run_test.py"], tdir, timeout_s=30)


def run_humaneval_one(base_url, task, mode):
    max_tokens = 8192 if mode == "off" else 16384
    prompt = (
        "Complete the following Python function. "
        "Return the complete Python code inside a ```python``` code block.\n\n"
        f"```python\n{task['prompt']}\n```"
    )
    t0 = time.monotonic()
    resp = chat_complete(base_url, prompt, mode, max_tokens=max_tokens)
    dt = time.monotonic() - t0
    if resp["cut"]:
        return {
            "task": task["task_id"],
            "pass": False,
            "try": 1,
            "tokens": resp["tokens"],
            "reasoning_tokens": resp["reasoning_tokens"],
            "seconds": round(dt, 3),
            "cut": True,
        }
    code = extract_code_block(resp["content"])
    ok, _ = eval_humaneval_task(task, code)
    return {
        "task": task["task_id"],
        "pass": bool(ok),
        "try": 1,
        "tokens": resp["tokens"],
        "reasoning_tokens": resp["reasoning_tokens"],
        "seconds": round(dt, 3),
        "cut": False,
    }


def append_jsonl(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return line


def load_done_cells(jsonl_path):
    done = set()
    if not jsonl_path.exists():
        return done
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if rec.get("ok") is True and "cell" in rec:
                done.add(rec["cell"])
        except json.JSONDecodeError:
            continue
    return done


def exact_two_sided_sign_test(n1, n2):
    n = n1 + n2
    if n == 0:
        return 1.0
    k = min(n1, n2)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2**n))


def build_summary(jsonl_path, tasks_jsonl_path):
    cells = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                try:
                    cells.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    header = (
        f"{'cell':<16} {'ok':<5} {'pass/tot':<10} {'1st_try':<8} "
        f"{'mean_tok':<9} {'wall_s':<8} {'pass/hr':<9} {'cut':<5} {'err'}"
    )
    lines = [header, "-" * len(header)]
    for c in cells:
        pt = f"{c.get('passed', 0)}/{c.get('total', 0)}"
        err = (c.get("err") or "").replace("\n", " ")[:80]
        lines.append(
            f"{c.get('cell', ''):<16} "
            f"{str(c.get('ok', False)):<5} "
            f"{pt:<10} "
            f"{c.get('first_try', 0):<8} "
            f"{c.get('mean_tokens', 0.0):<9.1f} "
            f"{c.get('wall_s', 0.0):<8.1f} "
            f"{c.get('passed_per_hr', 0.0):<9.1f} "
            f"{c.get('cut', 0):<5} "
            f"{err}"
        )

    # Pairwise sign test from k3_tasks.jsonl
    task_pass = {}
    if tasks_jsonl_path.exists():
        for line in tasks_jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                task_pass.setdefault(rec["cell"], {})[rec["task"]] = bool(rec.get("pass"))
            except (json.JSONDecodeError, KeyError):
                pass

    lines.append("")
    lines.append("Pairwise sign tests (two-sided exact):")
    groups = {}
    for q, m, s in CELL_SPECS:
        cname = cell_name(q, m, s)
        if cname in task_pass:
            groups.setdefault((q, s), []).append(m)

    for (q, s), modes in sorted(groups.items()):
        for i in range(len(modes)):
            for j in range(i + 1, len(modes)):
                m1, m2 = modes[i], modes[j]
                d1 = task_pass[cell_name(q, m1, s)]
                d2 = task_pass[cell_name(q, m2, s)]
                common = set(d1.keys()) & set(d2.keys())
                only1 = sum(1 for t in common if d1[t] and not d2[t])
                only2 = sum(1 for t in common if d2[t] and not d1[t])
                p = exact_two_sided_sign_test(only1, only2)
                lines.append(
                    f"  {q}.{s}: {m1} vs {m2} -> only_{m1}={only1}, only_{m2}={only2}, "
                    f"discordant={only1 + only2}, p={p:.6g}"
                )

    return "\n".join(lines) + "\n"


def write_summary_and_done(out_dir, jsonl_path, tasks_jsonl_path):
    summary = build_summary(jsonl_path, tasks_jsonl_path)
    summary_path = out_dir / "k3_think.summary.txt"
    done_path = out_dir / "k3_think.DONE"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary, encoding="utf-8")
    print(summary, end="", flush=True)
    done_path.write_text("done\n", encoding="utf-8")


def run_cell_tasks(base_url, cname, quant, mode, suite, tasks, tasks_jsonl_path):
    t0 = time.monotonic()
    results = []
    fn = run_polyglot_one if suite == "A" else run_humaneval_one
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(fn, base_url, task, mode) for task in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            row = {"cell": cname, **res}
            append_jsonl(tasks_jsonl_path, row)
            results.append(row)
    wall_s = time.monotonic() - t0
    total = len(results)
    passed = sum(1 for r in results if r["pass"])
    first_try = sum(1 for r in results if r["pass"] and r["try"] == 1)
    cut_cnt = sum(1 for r in results if r.get("cut"))
    mean_tok = sum(r["tokens"] for r in results) / total if total else 0.0
    pph = (passed / wall_s * 3600.0) if wall_s > 0 else 0.0
    return {
        "cell": cname,
        "quant": quant,
        "mode": mode,
        "suite": suite,
        "ok": True,
        "passed": passed,
        "total": total,
        "first_try": first_try,
        "mean_tokens": round(mean_tok, 2),
        "wall_s": round(wall_s, 2),
        "passed_per_hr": round(pph, 2),
        "cut": cut_cnt,
        "err": "",
    }


def make_stub_handler(fail_modes=False):
    class StubHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                if fail_modes:
                    self.send_response(500)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
            elif self.path == "/props":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"chat_template": "{% if reasoning_effort == 'low' %}{% endif %}"}).encode()
                )
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if fail_modes:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"internal stub error")
                return
            prompt = body["messages"][0]["content"]
            kwargs = body.get("chat_template_kwargs") or {}
            enable_thinking = kwargs.get("enable_thinking", False)
            effort = body.get("reasoning_effort", "")
            if "CUT_ME" in prompt:
                finish_reason = "length"
                content = "def incomplete():\n"
                rt = 100
            else:
                finish_reason = "stop"
                rt = 0 if not enable_thinking else (20 if effort == "low" else 80)
                if "add_two" in prompt:
                    content = "```python\ndef add_two(a, b):\n    return a + b\n```"
                elif "stub_fail_once" in prompt and "failed pytest" not in prompt:
                    content = "```python\ndef stub_fail_once(x):\n    return x - 1\n```"
                else:
                    content = "```python\ndef stub_fail_once(x):\n    return x + 1\n```"
            resp = {
                "choices": [
                    {
                        "message": {"content": content, "reasoning_content": ""},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "completion_tokens": 50 + rt,
                    "completion_tokens_details": {"reasoning_tokens": rt},
                },
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

    return StubHandler


def run_selftest():
    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp)
        out_dir = tpath / "out"
        jsonl_path = out_dir / "k3_think.jsonl"
        tasks_jsonl_path = out_dir / "k3_tasks.jsonl"

        # 1. Pre-populate skip cell
        pre_cell = {
            "cell": "IQ2_XXS.off.B",
            "quant": "IQ2_XXS",
            "mode": "off",
            "suite": "B",
            "ok": True,
            "passed": 1,
            "total": 1,
            "first_try": 1,
            "mean_tokens": 50.0,
            "wall_s": 0.1,
            "passed_per_hr": 36000.0,
            "cut": 0,
            "err": "",
        }
        append_jsonl(jsonl_path, pre_cell)
        done = load_done_cells(jsonl_path)
        assert "IQ2_XXS.off.B" in done

        # 2. Start stub HTTP server
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_stub_handler())
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            wait_for_server(base_url, None, timeout_s=5)
            info = check_modes(base_url)
            assert "off=0 low=20 on=80" in info

            # 2b. Test /props template inspection
            tmpl_info = inspect_props_template(base_url)
            assert "reasoning_effort" in tmpl_info

            # 3. Test HumanEval+ style task + cut task + pairwise sign test
            append_jsonl(
                tasks_jsonl_path,
                {
                    "cell": "IQ2_XXS.off.B",
                    "task": "HumanEval/0",
                    "pass": False,
                    "try": 1,
                    "tokens": 50,
                    "reasoning_tokens": 0,
                    "seconds": 0.1,
                    "cut": False,
                },
            )
            he_tasks = [
                {
                    "task_id": "HumanEval/0",
                    "prompt": "def add_two(a, b):\n    '''add_two'''\n",
                    "entry_point": "add_two",
                    "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
                    "base_input": [[2, 3]],
                    "plus_input": [[10, -4]],
                    "canonical_solution": "    return a + b\n",
                    "atol": 0,
                },
                {
                    "task_id": "HumanEval/1",
                    "prompt": "def CUT_ME(x):\n    pass\n",
                    "entry_point": "CUT_ME",
                    "test": "",
                },
            ]
            row = run_cell_tasks(
                base_url, "IQ2_XXS.on.B", "IQ2_XXS", "on", "B", he_tasks, tasks_jsonl_path
            )
            assert row["passed"] == 1 and row["total"] == 2 and row["cut"] == 1
            append_jsonl(jsonl_path, row)

            # 4. Test failure path with failing server
            bad_log = tpath / "bad_server.log"
            bad_log.write_text("X" * 500 + "FATAL_ERR_TAIL", encoding="utf-8")
            srv_bad = ThreadingHTTPServer(("127.0.0.1", 0), make_stub_handler(fail_modes=True))
            bad_port = srv_bad.server_address[1]
            threading.Thread(target=srv_bad.serve_forever, daemon=True).start()
            try:
                try:
                    wait_for_server(f"http://127.0.0.1:{bad_port}", None, timeout_s=1)
                    raise AssertionError("expected failure")
                except TimeoutError:
                    fail_row = {
                        "cell": "IQ3_XXS.off.B",
                        "ok": False,
                        "err": tail_text(bad_log, 400),
                    }
                    assert len(fail_row["err"]) == 400
                    assert fail_row["err"].endswith("FATAL_ERR_TAIL")
                    append_jsonl(jsonl_path, fail_row)
            finally:
                srv_bad.shutdown()
                srv_bad.server_close()

            # 5. Test summary, sign test, and DONE marker
            p_val = exact_two_sided_sign_test(6, 0)
            assert abs(p_val - 2.0 / 64.0) < 1e-9
            write_summary_and_done(out_dir, jsonl_path, tasks_jsonl_path)
            assert (out_dir / "k3_think.summary.txt").exists()
            assert (out_dir / "k3_think.DONE").exists()
        finally:
            srv.shutdown()
            srv.server_close()
    print("SELFTEST OK", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description="k3_think benchmark")
    parser.add_argument("--budget-min", type=float, default=150.0)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--ref", type=str, default=LLAMA_DEFAULT_COMMIT)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    if args.list:
        for c in ALL_CELLS:
            print(c)
        return 0

    if args.selftest:
        return run_selftest()

    work_dir, out_dir = get_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "k3_think.jsonl"
    tasks_jsonl_path = out_dir / "k3_tasks.jsonl"

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    selected = [
        (q, m, s) for q, m, s in CELL_SPECS if only_set is None or cell_name(q, m, s) in only_set
    ]
    done_cells = load_done_cells(jsonl_path)
    pending = [(q, m, s) for q, m, s in selected if cell_name(q, m, s) not in done_cells]

    if not pending:
        write_summary_and_done(out_dir, jsonl_path, tasks_jsonl_path)
        return 0

    server_bin = build_llama_cpp(work_dir, args.ref)
    needed_quants = sorted({q for q, _, _ in pending})
    shard1_paths = download_models(work_dir, needed_quants)

    polyglot_tasks = load_polyglot_tasks(work_dir) if any(s == "A" for _, _, s in pending) else []
    he_tasks = load_humaneval_plus_tasks(work_dir) if any(s == "B" for _, _, s in pending) else []

    start_time = time.monotonic()
    budget_s = args.budget_min * 60.0
    mode_checked_quants = set()
    base_url = f"http://127.0.0.1:{args.port}"

    for q, m, s in pending:
        if time.monotonic() - start_time >= budget_s:
            print("Budget reached; stopping before next cell.", flush=True)
            break
        cname = cell_name(q, m, s)
        log_path = out_dir / f"server_{cname}.log"
        baseline_mib = gpu_used_mib() if os.name != "nt" else 0
        proc = None
        log_file = None
        try:
            proc, log_file = start_server(server_bin, shard1_paths[q], args.port, log_path)
            wait_for_server(base_url, proc)
            if q not in mode_checked_quants:
                check_modes(base_url)
                mode_checked_quants.add(q)
            tasks = polyglot_tasks if s == "A" else he_tasks
            row = run_cell_tasks(base_url, cname, q, m, s, tasks, tasks_jsonl_path)
            line = append_jsonl(jsonl_path, row)
            print(f"RESULT {line}", flush=True)
        except Exception as exc:
            err_tail = tail_text(log_path, 400) or str(exc)[-400:]
            fail_row = {
                "cell": cname,
                "quant": q,
                "mode": m,
                "suite": s,
                "ok": False,
                "err": err_tail,
            }
            line = append_jsonl(jsonl_path, fail_row)
            print(f"RESULT {line}", flush=True)
        finally:
            stop_server(proc, log_file, baseline_mib)

    write_summary_and_done(out_dir, jsonl_path, tasks_jsonl_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
