"""Colab benchmark runner for llama.cpp (k1): no draft / MTP / DFlash2."""

from __future__ import annotations

import argparse
import http.server
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import requests

import loadgen

DEFAULT_REF = "b50ae14ff36d3ffaafd098a4782bda202a6d96a0"
MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DRAFT_REPO = "dzannotti/Qwen4-35B-A3B-DFlash2-GGUF"
DRAFT_FILE = "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
SERVER_PORT = 18300

ALL_VARIANTS = [
    "none",
    "mtp1",
    "mtp2",
    "mtp3",
    "df3",
    "df5",
    "df7",
    "df7p40",
    "df7p60",
    "df7p80",
]
DF_VARIANTS = ["df3", "df5", "df7", "df7p40", "df7p60", "df7p80"]
QUANTS = ["IQ2_XXS", "IQ3_XXS", "Q4_K_XL"]
CONCS = [1, 4, 8]


def _dirs() -> tuple[Path, Path]:
    work = Path(os.environ.get("POC_WORK", "/content/work"))
    out = Path(os.environ.get("POC_OUT", "/content/out"))
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    return work, out


def _variant_flags(variant: str, draft_path: Path | None) -> list[str]:
    if variant == "none":
        return []
    if variant.startswith("mtp"):
        k = variant[3:]
        return ["--spec-type", "draft-mtp", "--spec-draft-n-max", k]
    if variant in ("df3", "df5", "df7"):
        k = variant[2:]
        return ["--spec-type", "draft-dflash2", "-md", str(draft_path), "--spec-draft-n-max", k]
    if variant in ("df7p40", "df7p60", "df7p80"):
        p_map = {"df7p40": "0.4", "df7p60": "0.6", "df7p80": "0.8"}
        return [
            "--spec-type",
            "draft-dflash2",
            "-md",
            str(draft_path),
            "--spec-draft-n-max",
            "7",
            "--spec-draft-p-min",
            p_map[variant],
        ]
    raise ValueError(f"Unknown variant: {variant}")


def _nvidia_smi_query(field: str) -> str:
    res = subprocess.run(
        ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip().splitlines()[0].strip()


def _get_vram_used_mib() -> float:
    try:
        return float(_nvidia_smi_query("memory.used"))
    except Exception:
        return 0.0


def _start_blocker(vram_gib: float) -> tuple[subprocess.Popen[str], float]:
    code = (
        "import sys, time, torch\n"
        "torch.cuda.init()\n"
        "_ = torch.empty(1, dtype=torch.uint8, device='cuda')\n"
        "free_b, _ = torch.cuda.mem_get_info(0)\n"
        f"keep_b = int({vram_gib} * (1024 ** 3))\n"
        "alloc_b = max(0, free_b - keep_b)\n"
        "buf = torch.empty(alloc_b, dtype=torch.uint8, device='cuda') if alloc_b > 0 else None\n"
        "print(f'READY {alloc_b / (1024 * 1024):.2f}', flush=True)\n"
        "try:\n"
        "    while True:\n"
        "        time.sleep(1.0)\n"
        "except KeyboardInterrupt:\n"
        "    pass\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if not line.startswith("READY "):
        err = proc.stderr.read() if proc.stderr else ""
        proc.kill()
        raise RuntimeError(f"VRAM blocker failed: {line} {err}")
    blocker_mib = float(line.split()[1])
    return proc, blocker_mib


def _stop_proc_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=5)
        except Exception:
            pass


def _wait_vram_free(baseline_mib: float, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _get_vram_used_mib() <= baseline_mib + 128.0:
            return
        time.sleep(0.5)


def _find_llama_binary(work: Path, backend: str = "cuda") -> Path | None:
    build_dir = "build-vk" if backend == "vulkan" else "build"
    for rel in (
        f"llama.cpp/{build_dir}/bin/llama-server",
        f"llama.cpp/{build_dir}/bin/Release/llama-server",
        f"llama.cpp/{build_dir}/bin/llama-server.exe",
    ):
        p = work / rel
        if p.exists():
            return p
    return None


def _has_nvidia_vulkan_device(text: str) -> bool:
    low = text.lower()
    return "nvidia" in low or "tesla" in low


def _run_vulkaninfo() -> str:
    try:
        res = subprocess.run(
            ["vulkaninfo", "--summary"],
            capture_output=True,
            text=True,
            check=False,
        )
        return (res.stdout or "") + "\n" + (res.stderr or "")
    except FileNotFoundError:
        return ""


def _setup_vulkan(out: Path) -> tuple[bool, str]:
    log_path = out / "k1_vulkan_setup.log"
    is_linux_root = os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() == 0
    log_lines: list[str] = []

    if is_linux_root:
        upd = subprocess.run(["apt-get", "update", "-qq"], capture_output=True, text=True, check=False)
        log_lines.append(f"+ apt-get update -qq (rc={upd.returncode})")
        cmd = ["apt-get", "install", "-y", "-qq", "libvulkan-dev", "glslc", "vulkan-tools", "spirv-headers"]
        log_lines.append(f"+ {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False,
                             env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
        log_lines.append(f"rc={res.returncode}")
        log_lines.append(res.stdout or "")
        if res.stderr:
            log_lines.append(res.stderr)

    vk_out = _run_vulkaninfo()
    log_lines.append("=== vulkaninfo --summary (1) ===")
    log_lines.append(vk_out)

    if not _has_nvidia_vulkan_device(vk_out) and is_linux_root:
        icd_path = Path("/etc/vulkan/icd.d/nvidia_icd.json")
        icd_path.parent.mkdir(parents=True, exist_ok=True)
        icd_path.write_text(
            json.dumps(
                {
                    "file_format_version": "1.0.0",
                    "ICD": {
                        "library_path": "libGLX_nvidia.so.0",
                        "api_version": "1.3.0",
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        log_lines.append(f"wrote {icd_path}")
        vk_out = _run_vulkaninfo()
        log_lines.append("=== vulkaninfo --summary (2) ===")
        log_lines.append(vk_out)

    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    return _has_nvidia_vulkan_device(vk_out), vk_out


def _build_llama(work: Path, out: Path, ref: str, backend: str = "cuda") -> Path:
    existing = _find_llama_binary(work, backend=backend)
    if existing is not None:
        return existing

    repo_dir = work / "llama.cpp"
    build_dir = repo_dir / ("build-vk" if backend == "vulkan" else "build")
    log_path = out / "k1_build.log"

    cmake_cfg = [
        "cmake",
        "-S",
        str(repo_dir),
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_CURL=OFF",
    ]
    if backend == "vulkan":
        cmake_cfg.extend(["-DGGML_VULKAN=ON", "-DGGML_CUDA=OFF"])
    else:
        cap = _nvidia_smi_query("compute_cap").replace(".", "")
        cmake_cfg.extend(["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cap}"])

    cmds = []
    if not repo_dir.exists():
        cmds.append(["git", "clone", "https://github.com/ggml-org/llama.cpp", str(repo_dir)])
    cmds.extend(
        [
            ["git", "-C", str(repo_dir), "fetch", "origin", "pull/33695/head"],
            # The PR was force-pushed (12-07): fetch the pinned commit by SHA.
            ["git", "-C", str(repo_dir), "fetch", "origin", ref],
            ["git", "-C", str(repo_dir), "checkout", ref],
            cmake_cfg,
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "--target",
                "llama-server",
                "-j",
                # Unbounded -j ran out of RAM on the Colab T4 VM (cc1plus killed, 12-07 21:3x).
                "2" if backend == "vulkan" else str(os.cpu_count() or 4),
            ],
        ]
    )

    with open(log_path, "w", encoding="utf-8") as logf:
        for cmd in cmds:
            logf.write(f"+ {' '.join(cmd)}\n")
            logf.flush()
            res = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True)
            if res.returncode != 0:
                logf.flush()
                tail = "".join(open(log_path, encoding="utf-8", errors="replace").readlines()[-40:])
                print(tail, flush=True)
                raise RuntimeError(f"Build command failed ({res.returncode}): {' '.join(cmd)}\n--- build log tail ---\n{tail}")

    binary = _find_llama_binary(work, backend=backend)
    if binary is None:
        raise FileNotFoundError("llama-server binary not found after build")
    return binary


def _download_quant(work: Path, quant: str) -> Path:
    from huggingface_hub import hf_hub_download

    models_dir = work / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    f1 = f"UD-{quant}/Qwen4-35B-A3B-UD-{quant}-00001-of-00002.gguf"
    f2 = f"UD-{quant}/Qwen4-35B-A3B-UD-{quant}-00002-of-00002.gguf"
    p1 = hf_hub_download(repo_id=MODEL_REPO, filename=f1, local_dir=str(models_dir))
    hf_hub_download(repo_id=MODEL_REPO, filename=f2, local_dir=str(models_dir))
    return Path(p1)


def _download_draft(work: Path) -> Path:
    from huggingface_hub import hf_hub_download

    models_dir = work / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download(repo_id=DRAFT_REPO, filename=DRAFT_FILE, local_dir=str(models_dir))
    return Path(p)


def _probe_help(binary: Path) -> str:
    res = subprocess.run([str(binary), "--help"], capture_output=True, text=True)
    return (res.stdout or "") + "\n" + (res.stderr or "")


def _build_base_flags(shard1: Path, help_text: str, port: int) -> tuple[list[str], list[str]]:
    dropped: list[str] = []
    flags = [
        "-m",
        str(shard1),
        "-ngl",
        "99",
        "-np",
        "8",
        "-c",
        "98304",
    ]
    if "-kvu" in help_text:
        flags.append("-kvu")
    else:
        dropped.append("-kvu")

    flags.extend(["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja"])

    if "--reasoning" in help_text:
        flags.extend(["--reasoning", "off"])
    else:
        dropped.append("--reasoning")

    flags.extend(["-ot", "per_layer_token_embd=CPU", "--host", "127.0.0.1", "--port", str(port)])
    return flags, dropped


def _wait_for_health(base_url: str, proc: subprocess.Popen[Any], timeout_s: float = 600.0) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False, f"server exited with code {proc.returncode}"
        try:
            r = requests.get(url, timeout=2.0)
            if r.status_code == 200:
                return True, ""
        except Exception:
            pass
        time.sleep(1.0)
    return False, "health check timed out"


def _warmup(base_url: str, model: str, prompts_data: dict[str, Any], extra: dict[str, Any]) -> None:
    url = f"{base_url}/v1/chat/completions"
    for set_name in ("code", "prose"):
        items = prompts_data.get(set_name, [])
        if not items:
            continue
        body = {
            "model": model,
            "messages": [{"role": "user", "content": items[0]["text"]}],
            "stream": False,
            "temperature": 0,
            "max_tokens": 48,
        }
        body.update(extra)
        r = requests.post(url, json=body, timeout=120.0)
        if r.status_code != 200:
            raise RuntimeError(f"Warmup failed ({set_name}): HTTP {r.status_code}")


def _compute_draft_stats(draft_dict: dict[str, dict[str, int]] | None) -> dict[str, dict[str, float | None]] | None:
    if not draft_dict:
        return None
    out: dict[str, dict[str, float | None]] = {}
    for set_name, vals in draft_dict.items():
        n = vals.get("n", 0)
        acc = vals.get("accepted", 0)
        dn = vals.get("draft_n", 0)
        tps = round(n / (n - acc), 4) if (n > acc and (n - acc) > 0) else None
        acc_rate = round(acc / dn, 4) if dn > 0 else None
        out[set_name] = {"accepted_per_step": tps, "acceptance": acc_rate}
    return out


def _best_df_variant(records: list[dict[str, Any]]) -> str:
    best_name = "df5"
    best_score = -1.0
    for rec in records:
        if not rec.get("ok") or rec.get("quant") != "IQ2_XXS":
            continue
        var = rec.get("variant")
        if var not in DF_VARIANTS:
            continue
        vals: list[float] = []
        conc_map = rec.get("conc", {})
        for c in ("1", "4", "8"):
            sets = conc_map.get(c, {}).get("sets", {})
            for s in ("code", "prose"):
                v = sets.get(s, {}).get("agg_tps", 0.0)
                if v > 0:
                    vals.append(v)
        if len(vals) == 6:
            gmean = math.exp(sum(math.log(x) for x in vals) / 6.0)
            if gmean > best_score:
                best_score = gmean
                best_name = var
    return best_name


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _append_result(jsonl_path: Path, rec: dict[str, Any]) -> None:
    line = json.dumps(rec)
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(f"RESULT {line}", flush=True)


def _format_summary(records: list[dict[str, Any]], backend: str = "cuda") -> str:
    latest: dict[str, dict[str, Any]] = {}
    for rec in records:
        cell = rec.get("cell")
        if cell:
            latest[cell] = rec

    mtp1_gmean: dict[str, float] = {}
    for cell, rec in latest.items():
        if rec.get("ok") and rec.get("variant") == "mtp1":
            vals = []
            for c in ("1", "4", "8"):
                for s in ("code", "prose"):
                    v = rec.get("conc", {}).get(c, {}).get("sets", {}).get(s, {}).get("agg_tps", 0.0)
                    if v > 0:
                        vals.append(v)
            if vals:
                mtp1_gmean[rec["quant"]] = math.exp(sum(math.log(x) for x in vals) / len(vals))

    headers = [
        "cell",
        "ok",
        "c1_code",
        "c1_prose",
        "c4_code",
        "c4_prose",
        "c8_code",
        "c8_prose",
        "tok/step",
        "vram_mib",
        "n_cpu_moe",
        "vs_mtp1",
    ]
    rows: list[list[str]] = [headers]
    for rec in latest.values():
        cell = rec["cell"]
        if not rec.get("ok"):
            rows.append([cell, "FAIL"] + ["-"] * 10)
            continue

        conc_map = rec.get("conc", {})
        tps_vals: list[str] = []
        num_vals: list[float] = []
        for c in ("1", "4", "8"):
            for s in ("code", "prose"):
                v = conc_map.get(c, {}).get("sets", {}).get(s, {}).get("agg_tps", 0.0)
                tps_vals.append(f"{v:.1f}")
                if v > 0:
                    num_vals.append(v)

        # tokens per step from conc=1 code set if available
        ds = conc_map.get("1", {}).get("draft_stats") or {}
        tok_step = ds.get("code", {}).get("accepted_per_step")
        tok_step_s = f"{tok_step:.2f}" if tok_step is not None else "-"

        vram_s = f"{rec.get('vram_peak_mib', 0.0):.0f}"
        moe_s = str(rec.get("n_cpu_moe", 0))

        ratio_s = "-"
        base_g = mtp1_gmean.get(rec.get("quant", ""))
        if base_g and num_vals:
            cell_g = math.exp(sum(math.log(x) for x in num_vals) / len(num_vals))
            ratio_s = f"{cell_g / base_g:.2f}x"

        rows.append([cell, "OK", *tps_vals, tok_step_s, vram_s, moe_s, ratio_s])

    widths = [max(len(r[i]) for r in rows) for i in range(len(headers))]
    lines = [f"backend: {backend}"]
    lines.extend("  ".join(r[i].ljust(widths[i]) for i in range(len(headers))) for r in rows)
    for rec in latest.values():
        if not rec.get("ok") and rec.get("err"):
            err_line = str(rec["err"]).strip().splitlines()[-1][:120]
            lines.append(f"{rec['cell']}: {err_line}")
    return "\n".join(lines) + "\n"


def _write_summary_and_done(out: Path, records: list[dict[str, Any]], backend: str = "cuda") -> None:
    summary = _format_summary(records, backend=backend)
    (out / "k1_llama.summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="", flush=True)
    (out / "k1_llama.DONE").write_text("done\n", encoding="utf-8")


def _run_cell(
    cell: str,
    quant: str,
    variant: str,
    cmd_base: list[str],
    dropped_flags: list[str],
    out: Path,
    prompts_data: dict[str, Any],
    reps: int,
    port: int,
    baseline_mib: float,
    blocker_mib: float,
    idle_mib: float,
    use_gpu: bool,
    backend: str = "cuda",
) -> dict[str, Any]:
    log_dir = out / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cell}.log"
    base_url = f"http://127.0.0.1:{port}"
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
    t_cell = time.monotonic()

    moe_candidates = [0] + list(range(4, 44, 4))
    last_err = ""

    for n_cpu_moe in moe_candidates:
        cmd = list(cmd_base)
        if n_cpu_moe > 0:
            cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])

        peak_mib = [0.0]
        stop_sample = threading.Event()

        def _sampler() -> None:
            while not stop_sample.is_set():
                if use_gpu:
                    used = _get_vram_used_mib()
                    engine_used = max(0.0, used - blocker_mib - idle_mib)
                    if engine_used > peak_mib[0]:
                        peak_mib[0] = engine_used
                stop_sample.wait(0.5)

        sampler_t = threading.Thread(target=_sampler, daemon=True)
        sampler_t.start()
        proc: subprocess.Popen[Any] | None = None

        try:
            with open(log_path, "w", encoding="utf-8") as logf:
                popen_kw: dict[str, Any] = {
                    "stdout": logf,
                    "stderr": subprocess.STDOUT,
                }
                if os.name != "nt":
                    popen_kw["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kw)

                ok_health, health_err = _wait_for_health(base_url, proc, timeout_s=600.0)
                if not ok_health:
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    last_err = (log_text[-400:] if log_text else health_err)[-400:]
                    low = log_text.lower()
                    is_oom = any(
                        tok in low
                        for tok in (
                            "out of memory",
                            "cudamalloc",
                            "failed to allocate",
                            "cuda error",
                            "outofdevicememory",
                            "vk_error_out_of_device_memory",
                        )
                    )
                    if is_oom and n_cpu_moe < 40:
                        continue
                    return {
                        "cell": cell,
                        "quant": quant,
                        "variant": variant,
                        "backend": backend,
                        "ok": False,
                        "err": last_err,
                        "n_cpu_moe": n_cpu_moe,
                        "vram_peak_mib": round(peak_mib[0], 1),
                        "dropped_flags": dropped_flags,
                    }

                if backend == "vulkan":
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    if not _has_nvidia_vulkan_device(log_text):
                        return {
                            "cell": cell,
                            "quant": quant,
                            "variant": variant,
                            "backend": backend,
                            "ok": False,
                            "err": "vulkan: no NVIDIA device",
                            "n_cpu_moe": n_cpu_moe,
                            "vram_peak_mib": round(peak_mib[0], 1),
                            "dropped_flags": dropped_flags,
                        }

                _warmup(base_url, cell, prompts_data, extra)
                conc_results: dict[str, Any] = {}
                for c in CONCS:
                    res = loadgen.run(
                        base=base_url,
                        model=cell,
                        prompts=prompts_data,
                        conc=c,
                        max_tokens=512,
                        reps=reps,
                        extra=extra,
                    )
                    res["draft_stats"] = _compute_draft_stats(res.get("draft"))
                    conc_results[str(c)] = res

            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            feat_lines = [ln for ln in log_text.splitlines() if "feature source" in ln.lower()]
            return {
                "cell": cell,
                "quant": quant,
                "variant": variant,
                "backend": backend,
                "ok": True,
                "n_cpu_moe": n_cpu_moe,
                "vram_peak_mib": round(peak_mib[0], 1),
                "dropped_flags": dropped_flags,
                "feature_source_lines": feat_lines,
                "conc": conc_results,
                "wall_s": round(time.monotonic() - t_cell, 2),
            }
        except Exception as exc:
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            last_err = (log_text[-400:] if log_text else str(exc))[-400:]
            return {
                "cell": cell,
                "quant": quant,
                "variant": variant,
                "backend": backend,
                "ok": False,
                "err": last_err,
                "n_cpu_moe": n_cpu_moe,
                "vram_peak_mib": round(peak_mib[0], 1),
                "dropped_flags": dropped_flags,
            }
        finally:
            stop_sample.set()
            sampler_t.join(timeout=2.0)
            _stop_proc_tree(proc)
            if use_gpu:
                _wait_vram_free(baseline_mib)

    return {
        "cell": cell,
        "quant": quant,
        "variant": variant,
        "backend": backend,
        "ok": False,
        "err": last_err[-400:],
        "n_cpu_moe": 40,
        "vram_peak_mib": 0.0,
        "dropped_flags": dropped_flags,
    }


def _all_planned_cells(best_df: str = "<best_df>") -> list[tuple[str, str, str]]:
    cells: list[tuple[str, str, str]] = []
    for v in ALL_VARIANTS:
        cells.append((f"IQ2_XXS.{v}", "IQ2_XXS", v))
    for q in ("IQ3_XXS", "Q4_K_XL"):
        for v in ("none", "mtp1", best_df):
            cells.append((f"{q}.{v}", q, v))
    return cells


def _selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        work = tmp_path / "work"
        out = tmp_path / "out"
        work.mkdir()
        out.mkdir()
        os.environ["POC_WORK"] = str(work)
        os.environ["POC_OUT"] = str(out)

        # Stub HTTP server simulating llama-server (/health + /v1/chat/completions)
        fail_flag = {"fail": False}

        class StubServer(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    self.send_response(500 if fail_flag["fail"] else 200)
                    self.end_headers()
                    self.wfile.write(b'{"status":"ok"}')
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"choices":[{"message":{"content":"ok"}}]}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"content": "tok1 "}}]},
                    {"choices": [{"delta": {"content": "tok2"}}]},
                    {
                        "choices": [{"delta": {}}],
                        "usage": {"completion_tokens": 10},
                        "timings": {"predicted_n": 10, "draft_n": 8, "draft_n_accepted": 6},
                    },
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        # Write a tiny stub server script that prints a "feature source" log line and runs StubServer
        # Instead, we test _run_cell directly with a tiny python subprocess stub
        stub_script = tmp_path / "stub_llama.py"
        stub_script.write_text(
            "import http.server, json, sys, time\n"
            "if '--help' in sys.argv:\n"
            "    print('usage: llama-server -m -ngl -fa -ctk -ctv --jinja')\n"
            "    sys.exit(0)\n"
            "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
            "fail = '--fail' in sys.argv\n"
            "print('init: feature source = stub_layer', flush=True)\n"
            "if fail:\n"
            "    print('fatal error: ' + 'X' * 500, file=sys.stderr, flush=True)\n"
            "    sys.exit(1)\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
            "    def do_POST(self):\n"
            "        n = int(self.headers.get('Content-Length', 0))\n"
            "        b = json.loads(self.rfile.read(n))\n"
            "        if not b.get('stream'):\n"
            "            self.send_response(200); self.end_headers(); self.wfile.write(b'{}'); return\n"
            "        self.send_response(200); self.send_header('Content-Type','text/event-stream'); self.end_headers()\n"
            "        for c in [{'choices':[{'delta':{'content':'hi'}}]}, {'choices':[{'delta':{}}],'usage':{'completion_tokens':10},'timings':{'predicted_n':10,'draft_n':8,'draft_n_accepted':6}}]:\n"
            "            self.wfile.write(f'data: {json.dumps(c)}\\n\\n'.encode()); self.wfile.flush()\n"
            "        self.wfile.write(b'data: [DONE]\\n\\n'); self.wfile.flush()\n"
            "http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()\n",
            encoding="utf-8",
        )

        # Pick an ephemeral free port
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        # Test help probing & dropped_flags
        help_out = subprocess.run([sys.executable, str(stub_script), "--help"], capture_output=True, text=True).stdout
        flags, dropped = _build_base_flags(tmp_path / "m.gguf", help_out, port)
        assert "-kvu" in dropped and "--reasoning" in dropped, dropped

        jsonl_path = out / "k1_llama.jsonl"
        # Pre-seed skip cell
        _append_result(
            jsonl_path,
            {
                "cell": "IQ2_XXS.none",
                "quant": "IQ2_XXS",
                "variant": "none",
                "ok": True,
                "n_cpu_moe": 0,
                "vram_peak_mib": 100.0,
                "conc": {
                    "1": {"sets": {"code": {"agg_tps": 10.0}, "prose": {"agg_tps": 10.0}}},
                    "4": {"sets": {"code": {"agg_tps": 20.0}, "prose": {"agg_tps": 20.0}}},
                    "8": {"sets": {"code": {"agg_tps": 30.0}, "prose": {"agg_tps": 30.0}}},
                },
            },
        )
        existing = _load_jsonl(jsonl_path)
        done_ok = {r["cell"] for r in existing if r.get("ok")}
        assert "IQ2_XXS.none" in done_ok

        prompts_data = {
            "code": [{"id": "C1", "text": "code"}],
            "prose": [{"id": "P1", "text": "prose"}],
        }

        # Run one passing cell (IQ2_XXS.mtp1)
        rec_ok = _run_cell(
            cell="IQ2_XXS.mtp1",
            quant="IQ2_XXS",
            variant="mtp1",
            cmd_base=[sys.executable, str(stub_script), "--port", str(port)],
            dropped_flags=dropped,
            out=out,
            prompts_data=prompts_data,
            reps=1,
            port=port,
            baseline_mib=0.0,
            blocker_mib=0.0,
            idle_mib=0.0,
            use_gpu=False,
        )
        assert rec_ok["ok"] is True, rec_ok
        assert rec_ok["feature_source_lines"] == ["init: feature source = stub_layer"], rec_ok
        assert rec_ok["conc"]["1"]["draft_stats"]["code"]["accepted_per_step"] == 2.5, rec_ok
        assert rec_ok["conc"]["1"]["draft_stats"]["code"]["acceptance"] == 0.75, rec_ok
        _append_result(jsonl_path, rec_ok)

        # Run one failing cell (IQ2_XXS.df5)
        rec_fail = _run_cell(
            cell="IQ2_XXS.df5",
            quant="IQ2_XXS",
            variant="df5",
            cmd_base=[sys.executable, str(stub_script), "--port", str(port), "--fail"],
            dropped_flags=dropped,
            out=out,
            prompts_data=prompts_data,
            reps=1,
            port=port,
            baseline_mib=0.0,
            blocker_mib=0.0,
            idle_mib=0.0,
            use_gpu=False,
        )
        assert rec_fail["ok"] is False, rec_fail
        assert len(rec_fail["err"]) <= 400 and "XXXX" in rec_fail["err"], rec_fail
        _append_result(jsonl_path, rec_fail)

        all_recs = _load_jsonl(jsonl_path)
        _write_summary_and_done(out, all_recs, backend="cuda")
        assert (out / "k1_llama.summary.txt").exists()
        assert (out / "k1_llama.DONE").exists()
        summary_txt = (out / "k1_llama.summary.txt").read_text(encoding="utf-8")
        assert summary_txt.startswith("backend: cuda\n"), summary_txt
        assert "IQ2_XXS.mtp1" in summary_txt and "FAIL" in summary_txt, summary_txt
        assert rec_ok["backend"] == "cuda" and rec_fail["backend"] == "cuda"

        # Test argument parsing for --backend
        assert _parse_args([]).backend == "cuda"
        assert _parse_args(["--backend", "cuda"]).backend == "cuda"
        assert _parse_args(["--backend", "vulkan"]).backend == "vulkan"

        # Test Vulkan NVIDIA device guard on fake vulkaninfo outputs
        vk_llvmpipe = (
            "Devices:\n========\nGPU0:\n"
            "\tdeviceType = PHYSICAL_DEVICE_TYPE_CPU\n"
            "\tdeviceName = llvmpipe (LLVM 15.0.7, 256 bits)\n"
        )
        vk_l4 = "Devices:\n========\nGPU0:\n\tdeviceName = NVIDIA L4\n"
        vk_t4 = "Devices:\n========\nGPU0:\n\tdeviceName = Tesla T4\n"
        assert _has_nvidia_vulkan_device(vk_llvmpipe) is False
        assert _has_nvidia_vulkan_device(vk_l4) is True
        assert _has_nvidia_vulkan_device(vk_t4) is True

        # Test Vulkan guard inside _run_cell when llama-server logs only llvmpipe
        rec_vk_fail = _run_cell(
            cell="IQ2_XXS.none",
            quant="IQ2_XXS",
            variant="none",
            cmd_base=[sys.executable, str(stub_script), "--port", str(port)],
            dropped_flags=dropped,
            out=out,
            prompts_data=prompts_data,
            reps=1,
            port=port,
            baseline_mib=0.0,
            blocker_mib=0.0,
            idle_mib=0.0,
            use_gpu=False,
            backend="vulkan",
        )
        assert rec_vk_fail["ok"] is False, rec_vk_fail
        assert rec_vk_fail["err"] == "vulkan: no NVIDIA device", rec_vk_fail
        assert rec_vk_fail["backend"] == "vulkan", rec_vk_fail
        vk_summary = _format_summary([rec_vk_fail], backend="vulkan")
        assert vk_summary.startswith("backend: vulkan\n"), vk_summary
        assert "FAIL" in vk_summary and "vulkan: no NVIDIA device" in vk_summary, vk_summary

    print("k1_llama.py selftest OK")
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="k1 llama.cpp benchmark runner")
    ap.add_argument("--budget-min", type=float, default=150.0)
    ap.add_argument("--only", default=None, help="Comma-separated list of cells to run")
    ap.add_argument("--list", action="store_true", help="List cells and exit")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--vram-gib", type=float, default=15.0)
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--prompts", default=str(Path(__file__).with_name("prompts.json")))
    ap.add_argument("--backend", choices=["cuda", "vulkan"], default="cuda")
    return ap.parse_args(argv)


def main() -> int:
    args = _parse_args()

    if args.selftest:
        return _selftest()

    if args.list:
        for cell, _, _ in _all_planned_cells():
            print(cell)
        return 0

    work, out = _dirs()
    jsonl_path = out / "k1_llama.jsonl"
    only_set = set(args.only.split(",")) if args.only else None
    prompts_data = loadgen._load_prompts(args.prompts)

    records = _load_jsonl(jsonl_path)
    done_ok = {r["cell"] for r in records if r.get("ok")}

    if args.backend == "vulkan":
        vk_ok, _ = _setup_vulkan(out)
        if not vk_ok:
            planned = _all_planned_cells()
            if only_set is not None:
                matching = [c for c in planned if c[0] in only_set]
                first_cell, first_quant, first_variant = matching[0] if matching else planned[0]
            else:
                first_cell, first_quant, first_variant = planned[0]
            rec = {
                "cell": first_cell,
                "quant": first_quant,
                "variant": first_variant,
                "backend": args.backend,
                "ok": False,
                "err": "vulkan: no NVIDIA device",
                "n_cpu_moe": 0,
                "vram_peak_mib": 0.0,
                "dropped_flags": [],
            }
            _append_result(jsonl_path, rec)
            records.append(rec)
            _write_summary_and_done(out, records, backend=args.backend)
            return 1

    binary = _build_llama(work, out, args.ref, backend=args.backend)
    help_text = _probe_help(binary)

    idle_mib = _get_vram_used_mib()
    blocker_proc, blocker_mib = _start_blocker(args.vram_gib)
    baseline_mib = _get_vram_used_mib()
    t_start = time.monotonic()
    budget_s = args.budget_min * 60.0
    vulkan_abort = False

    try:
        draft_path: Path | None = None
        quant_shards: dict[str, Path] = {}

        def _ensure_quant(q: str) -> Path:
            if q not in quant_shards:
                quant_shards[q] = _download_quant(work, q)
            return quant_shards[q]

        def _ensure_draft() -> Path:
            nonlocal draft_path
            if draft_path is None:
                draft_path = _download_draft(work)
            return draft_path

        # Phase 1: IQ2_XXS
        for v in ALL_VARIANTS:
            cell = f"IQ2_XXS.{v}"
            if only_set is not None and cell not in only_set:
                continue
            if cell in done_ok:
                continue
            if (time.monotonic() - t_start) >= budget_s:
                break

            shard1 = _ensure_quant("IQ2_XXS")
            dp = _ensure_draft() if v.startswith("df") else None
            base_flags, dropped = _build_base_flags(shard1, help_text, SERVER_PORT)
            cmd_base = [str(binary), *base_flags, *_variant_flags(v, dp)]
            rec = _run_cell(
                cell=cell,
                quant="IQ2_XXS",
                variant=v,
                cmd_base=cmd_base,
                dropped_flags=dropped,
                out=out,
                prompts_data=prompts_data,
                reps=args.reps,
                port=SERVER_PORT,
                baseline_mib=baseline_mib,
                blocker_mib=blocker_mib,
                idle_mib=idle_mib,
                use_gpu=True,
                backend=args.backend,
            )
            _append_result(jsonl_path, rec)
            records.append(rec)
            if args.backend == "vulkan" and rec.get("err") == "vulkan: no NVIDIA device":
                vulkan_abort = True
                break
            if rec.get("ok"):
                done_ok.add(cell)

        # Phase 2: IQ3_XXS and Q4_K_XL
        if not vulkan_abort:
            best_df = _best_df_variant(records)
            for q in ("IQ3_XXS", "Q4_K_XL"):
                if vulkan_abort:
                    break
                variants_q = ["none", "mtp1", best_df]
                # If --only explicitly requests another df variant for this quant, honor it
                if only_set is not None:
                    for ov in DF_VARIANTS:
                        if f"{q}.{ov}" in only_set and ov not in variants_q:
                            variants_q.append(ov)
                for v in variants_q:
                    cell = f"{q}.{v}"
                    if only_set is not None and cell not in only_set:
                        continue
                    if cell in done_ok:
                        continue
                    if (time.monotonic() - t_start) >= budget_s:
                        break

                    shard1 = _ensure_quant(q)
                    dp = _ensure_draft() if v.startswith("df") else None
                    base_flags, dropped = _build_base_flags(shard1, help_text, SERVER_PORT)
                    cmd_base = [str(binary), *base_flags, *_variant_flags(v, dp)]
                    rec = _run_cell(
                        cell=cell,
                        quant=q,
                        variant=v,
                        cmd_base=cmd_base,
                        dropped_flags=dropped,
                        out=out,
                        prompts_data=prompts_data,
                        reps=args.reps,
                        port=SERVER_PORT,
                        baseline_mib=baseline_mib,
                        blocker_mib=blocker_mib,
                        idle_mib=idle_mib,
                        use_gpu=True,
                        backend=args.backend,
                    )
                    _append_result(jsonl_path, rec)
                    records.append(rec)
                    if args.backend == "vulkan" and rec.get("err") == "vulkan: no NVIDIA device":
                        vulkan_abort = True
                        break
                    if rec.get("ok"):
                        done_ok.add(cell)
    finally:
        _stop_proc_tree(blocker_proc)
        _write_summary_and_done(out, records, backend=args.backend)

    return 1 if vulkan_abort else 0


if __name__ == "__main__":
    raise SystemExit(main())
