#!/usr/bin/env python3
"""k9_quant.py: compare KLD and coding quality of Q3/Q4 quants vs UD-IQ2_XXS."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

from k3_think import (
    LLAMA_DEFAULT_COMMIT,
    MODEL_REPO,
    append_jsonl,
    build_llama_cpp,
    cell_name,
    check_modes,
    exact_two_sided_sign_test,
    get_dirs,
    gpu_placement_flags,
    gpu_used_mib,
    load_done_cells,
    load_humaneval_plus_tasks,
    load_polyglot_tasks,
    make_stub_handler,
    run_cell_tasks,
    run_cmd,
    start_server,
    stop_server,
    tail_text,
    wait_for_server,
    wait_vram_free,
)

DEFAULT_PORT = 18303
DEFAULT_KLD_CHUNKS = 80
DEFAULT_K3_TASKS = "/content/poc/k3_tasks.jsonl"
# Base file for 80 chunks at c=512 is ~12 GB (~160 MB/chunk).
BYTES_PER_KLD_CHUNK = int(12.5 * (1024**3) / 80)
PERPLEXITY_LOG_TAIL_CHARS = 32000

ISTA_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
WIKITEXT_DATASET = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"

QUANT_SPECS = {
    "IQ2_XXS": {"repo": MODEL_REPO, "patterns": ["UD-IQ2_XXS", "IQ2_XXS"]},
    "IQ3_XXS": {"repo": MODEL_REPO, "patterns": ["UD-IQ3_XXS", "IQ3_XXS"]},
    "ISTA_IQ3_XXS": {"repo": ISTA_REPO, "patterns": ["IQ3_XXS"]},
    "IQ4_XS": {"repo": MODEL_REPO, "patterns": ["UD-IQ4_XS", "IQ4_XS"]},
    "Q4_K_XL": {"repo": MODEL_REPO, "patterns": ["UD-Q4_K_XL", "Q4_K_XL"]},
    # REAP expert-pruned variants (256 -> 192 routed experts), public community GGUF
    "R192_IQ3_XXS": {"repo": "ivanessalingren/Qwen4-35B-A3B-REAP192-MTP-GGUF", "patterns": ["IQ3_XXS"]},
}

REF_REPO = MODEL_REPO
REF_PATTERNS = ["UD-Q8_K_XL", "UD-Q8_0", "Q8_0"]

KLD_QUANTS = ["IQ2_XXS", "IQ3_XXS", "IQ4_XS", "Q4_K_XL", "ISTA_IQ3_XXS", "R192_IQ3_XXS"]
TASK_QUANTS = ["IQ2_XXS", "IQ4_XS", "Q4_K_XL", "ISTA_IQ3_XXS", "R192_IQ3_XXS"]
SUMMARY_QUANTS = ["IQ2_XXS", "IQ3_XXS", "ISTA_IQ3_XXS", "IQ4_XS", "Q4_K_XL", "R192_IQ3_XXS"]
MODES_ORDER = ["off", "low"]
SUITES_ORDER = ["B", "A"]

K3_HAVE = frozenset({
    "IQ3_XXS.off.A",
    "IQ3_XXS.off.B",
    "IQ3_XXS.low.A",
    "IQ3_XXS.low.B",
    "IQ2_XXS.low.B",
})


def build_cell_specs():
    specs = [{"cell": "REF.kldbase", "kind": "kldbase", "quant": "REF", "mode": None, "suite": None}]
    for q in KLD_QUANTS:
        specs.append({"cell": f"{q}.kld", "kind": "kld", "quant": q, "mode": None, "suite": None})
    for q in TASK_QUANTS:
        for s in SUITES_ORDER:
            for m in MODES_ORDER:
                cname = cell_name(q, m, s)
                if cname not in K3_HAVE:
                    specs.append({"cell": cname, "kind": "task", "quant": q, "mode": m, "suite": s})
    return specs


CELL_SPECS = build_cell_specs()
ALL_CELLS = [c["cell"] for c in CELL_SPECS]

_SHARD_RE = re.compile(r"^(.*)-(\d+)-of-(\d+)\.gguf$", re.IGNORECASE)
_NUM_PAT = r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"


def _select_shard_group(matched, repo_id, pat):
    sharded = {}
    singles = []
    for f in matched:
        m = _SHARD_RE.match(f)
        if m:
            prefix, idx_s, tot_s = m.group(1), int(m.group(2)), int(m.group(3))
            sharded.setdefault((prefix, tot_s), {})[idx_s] = f
        else:
            singles.append(f)

    if sharded:
        best_key = sorted(sharded.keys(), key=lambda k: (len(k[0]), k[0]))[0]
        prefix, total = best_key
        idx_map = sharded[best_key]
        missing = [i for i in range(1, total + 1) if i not in idx_map]
        if missing:
            raise RuntimeError(f"Incomplete shards for {repo_id} ({pat}, {prefix}): missing {missing}")
        return [idx_map[i] for i in range(1, total + 1)]

    if singles:
        return [sorted(singles, key=lambda x: (len(x), x))[0]]
    raise RuntimeError(f"No usable GGUF files for {repo_id} ({pat})")


def resolve_quant_files(repo_id, patterns, files=None):
    """Resolve GGUF file list (ordered from shard 1) for a quant from HF repo files."""
    if files is None:
        from huggingface_hub import list_repo_files

        files = list_repo_files(repo_id=repo_id)

    ggufs = [f for f in files if f.lower().endswith(".gguf") and "mmproj" not in f.lower()]
    for pat in patterns:
        pat_l = pat.lower()
        token_re = re.compile(rf"(?:^|[/_\-.]){re.escape(pat_l)}(?:$|[/_\-.])")
        exact_matches = [
            f for f in ggufs if f"{pat_l}/" in f.lower() or token_re.search(f.lower())
        ]
        matched = exact_matches or [f for f in ggufs if pat_l in f.lower()]
        if matched:
            return pat, _select_shard_group(matched, repo_id, pat)
    raise RuntimeError(f"No GGUF files matching {patterns} in {repo_id}")


def download_quant_files(repo_id, patterns, dest_dir, list_fn=None, download_fn=None):
    """Resolve and download all shards for a quant; return (pattern, local_paths, size_bytes)."""
    if download_fn is None:
        from huggingface_hub import hf_hub_download

        def download_fn(repo_id, filename, local_dir):
            return hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))

    files = list_fn(repo_id) if list_fn is not None else None
    chosen_pat, remote_files = resolve_quant_files(repo_id, patterns, files=files)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_paths = [Path(download_fn(repo_id, rf, dest_dir)) for rf in remote_files]
    size_bytes = sum(p.resolve().stat().st_size for p in local_paths)
    return chosen_pat, local_paths, size_bytes


def cleanup_quant_files(shard_paths, work_dir):
    """Delete downloaded GGUF shards and any symlink targets / HF download metadata."""
    models_dir = work_dir / "models"
    names = {Path(p).name for p in shard_paths}
    for p in shard_paths:
        p = Path(p)
        if p.is_symlink():
            target = p.resolve()
            p.unlink(missing_ok=True)
            if target.exists():
                target.unlink(missing_ok=True)
        else:
            p.unlink(missing_ok=True)
        parent = p.parent
        while parent != models_dir and parent != work_dir and parent.exists():
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

    cache_dir = models_dir / ".cache"
    if cache_dir.exists() and names:
        for f in cache_dir.rglob("*"):
            if f.is_file() and any(n in f.name for n in names):
                f.unlink(missing_ok=True)


def _find_bin(bin_dir, name):
    for cand in (name, f"{name}.exe", f"{name}.cmd", f"{name}.bat"):
        p = bin_dir / cand
        if p.exists():
            return p
    return bin_dir / name


def ensure_llama_binaries(work_dir, ref):
    """Build llama-server (via k3_think) and llama-perplexity from the pinned commit."""
    server_bin = build_llama_cpp(work_dir, ref)
    bin_dir = server_bin.parent
    if not server_bin.exists():
        server_bin = _find_bin(bin_dir, "llama-server")
    perplexity_bin = _find_bin(bin_dir, "llama-perplexity")
    if not perplexity_bin.exists():
        llama_dir = work_dir / "llama.cpp"
        nproc = str(os.cpu_count() or 4)
        run_cmd(
            [
                "cmake",
                "--build",
                "build",
                "--config",
                "Release",
                "--target",
                "llama-perplexity",
                "-j",
                nproc,
            ],
            cwd=llama_dir,
        )
    return server_bin, perplexity_bin


def probe_perplexity_flags(perplexity_bin):
    """Detect supported flash-attn and CPU-MoE fallback flags from llama-perplexity --help."""
    res = subprocess.run(
        [str(perplexity_bin), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    help_text = res.stdout or ""
    fa_flags = []
    if re.search(r"(?:^|\s)-fa(?:\s|,|=|\[|$)", help_text, re.MULTILINE) or "--flash-attn" in help_text:
        if re.search(r"-fa[^\n]*(?:on\|off|\[on|auto)", help_text, re.IGNORECASE):
            fa_flags = ["-fa", "on"]
        else:
            fa_flags = ["-fa"]

    moe_flags = []
    if "--n-cpu-moe" in help_text:
        moe_flags = ["--n-cpu-moe", "24"]
    elif re.search(r"(?:^|\s)-ot(?:\s|,|=|$)", help_text, re.MULTILINE) or "--override-tensor" in help_text:
        moe_flags = ["-ot", "exps=CPU"]
    return fa_flags, moe_flags


def adjust_chunks_for_disk(requested_chunks, free_bytes, bytes_per_chunk=BYTES_PER_KLD_CHUNK):
    """Reduce chunk count when free disk is under 2x the expected ref.kldbase size."""
    expected = requested_chunks * bytes_per_chunk
    if free_bytes >= 2 * expected:
        return requested_chunks, False
    reduced = max(1, int(free_bytes // (2 * bytes_per_chunk)))
    if reduced < requested_chunks:
        return reduced, True
    return requested_chunks, False


def ensure_wikitext_raw(work_dir, list_fn=None, download_fn=None):
    """Download Salesforce/wikitext wikitext-2-raw-v1 test parquet and write wiki.test.raw."""
    out_path = work_dir / "wiki.test.raw"
    if out_path.exists() and out_path.stat().st_size > 10000:
        return out_path

    if list_fn is None:
        from huggingface_hub import list_repo_files

        files = list_repo_files(repo_id=WIKITEXT_DATASET, repo_type="dataset")
    else:
        files = list_fn(WIKITEXT_DATASET)

    if download_fn is None:
        from huggingface_hub import hf_hub_download

        def download_fn(repo_id, filename, local_dir):
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(local_dir),
            )

    parquets = sorted(
        f
        for f in files
        if WIKITEXT_CONFIG.lower() in f.lower()
        and "test" in Path(f).name.lower()
        and f.lower().endswith(".parquet")
    )
    if not parquets:
        raise RuntimeError(f"No test parquet files found for {WIKITEXT_DATASET}/{WIKITEXT_CONFIG}")

    dl_dir = work_dir / "wikitext_dl"
    dl_dir.mkdir(parents=True, exist_ok=True)
    texts = []
    for pq in parquets:
        local_pq = Path(download_fn(WIKITEXT_DATASET, pq, dl_dir))
        try:
            import pyarrow.parquet as pq_mod

            texts.extend(str(x) for x in pq_mod.read_table(local_pq, columns=["text"]).column("text").to_pylist())
        except ImportError:
            import pandas as pd

            texts.extend(str(x) for x in pd.read_parquet(local_pq)["text"].tolist())

    work_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(texts) + "\n", encoding="utf-8")
    shutil.rmtree(dl_dir, ignore_errors=True)
    return out_path


def parse_kld_output(text):
    """Parse llama-perplexity --kl-divergence summary metrics from stdout/stderr."""
    def find_float(pattern):
        m = re.search(pattern, text, re.IGNORECASE)
        return float(m.group(1)) if m else None

    kld_mean = find_float(rf"Mean\s+KLD\s*:\s*{_NUM_PAT}")
    kld_median = find_float(rf"Median\s+KLD\s*:\s*{_NUM_PAT}")
    kld_p99 = find_float(rf"99(?:\.0+)?\s*%\s*KLD\s*:\s*{_NUM_PAT}")
    same_top_pct = find_float(rf"Same\s+top\s+p\s*:\s*{_NUM_PAT}")
    ppl = find_float(rf"Mean\s+PPL\s*\(\s*Q\s*\)\s*:\s*{_NUM_PAT}")
    if ppl is None:
        ppl = find_float(rf"Final\s+estimate\s*:\s*PPL\s*=\s*{_NUM_PAT}")
    ppl_ratio = find_float(rf"(?:Mean\s+)?PPL\s*\(\s*Q\s*\)\s*/\s*PPL\s*\(\s*base\s*\)\s*:\s*{_NUM_PAT}")

    missing = [
        name
        for name, val in (
            ("kld_mean", kld_mean),
            ("kld_median", kld_median),
            ("kld_p99", kld_p99),
            ("same_top_pct", same_top_pct),
            ("ppl", ppl),
        )
        if val is None
    ]
    if missing:
        raise ValueError(f"Missing KLD fields {missing} in perplexity output")

    out = {
        "kld_mean": kld_mean,
        "kld_median": kld_median,
        "kld_p99": kld_p99,
        "same_top_pct": same_top_pct,
        "ppl": ppl,
    }
    if ppl_ratio is not None:
        out["ppl_ratio"] = ppl_ratio
    return out


def _write_log_tail(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text[-PERPLEXITY_LOG_TAIL_CHARS:], encoding="utf-8", errors="replace")


def run_kld_base_cell(
    perplexity_bin,
    work_dir,
    out_dir,
    requested_chunks,
    fa_flags,
    moe_flags,
    list_fn=None,
    download_fn=None,
    wiki_list_fn=None,
    wiki_dl_fn=None,
):
    """Run REF.kldbase: build ref.kldbase logits file and delete reference GGUF immediately."""
    t0 = time.monotonic()
    free_bytes = shutil.disk_usage(work_dir).free
    chunks, reduced = adjust_chunks_for_disk(requested_chunks, free_bytes)
    if reduced:
        expected_gb = requested_chunks * BYTES_PER_KLD_CHUNK / (1024**3)
        print(
            f"Low free disk ({free_bytes / (1024**3):.1f} GB < 2x {expected_gb:.1f} GB); "
            f"reducing KLD chunks from {requested_chunks} to {chunks}",
            flush=True,
        )

    wiki_path = ensure_wikitext_raw(work_dir, list_fn=wiki_list_fn, download_fn=wiki_dl_fn)
    ref_dir = work_dir / "models" / "REF"
    chosen_pat, ref_shards, size_bytes = download_quant_files(
        REF_REPO, REF_PATTERNS, ref_dir, list_fn=list_fn, download_fn=download_fn
    )
    print(f"KLD reference resolved: {chosen_pat} ({len(ref_shards)} file(s), {size_bytes / (1024**3):.2f} GB)", flush=True)

    base_path = work_dir / "ref.kldbase"
    log_path = out_dir / "perplexity_REF.log"
    retried_moe = False
    baseline_mib = gpu_used_mib() if os.name != "nt" else 0
    try:
        base_path.unlink(missing_ok=True)
        cmd = [
            str(perplexity_bin),
            "-m",
            str(ref_shards[0]),
            "-f",
            str(wiki_path),
            "-c",
            "512",
            "--chunks",
            str(chunks),
            "--kl-divergence-base",
            str(base_path),
            *gpu_placement_flags(),
            *fa_flags,
        ]
        res = run_cmd(cmd, check=False)
        out_txt = res.stdout or ""
        if (res.returncode != 0 or not base_path.exists()) and moe_flags:
            retried_moe = True
            print(f"REF.kldbase failed (rc={res.returncode}), retrying with {' '.join(moe_flags)}", flush=True)
            base_path.unlink(missing_ok=True)
            res = run_cmd(cmd + moe_flags, check=False)
            out_txt += "\n--- RETRY ---\n" + (res.stdout or "")

        _write_log_tail(log_path, out_txt)
        if res.returncode != 0 or not base_path.exists():
            raise RuntimeError(f"REF.kldbase failed (rc={res.returncode}): {out_txt[-400:]}")
    finally:
        cleanup_quant_files(ref_shards, work_dir)
        if os.name != "nt":
            wait_vram_free(baseline_mib)

    return {
        "cell": "REF.kldbase",
        "quant": "REF",
        "kind": "kldbase",
        "ok": True,
        "ref_quant": chosen_pat,
        "file_gb": round(size_bytes / (1024**3), 2),
        "chunks": chunks,
        "retried_moe": retried_moe,
        "wall_s": round(time.monotonic() - t0, 2),
        "err": "",
    }


def run_kld_quant_cell(perplexity_bin, quant, shard1_path, file_gb, work_dir, out_dir, chunks, fa_flags):
    """Run <QUANT>.kld against ref.kldbase and parse KLD metrics."""
    base_path = work_dir / "ref.kldbase"
    if not base_path.exists():
        raise RuntimeError(f"Missing base file {base_path}")
    wiki_path = work_dir / "wiki.test.raw"
    if not wiki_path.exists():
        raise RuntimeError(f"Missing wikitext file {wiki_path}")

    t0 = time.monotonic()
    baseline_mib = gpu_used_mib() if os.name != "nt" else 0
    log_path = out_dir / f"perplexity_{quant}.log"
    try:
        cmd = [
            str(perplexity_bin),
            "-m",
            str(shard1_path),
            "-f",
            str(wiki_path),
            "-c",
            "512",
            "--chunks",
            str(chunks),
            "--kl-divergence-base",
            str(base_path),
            "--kl-divergence",
            *gpu_placement_flags(),
            *fa_flags,
        ]
        res = run_cmd(cmd, check=False)
        out_txt = res.stdout or ""
        _write_log_tail(log_path, out_txt)
        if res.returncode != 0:
            raise RuntimeError(f"llama-perplexity exited {res.returncode}: {out_txt[-400:]}")
        parsed = parse_kld_output(out_txt)
    finally:
        if os.name != "nt":
            wait_vram_free(baseline_mib)

    return {
        "cell": f"{quant}.kld",
        "quant": quant,
        "kind": "kld",
        "ok": True,
        "file_gb": file_gb,
        "chunks": chunks,
        **parsed,
        "wall_s": round(time.monotonic() - t0, 2),
        "err": "",
    }


def load_jsonl_records(jsonl_path):
    records = []
    if not jsonl_path.exists():
        return records
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def load_tasks_jsonl(path, allowed_cells=None):
    by_cell = {}
    if path is None or not path.exists():
        return by_cell, 0
    n_rows = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            cname = rec["cell"]
            task_id = rec["task"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        if allowed_cells is not None and cname not in allowed_cells:
            continue
        by_cell.setdefault(cname, {})[task_id] = bool(rec.get("pass"))
        n_rows += 1
    return by_cell, n_rows


def resolve_k3_tasks_path(cli_path):
    if cli_path:
        p = Path(cli_path)
        if p.exists():
            return p
    default_p = Path(DEFAULT_K3_TASKS)
    if default_p.exists():
        return default_p
    local_p = Path(__file__).resolve().parent / "k3_tasks.jsonl"
    if local_p.exists():
        return local_p
    return Path(cli_path) if cli_path else default_p


def build_summary(jsonl_path, tasks_jsonl_path, k3_tasks_path=None, skipped_cells=None):
    records = load_jsonl_records(jsonl_path)
    latest = {}
    for rec in records:
        if "cell" in rec:
            latest[rec["cell"]] = rec

    if k3_tasks_path is not None and k3_tasks_path.exists():
        k3_by_cell, k3_rows = load_tasks_jsonl(k3_tasks_path, allowed_cells=K3_HAVE)
        k3_status = f"k3_tasks: loaded {len(k3_by_cell)} cell(s) ({k3_rows} task rows) from {k3_tasks_path}"
    else:
        k3_by_cell = {}
        k3_status = f"k3_tasks: missing ({k3_tasks_path}); k3 cells omitted"

    k9_by_cell, _ = load_tasks_jsonl(tasks_jsonl_path)
    merged_tasks = dict(k3_by_cell)
    merged_tasks.update(k9_by_cell)

    skipped_map = dict(skipped_cells or {})
    header = (
        f"{'quant':<13} {'GB':<6} {'kld_mean':<9} {'kld_p99':<9} {'same_top%':<9} "
        f"{'ppl':<8} {'off.A':<12} {'off.B':<12} {'low.A':<12} {'low.B':<12} {'pass/hr':<8}"
    )
    lines = [header, "-" * len(header)]

    for q in SUMMARY_QUANTS:
        gb_vals = [
            r["file_gb"]
            for r in records
            if r.get("quant") == q and r.get("file_gb") is not None
        ]
        gb_str = f"{gb_vals[-1]:.2f}" if gb_vals else "-"
        kld_rec = latest.get(f"{q}.kld")
        if kld_rec and kld_rec.get("ok"):
            km = f"{kld_rec['kld_mean']:.5f}"
            kp = f"{kld_rec['kld_p99']:.5f}"
            st = f"{kld_rec['same_top_pct']:.2f}%"
            pp = f"{kld_rec['ppl']:.3f}"
        elif kld_rec and kld_rec.get("ok") is False:
            km = kp = st = pp = "ERR"
        elif f"{q}.kld" in skipped_map:
            km = kp = st = pp = "SKIP"
        else:
            km = kp = st = pp = "-"

        cell_strs = []
        tot_pass = 0
        tot_wall = 0.0
        for ms in ("off.A", "off.B", "low.A", "low.B"):
            cname = f"{q}.{ms}"
            rec = latest.get(cname)
            if rec and rec.get("ok"):
                cell_strs.append(f"{rec.get('passed', 0)}/{rec.get('total', 0)}")
                tot_pass += int(rec.get("passed", 0))
                tot_wall += float(rec.get("wall_s", 0.0))
            elif cname in K3_HAVE and cname in k3_by_cell:
                tmap = k3_by_cell[cname]
                passed_k3 = sum(1 for v in tmap.values() if v)
                cell_strs.append(f"{passed_k3}/{len(tmap)}(k3)")
            elif rec and rec.get("ok") is False:
                cell_strs.append("ERR")
            elif cname in skipped_map:
                cell_strs.append("SKIP")
            elif cname in K3_HAVE:
                cell_strs.append("-(k3)")
            else:
                cell_strs.append("-")

        pph_str = f"{(tot_pass / tot_wall * 3600.0):.1f}" if tot_wall > 0 else "-"
        lines.append(
            f"{q:<13} {gb_str:<6} {km:<9} {kp:<9} {st:<9} {pp:<8} "
            f"{cell_strs[0]:<12} {cell_strs[1]:<12} {cell_strs[2]:<12} {cell_strs[3]:<12} {pph_str:<8}"
        )

    lines.append("")
    ref_rec = latest.get("REF.kldbase")
    if ref_rec:
        if ref_rec.get("ok"):
            lines.append(
                f"REF.kldbase: ok=True ref={ref_rec.get('ref_quant')} chunks={ref_rec.get('chunks')} "
                f"file_gb={ref_rec.get('file_gb')} retried_moe={ref_rec.get('retried_moe')} "
                f"wall_s={ref_rec.get('wall_s')}"
            )
        else:
            lines.append(f"REF.kldbase: ok=False err={ref_rec.get('err', '')}")
    else:
        lines.append("REF.kldbase: not run")
    lines.append(k3_status)

    lines.append("")
    lines.append("Exact two-sided sign tests vs IQ2_XXS:")
    any_sign = False
    for q in SUMMARY_QUANTS:
        if q == "IQ2_XXS":
            continue
        for m in ("off", "low"):
            for s in ("A", "B"):
                base_c = f"IQ2_XXS.{m}.{s}"
                other_c = f"{q}.{m}.{s}"
                if base_c not in merged_tasks or other_c not in merged_tasks:
                    continue
                d_base = merged_tasks[base_c]
                d_other = merged_tasks[other_c]
                common = set(d_base.keys()) & set(d_other.keys())
                if not common:
                    continue
                n_base_only = sum(1 for t in common if d_base[t] and not d_other[t])
                n_other_only = sum(1 for t in common if d_other[t] and not d_base[t])
                p = exact_two_sided_sign_test(n_base_only, n_other_only)
                lines.append(
                    f"  {q} vs IQ2_XXS ({m}.{s}, n={len(common)}): "
                    f"n_base_only={n_base_only}, n_other_only={n_other_only}, p={p:.6g}"
                )
                any_sign = True
    if not any_sign:
        lines.append("  (none)")

    failed_recs = [r for r in records if r.get("ok") is False]
    if failed_recs:
        lines.append("")
        lines.append("Failed cells:")
        for r in failed_recs:
            err = (r.get("err") or "").replace("\n", " ")[:120]
            lines.append(f"  {r.get('cell')}: {err}")

    if skipped_map:
        lines.append("")
        lines.append("Skipped cells:")
        for cname, reason in skipped_map.items():
            lines.append(f"  {cname}: {reason}")

    return "\n".join(lines) + "\n"


def write_summary_and_done(out_dir, jsonl_path, tasks_jsonl_path, k3_tasks_path=None, skipped_cells=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = build_summary(jsonl_path, tasks_jsonl_path, k3_tasks_path=k3_tasks_path, skipped_cells=skipped_cells)
    (out_dir / "k9_quant.summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="", flush=True)
    (out_dir / "k9_quant.DONE").write_text("done\n", encoding="utf-8")


def _record_fail(jsonl_path, spec, err_msg):
    row = {
        "cell": spec["cell"],
        "quant": spec["quant"],
        "kind": spec["kind"],
        "ok": False,
        "err": str(err_msg)[-400:],
    }
    if spec["mode"] is not None:
        row["mode"] = spec["mode"]
    if spec["suite"] is not None:
        row["suite"] = spec["suite"]
    line = append_jsonl(jsonl_path, row)
    print(f"RESULT {line}", flush=True)


def run_selftest():
    # 1. Unit test parse_kld_output on canned llama-perplexity KLD output (with +/- error fields)
    canned_kld = """
====== KL divergence statistics ======
Mean KLD:         0.014523 +/- 0.001234
Maximum KLD:      0.812345
99.0% KLD:        0.154321
95.0% KLD:        0.072100
90.0% KLD:        0.041200
Median KLD:       0.004321
Minimum KLD:      0.000002
Mean PPL(Q):      7.234567 +/- 0.054321
Mean PPL(base):   7.101234 +/- 0.051234
Mean PPL(Q)/PPL(base): 1.018776 +/- 0.002100
Same top p:       93.456% +/- 0.321%
"""
    parsed = parse_kld_output(canned_kld)
    assert abs(parsed["kld_mean"] - 0.014523) < 1e-9
    assert abs(parsed["kld_median"] - 0.004321) < 1e-9
    assert abs(parsed["kld_p99"] - 0.154321) < 1e-9
    assert abs(parsed["same_top_pct"] - 93.456) < 1e-9
    assert abs(parsed["ppl"] - 7.234567) < 1e-9
    assert abs(parsed["ppl_ratio"] - 1.018776) < 1e-9

    canned_kld_alt = "Mean KLD:   0.02 +- 0.001\nMedian KLD: 0.01\n99% KLD:  0.2\nSame top p: 91.5 %\nMean PPL(Q): 8.1 +- 0.2\n"
    parsed_alt = parse_kld_output(canned_kld_alt)
    assert abs(parsed_alt["kld_mean"] - 0.02) < 1e-9
    assert abs(parsed_alt["same_top_pct"] - 91.5) < 1e-9

    # 2. Unit test HF quant resolution (sharded folder, ISTA single file, REF fallback, missing quant)
    fake_unsloth_files = [
        "README.md",
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
        "UD-Q8_0/Qwen4-35B-A3B-UD-Q8_0-00001-of-00002.gguf",
        "UD-Q8_0/Qwen4-35B-A3B-UD-Q8_0-00002-of-00002.gguf",
    ]
    pat_q2, files_q2 = resolve_quant_files(MODEL_REPO, QUANT_SPECS["IQ2_XXS"]["patterns"], files=fake_unsloth_files)
    assert pat_q2 == "UD-IQ2_XXS" and len(files_q2) == 2 and files_q2[0].endswith("00001-of-00002.gguf")

    pat_ref, files_ref = resolve_quant_files(REF_REPO, REF_PATTERNS, files=fake_unsloth_files)
    assert pat_ref == "UD-Q8_0" and len(files_ref) == 2

    pat_ista, files_ista = resolve_quant_files(
        ISTA_REPO, QUANT_SPECS["ISTA_IQ3_XXS"]["patterns"], files=["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf"]
    )
    assert pat_ista == "IQ3_XXS" and files_ista == ["Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf"]

    try:
        resolve_quant_files(MODEL_REPO, QUANT_SPECS["Q4_K_XL"]["patterns"], files=fake_unsloth_files)
        raise AssertionError("Expected RuntimeError for missing quant")
    except RuntimeError:
        pass

    # 3. Unit test disk-chunk reduction
    c_ok, red_ok = adjust_chunks_for_disk(80, 30 * (1024**3))
    assert c_ok == 80 and not red_ok
    c_low, red_low = adjust_chunks_for_disk(80, 10 * (1024**3))
    assert red_low and c_low < 80 and c_low >= 1

    # 4. End-to-end harness test with fake binaries, stub HTTP server, k3 merge, and budget skip
    with tempfile.TemporaryDirectory() as tmp:
        tpath = Path(tmp)
        work_dir = tpath / "work"
        out_dir = tpath / "out"
        bin_dir = work_dir / "llama.cpp" / "build" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)

        fake_perp_py = tpath / "fake_perp.py"
        fake_perp_py.write_text(
            "import pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if '--help' in args:\n"
            "    print('  -fa [on|off|auto]')\n"
            "    print('  --n-cpu-moe N')\n"
            "    sys.exit(0)\n"
            "if '--kl-divergence' not in args:\n"
            "    if '--n-cpu-moe' not in args:\n"
            "        print('CUDA OOM', file=sys.stderr)\n"
            "        sys.exit(1)\n"
            "    base = pathlib.Path(args[args.index('--kl-divergence-base') + 1])\n"
            "    base.write_bytes(b'BASE')\n"
            "    print('saved base')\n"
            "    sys.exit(0)\n"
            "print('Mean KLD: 0.01100 +/- 0.00100')\n"
            "print('Median KLD: 0.00400')\n"
            "print('99.0% KLD: 0.12000')\n"
            "print('Same top p: 94.50%')\n"
            "print('Mean PPL(Q): 7.050 +/- 0.030')\n"
            "sys.exit(0)\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            perp_bin = bin_dir / "llama-perplexity.cmd"
            perp_bin.write_text(f'@echo off\n"{sys.executable}" "{fake_perp_py}" %*\n', encoding="utf-8")
            (bin_dir / "llama-server.cmd").write_text("@echo off\nexit /b 0\n", encoding="utf-8")
        else:
            perp_bin = bin_dir / "llama-perplexity"
            perp_bin.write_text(f"#!/usr/bin/env bash\nexec {sys.executable} {fake_perp_py} \"$@\"\n", encoding="utf-8")
            perp_bin.chmod(0o755)
            srv_bin = bin_dir / "llama-server"
            srv_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            srv_bin.chmod(0o755)

        def fake_list(repo_id):
            if repo_id == MODEL_REPO:
                return fake_unsloth_files
            return []

        def fake_dl(_repo_id, fname, dest_dir):
            p = Path(dest_dir) / Path(fname).name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"0" * 1024)
            return str(p)

        # Pre-seed wiki.test.raw so pyarrow/pandas is not required in minimal env
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "wiki.test.raw").write_text("hello world\n" * 1000, encoding="utf-8")

        fa_flags, moe_flags = probe_perplexity_flags(perp_bin)
        assert fa_flags == ["-fa", "on"] and moe_flags == ["--n-cpu-moe", "24"]

        jsonl_path = out_dir / "k9_quant.jsonl"
        tasks_jsonl_path = out_dir / "k9_tasks.jsonl"

        ref_row = run_kld_base_cell(
            perp_bin, work_dir, out_dir, 4, fa_flags, moe_flags, list_fn=fake_list, download_fn=fake_dl
        )
        assert ref_row["ok"] is True and ref_row["retried_moe"] is True
        assert ref_row["ref_quant"] == "UD-Q8_0"
        assert not (work_dir / "models" / "REF").exists()
        append_jsonl(jsonl_path, ref_row)

        _, q2_shards, q2_bytes = download_quant_files(
            MODEL_REPO, QUANT_SPECS["IQ2_XXS"]["patterns"], work_dir / "models" / "IQ2_XXS",
            list_fn=fake_list, download_fn=fake_dl,
        )
        kld_row = run_kld_quant_cell(
            perp_bin, "IQ2_XXS", q2_shards[0], round(q2_bytes / (1024**3), 2), work_dir, out_dir, 4, fa_flags
        )
        assert kld_row["ok"] is True and abs(kld_row["kld_mean"] - 0.011) < 1e-9
        assert (out_dir / "perplexity_IQ2_XXS.log").exists()
        append_jsonl(jsonl_path, kld_row)
        cleanup_quant_files(q2_shards, work_dir)
        assert not q2_shards[0].exists()

        # Verify skip-on-rerun
        done = load_done_cells(jsonl_path)
        assert "REF.kldbase" in done and "IQ2_XXS.kld" in done

        # Failing quant produces ONE failed cell without crashing
        try:
            download_quant_files(
                MODEL_REPO, QUANT_SPECS["Q4_K_XL"]["patterns"], work_dir / "models" / "Q4_K_XL",
                list_fn=fake_list, download_fn=fake_dl,
            )
            raise AssertionError("expected failure")
        except RuntimeError as exc:
            _record_fail(jsonl_path, {"cell": "Q4_K_XL.kld", "quant": "Q4_K_XL", "kind": "kld", "mode": None, "suite": None}, exc)

        # Stub server for task cell + k3 merge + sign test + missing k3 file handling
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_stub_handler())
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            wait_for_server(base_url, None, timeout_s=5)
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
                }
            ]
            t_row = run_cell_tasks(base_url, "IQ2_XXS.off.B", "IQ2_XXS", "off", "B", he_tasks, tasks_jsonl_path)
            t_row["kind"] = "task"
            t_row["file_gb"] = 0.0
            append_jsonl(jsonl_path, t_row)

            iq4_row = run_cell_tasks(base_url, "IQ4_XS.off.B", "IQ4_XS", "off", "B", he_tasks, tasks_jsonl_path)
            iq4_row["kind"] = "task"
            append_jsonl(jsonl_path, iq4_row)

            # Missing k3_tasks.jsonl should not crash
            write_summary_and_done(
                out_dir, jsonl_path, tasks_jsonl_path,
                k3_tasks_path=tpath / "missing_k3.jsonl",
                skipped_cells={"ISTA_IQ3_XXS.off.B": "budget"},
            )
            sum_missing = (out_dir / "k9_quant.summary.txt").read_text(encoding="utf-8")
            assert "k3_tasks: missing" in sum_missing
            assert "Skipped cells:" in sum_missing and "ISTA_IQ3_XXS.off.B: budget" in sum_missing
            assert (out_dir / "k9_quant.DONE").exists()

            # Present k3_tasks.jsonl merges K3_HAVE cells tagged (k3) and runs sign tests
            k3_path = tpath / "k3_tasks.jsonl"
            append_jsonl(k3_path, {"cell": "IQ3_XXS.off.B", "task": "HumanEval/0", "pass": False, "try": 1, "tokens": 50, "reasoning_tokens": 0, "seconds": 0.1, "cut": False})
            append_jsonl(k3_path, {"cell": "IQ2_XXS.low.B", "task": "HumanEval/0", "pass": True, "try": 1, "tokens": 50, "reasoning_tokens": 0, "seconds": 0.1, "cut": False})
            write_summary_and_done(out_dir, jsonl_path, tasks_jsonl_path, k3_tasks_path=k3_path)
            sum_ok = (out_dir / "k9_quant.summary.txt").read_text(encoding="utf-8")
            assert "0/1(k3)" in sum_ok and "1/1(k3)" in sum_ok
            assert "IQ3_XXS vs IQ2_XXS (off.B, n=1): n_base_only=1, n_other_only=0, p=1" in sum_ok
        finally:
            srv.shutdown()
            srv.server_close()

    print("k9_quant selftest OK", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description="k9_quant quality comparison benchmark")
    parser.add_argument("--budget-min", type=float, default=300.0)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--ref", type=str, default=LLAMA_DEFAULT_COMMIT)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--kld-chunks", type=int, default=DEFAULT_KLD_CHUNKS)
    parser.add_argument("--k3-tasks", type=str, default="")
    args = parser.parse_args()

    if args.list:
        for c in ALL_CELLS:
            print(c)
        return 0

    if args.selftest:
        return run_selftest()

    work_dir, out_dir = get_dirs()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "k9_quant.jsonl"
    tasks_jsonl_path = out_dir / "k9_tasks.jsonl"
    k3_tasks_path = resolve_k3_tasks_path(args.k3_tasks)

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    selected = [s for s in CELL_SPECS if only_set is None or s["cell"] in only_set]
    done_cells = load_done_cells(jsonl_path)

    # Ensure REF.kldbase runs before any <QUANT>.kld if ref.kldbase is missing and wasn't explicitly excluded
    need_kld = any(s["kind"] == "kld" and s["cell"] not in done_cells for s in selected)
    base_file = work_dir / "ref.kldbase"
    if need_kld and not base_file.exists() and not any(s["cell"] == "REF.kldbase" for s in selected):
        selected = [CELL_SPECS[0], *selected]

    pending = [s for s in selected if s["cell"] not in done_cells or (s["cell"] == "REF.kldbase" and need_kld and not base_file.exists())]
    skipped_cells = {}

    if not pending:
        write_summary_and_done(out_dir, jsonl_path, tasks_jsonl_path, k3_tasks_path=k3_tasks_path)
        return 0

    downloaded_quants = {}  # quant -> (shard_paths, file_gb)
    try:
        server_bin, perplexity_bin = ensure_llama_binaries(work_dir, args.ref)
        fa_flags, moe_flags = probe_perplexity_flags(perplexity_bin)

        need_a = any(s["suite"] == "A" for s in pending)
        need_b = any(s["suite"] == "B" for s in pending)
        polyglot_tasks = load_polyglot_tasks(work_dir) if need_a else []
        he_tasks = load_humaneval_plus_tasks(work_dir) if need_b else []

        # Determine chunks from any earlier REF.kldbase record if already done
        kld_chunks = args.kld_chunks
        for rec in load_jsonl_records(jsonl_path):
            if rec.get("cell") == "REF.kldbase" and rec.get("ok") and rec.get("chunks"):
                kld_chunks = min(kld_chunks, int(rec["chunks"]))

        start_time = time.monotonic()
        budget_s = args.budget_min * 60.0
        failed_quants = set()
        mode_checked_quants = set()
        base_url = f"http://127.0.0.1:{args.port}"

        for idx, spec in enumerate(pending):
            cname = spec["cell"]
            q = spec["quant"]
            kind = spec["kind"]

            if time.monotonic() - start_time >= budget_s:
                print("Budget reached; stopping before next cell.", flush=True)
                for rem in pending[idx:]:
                    skipped_cells[rem["cell"]] = "budget"
                break

            if q in failed_quants:
                skipped_cells[cname] = "quant download failed"
                continue

            if kind == "kldbase":
                try:
                    row = run_kld_base_cell(perplexity_bin, work_dir, out_dir, kld_chunks, fa_flags, moe_flags)
                    kld_chunks = row["chunks"]
                    line = append_jsonl(jsonl_path, row)
                    print(f"RESULT {line}", flush=True)
                except Exception as exc:
                    _record_fail(jsonl_path, spec, tail_text(out_dir / "perplexity_REF.log", 400) or str(exc))
                continue

            # Lazy download per quant
            if q not in downloaded_quants:
                # Evict other cached quants if free disk is tight (< 30 GB)
                if shutil.disk_usage(work_dir).free < 30 * (1024**3):
                    for cq, (c_shards, _) in list(downloaded_quants.items()):
                        cleanup_quant_files(c_shards, work_dir)
                        del downloaded_quants[cq]
                try:
                    q_spec = QUANT_SPECS[q]
                    _, shards, size_b = download_quant_files(
                        q_spec["repo"], q_spec["patterns"], work_dir / "models" / q
                    )
                    downloaded_quants[q] = (shards, round(size_b / (1024**3), 2))
                except Exception as exc:
                    failed_quants.add(q)
                    _record_fail(jsonl_path, spec, f"download failed: {exc}")
                    continue

            shards, file_gb = downloaded_quants[q]

            if kind == "kld":
                try:
                    row = run_kld_quant_cell(
                        perplexity_bin, q, shards[0], file_gb, work_dir, out_dir, kld_chunks, fa_flags
                    )
                    line = append_jsonl(jsonl_path, row)
                    print(f"RESULT {line}", flush=True)
                except Exception as exc:
                    _record_fail(jsonl_path, spec, tail_text(out_dir / f"perplexity_{q}.log", 400) or str(exc))
            else:
                mode = spec["mode"]
                suite = spec["suite"]
                log_path = out_dir / f"server_{cname}.log"
                baseline_mib = gpu_used_mib() if os.name != "nt" else 0
                proc = None
                log_file = None
                try:
                    proc, log_file = start_server(server_bin, shards[0], args.port, log_path)
                    wait_for_server(base_url, proc)
                    if q not in mode_checked_quants:
                        check_modes(base_url)
                        mode_checked_quants.add(q)
                    tasks = polyglot_tasks if suite == "A" else he_tasks
                    row = run_cell_tasks(base_url, cname, q, mode, suite, tasks, tasks_jsonl_path)
                    row["kind"] = "task"
                    row["file_gb"] = file_gb
                    line = append_jsonl(jsonl_path, row)
                    print(f"RESULT {line}", flush=True)
                except Exception as exc:
                    _record_fail(jsonl_path, spec, tail_text(log_path, 400) or str(exc))
                finally:
                    stop_server(proc, log_file, baseline_mib)

            # Delete quant GGUF files once all pending cells for this quant are done
            if not any(rem["quant"] == q for rem in pending[idx + 1 :]):
                cleanup_quant_files(shards, work_dir)
                downloaded_quants.pop(q, None)
    finally:
        for shards, _ in downloaded_quants.values():
            cleanup_quant_files(shards, work_dir)
        write_summary_and_done(
            out_dir, jsonl_path, tasks_jsonl_path, k3_tasks_path=k3_tasks_path, skipped_cells=skipped_cells
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
