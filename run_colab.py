"""Local driver for running colab-llmpoc benchmarks via google-colab-cli."""

from __future__ import annotations

import argparse
import getpass
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any


SCRIPTS = ("k1_llama", "k2_strata", "k3_think", "k9_quant", "k12_bed", "k14_judge", "k15_p3", "k13_train")
RETRY_SLEEP_S = 600  # wait between "too many sessions" retries (--wait-new-min)
REFUSED = re.compile(r"allocation refused|too many|precondition failed|service unavailable"
                     r"|internal server error|bad gateway|gateway timeout|timeout after", re.I)  # 5xx: retry too (12-17 02:02 a 500 ended P4)
SERVER_ERR = re.compile(r"internal server error|bad gateway|gateway timeout|timeout after", re.I)
BED_FILES = ("harness_linux.py", "bed.py", "permissions.json", "stub.py", "preflight.py")  # in bed/, uploaded for k12_bed
DEFAULT_XSET = "./xset-jobs"  # X-set jobs (a private local task set, not in this repo): only goes to the VM disk; override with --xset or $XSET_DIR
DEFAULT_TRAIN = "./train-jobs"  # P3 train jobs T*/E* (k15_p3); X-set ids are refused; override with --xset or $TRAIN_DIR
TRAIN_JOB = re.compile(r"[TE]\d+")
CKPT_EVERY_S = 120  # k15_p3: pull the new finished-cell tars (VM /content/out/ckpt) this often
DEFAULT_XGRADE = "./xgrade"  # graded rows of earlier runs (k14_judge); patches sit next to each row's file; override with $XGRADE_DIR
JOB_PARTS = ("job.json", "prompt.md", "verify.py", "src", "hidden")  # per job; ref/ (reference solution) is not uploaded


def _parse_cli(cli_str: str) -> list[str]:
    parts = shlex.split(cli_str, posix=(os.name != "nt"))
    return [p.strip('"').strip("'") for p in parts]


CMD_TIMEOUT_S = 900  # a hung `colab exec` kept an L4 session alive for 6 h (2026-12-16); no CLI call may wait forever


def _run_cmd(cmd: list[str], capture: bool = True, timeout: float | None = CMD_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    """Run a CLI call; a call that passes `timeout` s returns rc 124 (the child is killed), so the caller's finally can stop the session."""
    try:
        return subprocess.run(cmd, capture_output=capture, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timeout after {timeout}s: {' '.join(cmd[:4])}")


def _scrub(text: str) -> str:
    return re.sub(r"colab-runtime-proxy-token=[^\s&\"']+", "colab-runtime-proxy-token=REDACTED", text)


def _gpu_candidates(requested: str, allow_a100: bool, allow_t4: bool = False) -> list[str]:
    req_upper = requested.upper()
    if req_upper == "L4":
        cands = ["L4"]
        if allow_a100:
            cands.append("A100")
        if allow_t4:
            cands.append("T4")
        return cands
    cands = [requested]
    if allow_a100 and req_upper != "A100":
        cands.append("A100")
    return cands


_SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"\bxox[bp]-[0-9A-Za-z-]{10,}"),
    re.compile(r"(?i)(api[_-]?key|secret|token|passw(or)?d)\w*\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']"),
    re.compile(r"[A-Za-z]:[\\/]Users[\\/]|[A-Za-z]:[\\/]llama\b"),
)
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
_SYNTHETIC_DOMAIN = re.compile(
    r"(?:[\w-]+\.)?(?:example\.(?:com|org|net)|x\.io|ok\.net)|[a-z]\.[a-z]{1,2}|[a-z]\.[a-z]\.[a-z]{2}|(?:[a-z]\.)+[a-z]", re.I)


def scan_secrets(root: Path, files: list[Path]) -> list[str]:
    """Hits (file: why) in the files about to be uploaded: keys/tokens, owner path or user name, real-looking emails."""
    owner = {getpass.getuser().lower(), Path.home().name.lower()} - {"", "root", "user"}
    hits: list[str] = []
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        rel = f.relative_to(root).as_posix()
        for pat in _SECRET_PATTERNS:
            m = pat.search(text)
            if m:
                hits.append(f"{rel}: {pat.pattern[:30]} -> {m.group(0)[:12]}...")
        for m in _EMAIL.finditer(text):
            if not re.search(r"\w", m.group(0).split("@")[0]):   # "+@functools.wraps": a diff line with a decorator
                continue
            if not _SYNTHETIC_DOMAIN.fullmatch(m.group(1)):
                hits.append(f"{rel}: email -> {m.group(0)[:6]}...@{m.group(1)}")
        low = text.lower()
        hits.extend(f"{rel}: owner identifier" for o in owner if o in low)
    return hits


def build_jobs_tar(xset: Path, jobs: list[str], dest: Path) -> Path:
    """Secret-scan then tar the needed X-set jobs (no ref/). Raises RuntimeError on a scan hit; nothing is uploaded then."""
    files: list[Path] = []
    for job in jobs:
        jd = xset / job
        if not (jd / "job.json").is_file():
            raise FileNotFoundError(f"X-set job not found: {jd}")
        for part in JOB_PARTS:
            p = jd / part
            files.extend([p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file() and "__pycache__" not in q.parts))
    hits = scan_secrets(xset, files)
    if hits:
        raise RuntimeError("secret scan hit, nothing uploaded: " + "; ".join(hits[:10]))
    with tarfile.open(dest, "w:gz") as tf:
        for f in files:
            tf.add(f, arcname=f.relative_to(xset).as_posix())
    print(f"jobs tar: {len(files)} files, secret scan clean ({', '.join(jobs)})", flush=True)
    return dest


def build_judge_tar(xset: Path, xgrade: Path, dest: Path) -> Path:
    """Stage patches + specs (no ref/, no hidden/), secret-scan them, tar. Raises RuntimeError on a scan hit."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "bed"))
    from judge import pack_inputs
    stage = dest.parent / "judge_in"
    files = pack_inputs(xgrade, xset, stage)
    hits = scan_secrets(stage, files)
    if hits:
        raise RuntimeError("secret scan hit, nothing uploaded: " + "; ".join(hits[:10]))
    with tarfile.open(dest, "w:gz") as tf:
        for f in files:
            tf.add(f, arcname=f.relative_to(stage).as_posix())
    print(f"judge tar: {len(files)} files, secret scan clean", flush=True)
    return dest


def _make_launcher(path: Path, script_name: str, script_args: list[str]) -> None:
    args_repr = repr(["python3", "-u", f"/content/poc/{script_name}.py", *script_args])
    code = (
        "import os, subprocess, sys\n"
        "os.makedirs('/content/out', exist_ok=True)\n"
        "os.makedirs('/content/work', exist_ok=True)\n"
        f"cmd = {args_repr}\n"
        "proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "assert proc.stdout is not None\n"
        "for line in proc.stdout:\n"
        "    print(line, end='', flush=True)\n"
        "rc = proc.wait()\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    )
    path.write_text(code, encoding="utf-8")


def _download_out_files(
    cli_cmd: list[str],
    session: str,
    script_name: str,
    local_out_dir: Path,
) -> None:
    local_out_dir.mkdir(parents=True, exist_ok=True)
    remote_names: list[str] = []

    ls_res = _run_cmd([*cli_cmd, "ls", "-s", session, "/content/out"])
    if ls_res.returncode == 0 and ls_res.stdout:
        for raw in ls_res.stdout.splitlines():
            tok = raw.strip().split()[-1] if raw.strip() else ""
            if tok and not tok.endswith("/"):
                name = Path(tok).name
                if name not in remote_names:
                    remote_names.append(name)

    fallbacks = [
        f"{script_name}.jsonl",
        f"{script_name}.summary.txt",
        f"{script_name}.DONE",
        "k1_build.log",
    ]
    if script_name == "k12_bed":
        fallbacks.extend(["rows.jsonl", "summary.json", "DONE", "preflight.txt", "res.tgz", "server_0.log"])
    if script_name == "k15_p3":
        fallbacks.extend(["rows.jsonl", "summary.json", "DONE", "res.tgz", "server_0.log", "k12_bed.DONE", "k15_error.txt", "k15_p3.DONE"])
    if script_name == "k13_train":
        fallbacks.extend(["train_log.jsonl", "summary.json", "k13_train.DONE", "k13_error.txt", "k13_pip.log", "stages.jsonl",
                          "tensor_check.json", "p4-lora-q8_0.gguf", "p4_adapter.tgz"])
    if script_name == "k14_judge":
        fallbacks.extend(["judge_rows.jsonl", "lora_probe.json", "server.log", "k14_error.txt"])
    if script_name == "k9_quant":
        fallbacks.extend(
            [
                "k9_tasks.jsonl",
                "perplexity_REF.log",
                "perplexity_IQ2_XXS.log",
                "perplexity_IQ3_XXS.log",
                "perplexity_ISTA_IQ3_XXS.log",
                "perplexity_IQ4_XS.log",
                "perplexity_Q4_K_XL.log",
                "perplexity_R192_IQ3_XXS.log",
            ]
        )
    for fallback in fallbacks:
        if fallback not in remote_names:
            remote_names.append(fallback)

    for name in remote_names:
        # never replace a local file with an empty/failed download; rows.jsonl only grows (keep the larger)
        dst, tmp = local_out_dir / name, local_out_dir / (name + ".dl")
        tmp.unlink(missing_ok=True)
        _run_cmd([*cli_cmd, "download", "-s", session, f"/content/out/{name}", str(tmp)])
        if tmp.is_file() and tmp.stat().st_size > 0 and not (
            name == "rows.jsonl" and dst.is_file() and dst.stat().st_size > tmp.stat().st_size
        ):
            os.replace(tmp, dst)
        else:
            tmp.unlink(missing_ok=True)


def _pull_ckpt(cli_cmd: list[str], session: str, out_dir: Path) -> int:
    """k15_p3: fetch the finished-cell tars the VM wrote to /content/out/ckpt, extract the cell dirs into out_dir/res and
    append their rows to out_dir/rows.jsonl. Idempotent; a failed or corrupt download changes nothing. Returns tars pulled."""
    ck = out_dir / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    ls_res = _run_cmd([*cli_cmd, "ls", "-s", session, "/content/out/ckpt"])
    if ls_res.returncode != 0:
        return 0
    n = 0
    for raw in (ls_res.stdout or "").splitlines():
        name = Path(raw.strip().split()[-1]).name if raw.strip() else ""
        if not (name.startswith("ck-") and name.endswith(".tgz")) or (ck / name).exists():
            continue
        part = ck / (name + ".part")
        part.unlink(missing_ok=True)
        _run_cmd([*cli_cmd, "download", "-s", session, f"/content/out/ckpt/{name}", str(part)])
        try:
            with tarfile.open(part) as tf:
                rows = tf.extractfile("rows.part.jsonl").read().decode("utf-8")  # type: ignore[union-attr]
                safe = [m for m in tf.getmembers() if (m.isfile() or m.isdir()) and m.name != "rows.part.jsonl"
                        and not os.path.isabs(m.name) and ".." not in Path(m.name).parts]
                tf.extractall(out_dir, members=safe)
        except Exception as exc:
            print(f"ckpt {name}: unusable ({exc!r}), left for the next pull", flush=True)
            part.unlink(missing_ok=True)
            continue
        with open(out_dir / "rows.jsonl", "a", encoding="utf-8") as f:
            f.write(rows)
        os.replace(part, ck / name)
        n += 1
    return n


def _pull_ckpt13(cli_cmd: list[str], session: str, out_dir: Path) -> int:
    """k13_train: fetch the trainer checkpoints ck-*.tgz the VM ships to /content/out/ckpt into out_dir/ckpt. Idempotent; a
    failed or corrupt download changes nothing. Returns tars pulled."""
    ck = out_dir / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    ls_res = _run_cmd([*cli_cmd, "ls", "-s", session, "/content/out/ckpt"])
    if ls_res.returncode != 0:
        return 0
    n = 0
    for raw in (ls_res.stdout or "").splitlines():
        name = Path(raw.strip().split()[-1]).name if raw.strip() else ""
        if not (name.startswith("ck-") and name.endswith(".tgz")) or (ck / name).exists():
            continue
        part = ck / (name + ".part")
        part.unlink(missing_ok=True)
        _run_cmd([*cli_cmd, "download", "-s", session, f"/content/out/ckpt/{name}", str(part)])
        try:
            with tarfile.open(part) as tf:
                tf.getmembers()
        except Exception as exc:
            print(f"ckpt {name}: unusable ({exc!r}), left for the next pull", flush=True)
            part.unlink(missing_ok=True)
            continue
        os.replace(part, ck / name)
        n += 1
    return n


def _k13_problems(out_dir: Path) -> list[str]:
    """What is missing or broken in the pulled k13_train output; [] = complete. `colab exec` returns 0 even when the script
    was killed, so the local files decide."""
    bad = []
    done = out_dir / "k13_train.DONE"
    rc = done.read_text(encoding="utf-8").strip() if done.is_file() else "missing"
    if rc != "0":
        bad.append(f"k13_train.DONE: {rc}")
    try:
        with tarfile.open(out_dir / "p4_adapter.tgz") as tf:
            tf.getmembers()
    except Exception as exc:
        bad.append(f"p4_adapter.tgz: {exc!r}")
    gguf = out_dir / "p4-lora-q8_0.gguf"
    if not gguf.is_file() or gguf.open("rb").read(4) != b"GGUF":
        bad.append("p4-lora-q8_0.gguf: missing or not a GGUF")
    return bad


def _k13_inputs(script_args: list[str], runs_dir: Path) -> tuple[list[str], list[tuple[Path, str]]]:
    """k13_train: --data FILE is checked (train jobs T*/E* only, secret scan) and uploaded as sft.jsonl; --resume-session S
    uploads the newest local ck-*.tgz of runs/S/out/ckpt as resume_ckpt.tgz (none there: error, never a silent restart)."""
    args, ups = list(script_args), []
    if "--data" in args:
        i = args.index("--data")
        data = Path(args[i + 1])
        jobs = [json.loads(x).get("job") for x in data.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not jobs or (bad := [j for j in jobs if not TRAIN_JOB.fullmatch(str(j))]):
            raise ValueError(f"{data}: needs train records T*/E* only, got {bad[:5] or 'no records'}")
        if hits := scan_secrets(data.parent, [data]):
            raise RuntimeError("secret scan hit, nothing uploaded: " + "; ".join(hits[:10]))
        ups.append((data, "sft.jsonl"))
        args[i + 1] = "/content/poc/sft.jsonl"
    if "--resume-session" in args:
        i = args.index("--resume-session")
        cks = sorted((runs_dir / args[i + 1] / "out" / "ckpt").glob("ck-*.tgz"))
        if not cks:
            raise FileNotFoundError(f"no local checkpoint in runs/{args[i + 1]}/out/ckpt")
        ups.append((cks[-1], "resume_ckpt.tgz"))
        print(f"resume from {cks[-1]}", flush=True)
        args[i:i + 2] = ["--resume-ckpt", "/content/poc/resume_ckpt.tgz"]
    return args, ups


def _resume_rows(runs_dir: Path, names: str, dest: Path) -> int:
    """Rows of earlier local sessions (comma list) whose cell dir (events.jsonl...) is on this PC; the rest run again."""
    lines: dict[str, None] = {}
    for name in names.split(","):
        out = runs_dir / name / "out"
        for f in (out / "rows.jsonl", runs_dir / name / "results.jsonl"):
            for line in (f.read_text(encoding="utf-8").splitlines() if f.is_file() else []):
                try:
                    r = json.loads(line)
                    if (out / "res" / r["variant"] / f"r{r['round']}" / r["job"]).is_dir():
                        lines[line] = None
                except (ValueError, KeyError, TypeError):
                    pass
    dest.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return len(lines)


def _stop_session(cli_cmd: list[str], session: str) -> bool:
    for attempt in range(1, 4):
        res = _run_cmd([*cli_cmd, "stop", "-s", session])
        msg = _scrub((res.stdout or "").strip() or (res.stderr or "").strip())
        if res.returncode == 0:
            print(f"Stop {session} (attempt {attempt}): OK {msg}".strip(), flush=True)
            return True
        print(f"Stop {session} (attempt {attempt}) failed (rc={res.returncode}): {msg}", flush=True)
        time.sleep(1.0)
    print(f"SESSION STILL RUNNING: {session}", flush=True)
    return False


def run_driver(
    script_name: str,
    gpu: str,
    allow_a100: bool,
    session: str,
    cli_str: str,
    script_args: list[str],
    repo_root: Path | None = None,
    runs_root: Path | None = None,
    allow_t4: bool = False,
    wait_new_min: int = 0,
    xset: Path | None = None,
) -> int:
    """Create Colab session, upload files, stream exec, download outputs, and stop session."""
    root = repo_root or Path(__file__).resolve().parent
    run_dir = (runs_root or (root / "runs")) / session
    run_dir.mkdir(parents=True, exist_ok=True)
    cli_cmd = _parse_cli(cli_str)
    exit_code = 1
    session_created = False
    stop_pull = threading.Event()
    puller: threading.Thread | None = None
    if script_name == "k13_train":   # files of an earlier run with this name must not pass as this run's result
        for old in ("k13_train.DONE", "p4_adapter.tgz", "p4-lora-q8_0.gguf"):
            (run_dir / "out" / old).unlink(missing_ok=True)

    try:
        uploads = [(root / f, f) for f in ("prompts.json", "loadgen.py", f"{script_name}.py")]
        if script_name in ("k12_bed", "k15_p3"):
            p3 = script_name == "k15_p3"
            jobs = next((a.split(",") for a, b in zip(script_args[1:], script_args) if b == "--jobs"), [])
            src_dir = xset or Path(os.environ.get("TRAIN_DIR", DEFAULT_TRAIN) if p3 else os.environ.get("XSET_DIR", DEFAULT_XSET))
            if p3 and not jobs:
                jobs = sorted(d.name for d in src_dir.iterdir() if TRAIN_JOB.fullmatch(d.name) and (d / "job.json").is_file())
            if not jobs:
                raise ValueError("k12_bed needs --jobs X2,X4 after --")
            if p3 and (bad := [j for j in jobs if not TRAIN_JOB.fullmatch(j)]):
                raise ValueError(f"k15_p3 takes train jobs T*/E* only, got {','.join(bad)}")
            uploads.append((root / "k1_llama.py", "k1_llama.py"))
            if p3:
                uploads.append((root / "k12_bed.py", "k12_bed.py"))
                if names := next((b for a, b in zip(script_args, script_args[1:]) if a == "--resume-session"), None):
                    n_rows = _resume_rows(run_dir.parent, names, run_dir / "resume_rows.jsonl")
                    print(f"resume from {names}: {n_rows} finished cells with local data", flush=True)
                    uploads.append((run_dir / "resume_rows.jsonl", "resume_rows.jsonl"))
                    i = script_args.index("--resume-session")
                    script_args = script_args[:i] + script_args[i + 2:]
            uploads += [(root / "bed" / f, f) for f in BED_FILES]
            uploads += [(p, p.name) for p in sorted((root / "bed").glob("variants*.json"))]
            # before any session exists: a scan hit aborts with nothing uploaded and no CU spent
            tar = build_jobs_tar(src_dir, jobs, run_dir / "jobs.tgz")
            uploads.append((tar, "jobs.tgz"))

        if script_name == "k13_train":
            script_args, ups = _k13_inputs(script_args, run_dir.parent)
            uploads += ups

        if script_name == "k14_judge":
            uploads += [(root / "k1_llama.py", "k1_llama.py"), (root / "k12_bed.py", "k12_bed.py")]
            uploads += [(root / "bed" / f, f) for f in ("harness_linux.py", "bed.py", "judge.py")]
            tar = build_judge_tar(xset or Path(os.environ.get("XSET_DIR", DEFAULT_XSET)),
                                  Path(os.environ.get("XGRADE_DIR", DEFAULT_XGRADE)).expanduser(), run_dir / "judge_in.tgz")
            uploads.append((tar, "judge_in.tgz"))

        used_gpu: str | None = None
        err_txt = ""
        wait_until = time.monotonic() + 60 * wait_new_min
        while not session_created:
            for cand in _gpu_candidates(gpu, allow_a100, allow_t4):
                res = _run_cmd([*cli_cmd, "new", "-s", session, "--gpu", cand])
                if res.returncode == 0:
                    used_gpu = cand
                    session_created = True
                    print(f"GPU: {used_gpu}", flush=True)
                    break
                err_txt = _scrub((res.stderr or res.stdout or "").strip())
                print(f"GPU {cand} unavailable: {err_txt}", flush=True)
                if SERVER_ERR.search(err_txt):  # the server may have assigned a VM before it failed: release it, never leave it billing
                    _run_cmd([*cli_cmd, "stop", "-s", session], timeout=120)
            if session_created or not REFUSED.search(err_txt) or time.monotonic() + RETRY_SLEEP_S > wait_until:
                break
            print(f"allocation refused; retrying in {RETRY_SLEEP_S}s (up to {wait_new_min} min in total)", flush=True)
            time.sleep(RETRY_SLEEP_S)

        if not session_created:
            raise RuntimeError(f"Failed to allocate session {session}")

        mkdirs_path = run_dir / "mkdirs.py"
        mkdirs_path.write_text(
            "import os\nfor d in ('/content/poc','/content/out','/content/work'):\n"
            "    os.makedirs(d, exist_ok=True)\nprint('mkdirs ok')\n",
            encoding="utf-8",
        )
        for _try in range(3):  # a fresh VM can hang the first exec; 3 tries of 180 s, then the finally stops the session
            mk_res = _run_cmd([*cli_cmd, "exec", "-s", session, "-f", str(mkdirs_path)], timeout=180)
            if mk_res.returncode == 0:
                break
            print(f"mkdirs try {_try + 1} failed: {_scrub(mk_res.stderr or mk_res.stdout or '')[:200]}", flush=True)
        if mk_res.returncode != 0:
            raise RuntimeError(f"mkdirs failed: {_scrub(mk_res.stderr or mk_res.stdout or '')}")

        if script_name == "k9_quant":
            uploads.append((root / "k3_think.py", "k3_think.py"))
        for local_f, fname in uploads:
            if not local_f.exists():
                raise FileNotFoundError(f"Missing local file: {local_f}")
            up_res = _run_cmd([*cli_cmd, "upload", "-s", session, str(local_f), f"/content/poc/{fname}"])
            if up_res.returncode != 0:
                raise RuntimeError(f"Upload failed for {fname}: {_scrub(up_res.stderr or up_res.stdout or '')}")

        if script_name == "k9_quant":
            k3_tasks_local = root / "runs" / "k3c" / "out" / "k3_tasks.jsonl"
            if k3_tasks_local.exists():
                up_res = _run_cmd(
                    [*cli_cmd, "upload", "-s", session, str(k3_tasks_local), "/content/poc/k3_tasks.jsonl"]
                )
                if up_res.returncode != 0:
                    raise RuntimeError(
                        f"Upload failed for k3_tasks.jsonl: {_scrub(up_res.stderr or up_res.stdout or '')}"
                    )

        launcher_path = run_dir / "launcher.py"
        _make_launcher(launcher_path, script_name, script_args)

        exec_log = run_dir / "exec.log"
        results_jsonl = run_dir / "results.jsonl"
        exec_cmd = [*cli_cmd, "exec", "-s", session, "-f", str(launcher_path), "--timeout", "0"]

        def pull_loop() -> None:
            while not stop_pull.wait(CKPT_EVERY_S):
                try:
                    (_pull_ckpt13 if script_name == "k13_train" else _pull_ckpt)(cli_cmd, session, run_dir / "out")
                except Exception as exc:
                    print(f"ckpt pull failed: {exc!r}", flush=True)

        if script_name in ("k15_p3", "k13_train"):
            puller = threading.Thread(target=pull_loop, daemon=True)
            puller.start()
        proc = subprocess.Popen(
            exec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        with open(exec_log, "w", encoding="utf-8") as logf, open(
            results_jsonl, "a", encoding="utf-8"
        ) as resf:
            for line in proc.stdout:
                line = _scrub(line)
                print(line, end="", flush=True)
                logf.write(line)
                logf.flush()
                if line.startswith("RESULT "):
                    resf.write(line[7:])
                    resf.flush()

        exit_code = proc.wait()
    except Exception as exc:
        print(f"Driver error: {_scrub(str(exc))}", file=sys.stderr, flush=True)
        if exit_code == 0:
            exit_code = 1
    finally:
        stop_pull.set()
        if session_created:
            if puller is not None:
                puller.join(timeout=900)   # a pull in flight writes the same .part file as the final pull
            if script_name in ("k15_p3", "k13_train"):
                try:
                    (_pull_ckpt13 if script_name == "k13_train" else _pull_ckpt)(cli_cmd, session, run_dir / "out")
                except Exception as exc:
                    print(f"final ckpt pull failed: {exc!r}", flush=True)
            _download_out_files(cli_cmd, session, script_name, run_dir / "out")
            if script_name == "k13_train":
                problems = _k13_problems(run_dir / "out")
                for _ in range(2):
                    if not problems or problems[0] == "k13_train.DONE: 1":   # 1 = the script itself failed: nothing to retry
                        break
                    _download_out_files(cli_cmd, session, script_name, run_dir / "out")
                    problems = _k13_problems(run_dir / "out")
                if problems:
                    print("k13_train output incomplete: " + "; ".join(problems), flush=True)
                    exit_code = exit_code or 1
            _stop_session(cli_cmd, session)
        (run_dir / "DONE").write_text(f"{exit_code}\n", encoding="utf-8")

    return exit_code


def _selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        repo_root = tmp_path / "repo"
        runs_root = tmp_path / "runs"
        repo_root.mkdir()
        runs_root.mkdir()

        for fname in ("prompts.json", "loadgen.py", "k1_llama.py"):
            (repo_root / fname).write_text("# stub\n", encoding="utf-8")

        fake_cli = tmp_path / "fake_cli.py"
        fake_cli.write_text(
            "import os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "cmd = args[0]\n"
            "mode = os.environ.get('FAKE_CLI_MODE', 'ok')\n"
            "log_calls = os.environ.get('FAKE_CLI_LOG', '')\n"
            "if log_calls:\n"
            "    with open(log_calls, 'a', encoding='utf-8') as f:\n"
            "        f.write(' '.join(args) + '\\n')\n"
            "if cmd == 'new':\n"
            "    gpu = args[args.index('--gpu') + 1]\n"
            "    cnt = os.environ.get('FAKE_CLI_COUNT')\n"
            "    if mode == 'refuse_once' and cnt and not os.path.exists(cnt):\n"
            "        open(cnt, 'w').write('1'); print('Allocation refused (precondition failed).', file=sys.stderr); sys.exit(1)\n"
            "    if gpu == 'L4':\n"
            "        print('L4 busy', file=sys.stderr); sys.exit(1)\n"
            "    print(f'created {gpu}'); sys.exit(0)\n"
            "if cmd == 'upload':\n"
            "    sys.exit(0)\n"
            "if cmd == 'exec':\n"
            "    if '--timeout' not in args:\n"
            "        print('mkdirs ok'); sys.exit(0)\n"
            "    print('starting k1_llama', flush=True)\n"
            "    print('RESULT {\"cell\":\"IQ2_XXS.none\",\"ok\":true}', flush=True)\n"
            "    if mode == 'exec_fail':\n"
            "        print('boom', flush=True); sys.exit(2)\n"
            "    sys.exit(0)\n"
            "if cmd == 'ls':\n"
            "    print('k1_llama.jsonl\\nk1_llama.summary.txt'); sys.exit(0)\n"
            "if cmd == 'download':\n"
            "    local = pathlib.Path(args[-1])\n"
            "    local.parent.mkdir(parents=True, exist_ok=True)\n"
            "    local.write_text('downloaded\\n', encoding='utf-8')\n"
            "    sys.exit(0)\n"
            "if cmd == 'stop':\n"
            "    if mode == 'stop_fail':\n"
            "        print('stop error', file=sys.stderr); sys.exit(1)\n"
            "    print('stopped'); sys.exit(0)\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        cli_str = f"{sys.executable} {fake_cli.as_posix()}"

        # 0. GPU candidate selection (no silent T4 fallback)
        assert _gpu_candidates("L4", False) == ["L4"]
        assert _gpu_candidates("L4", False, allow_t4=True) == ["L4", "T4"]
        assert _gpu_candidates("L4", True) == ["L4", "A100"]
        assert _gpu_candidates("L4", True, allow_t4=True) == ["L4", "A100", "T4"]
        assert _gpu_candidates("T4", False) == ["T4"]
        assert _gpu_candidates("G4", True) == ["G4", "A100"]
        assert _gpu_candidates("G4", False) == ["G4"]
        assert _gpu_candidates("A100", True) == ["A100"]

        # 0b. Allocation failure when L4 is busy and allow_t4 is False
        call_log0 = tmp_path / "calls0.txt"
        os.environ["FAKE_CLI_MODE"] = "ok"
        os.environ["FAKE_CLI_LOG"] = str(call_log0)
        rc0 = run_driver("k1_llama", "L4", False, "sess-not4", cli_str, [], repo_root, runs_root)
        assert rc0 == 1, rc0
        assert (runs_root / "sess-not4" / "DONE").read_text(encoding="utf-8").strip() == "1"
        assert "--gpu T4" not in call_log0.read_text(encoding="utf-8")

        # 1. Success (with L4 -> T4 fallback when allow_t4=True)
        call_log1 = tmp_path / "calls1.txt"
        os.environ["FAKE_CLI_MODE"] = "ok"
        os.environ["FAKE_CLI_LOG"] = str(call_log1)
        rc1 = run_driver(
            "k1_llama", "L4", False, "sess-ok", cli_str, ["--only", "IQ2_XXS.none"], repo_root, runs_root, allow_t4=True
        )
        assert rc1 == 0, rc1
        assert (runs_root / "sess-ok" / "DONE").read_text(encoding="utf-8").strip() == "0"
        assert '{"cell":"IQ2_XXS.none","ok":true}' in (runs_root / "sess-ok" / "results.jsonl").read_text(encoding="utf-8")
        assert (runs_root / "sess-ok" / "out" / "k1_llama.jsonl").exists()
        assert "stop -s sess-ok" in call_log1.read_text(encoding="utf-8")

        # 2. Exec failure
        call_log2 = tmp_path / "calls2.txt"
        os.environ["FAKE_CLI_MODE"] = "exec_fail"
        os.environ["FAKE_CLI_LOG"] = str(call_log2)
        rc2 = run_driver("k1_llama", "L4", False, "sess-fail", cli_str, [], repo_root, runs_root, allow_t4=True)
        assert rc2 == 2, rc2
        assert (runs_root / "sess-fail" / "DONE").read_text(encoding="utf-8").strip() == "2"
        assert "stop -s sess-fail" in call_log2.read_text(encoding="utf-8")

        # 3. Stop failure (retries 3 times and prints SESSION STILL RUNNING)
        call_log3 = tmp_path / "calls3.txt"
        os.environ["FAKE_CLI_MODE"] = "stop_fail"
        os.environ["FAKE_CLI_LOG"] = str(call_log3)
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            rc3 = run_driver("k1_llama", "L4", False, "sess-stopfail", cli_str, [], repo_root, runs_root, allow_t4=True)
        finally:
            sys.stdout = old_stdout
        out_txt = buf.getvalue()
        print(out_txt, end="")
        assert rc3 == 0, rc3
        assert "SESSION STILL RUNNING: sess-stopfail" in out_txt, out_txt
        stop_calls = [ln for ln in call_log3.read_text(encoding="utf-8").splitlines() if ln.startswith("stop ")]
        assert len(stop_calls) == 3, stop_calls
        assert (runs_root / "sess-stopfail" / "DONE").read_text(encoding="utf-8").strip() == "0"

        scrubbed = _scrub("https://x.test/?colab-runtime-proxy-token=secret123&foo=1")
        assert "secret123" not in scrubbed and "colab-runtime-proxy-token=REDACTED" in scrubbed, scrubbed

        # 4. k9_quant upload & G4->A100 fallback (skip missing k3_tasks silently, upload when present)
        assert "k9_quant" in SCRIPTS
        for fname in ("k3_think.py", "k9_quant.py"):
            (repo_root / fname).write_text("# stub\n", encoding="utf-8")
        call_log4 = tmp_path / "calls4.txt"
        os.environ["FAKE_CLI_MODE"] = "ok"
        os.environ["FAKE_CLI_LOG"] = str(call_log4)
        rc4 = run_driver("k9_quant", "G4", True, "sess-k9-no-k3", cli_str, [], repo_root, runs_root)
        assert rc4 == 0, rc4
        log4 = call_log4.read_text(encoding="utf-8")
        assert "/content/poc/k3_think.py" in log4
        assert "/content/poc/k3_tasks.jsonl" not in log4
        assert (runs_root / "sess-k9-no-k3" / "out" / "k9_tasks.jsonl").exists()

        k3_tasks_stub = repo_root / "runs" / "k3c" / "out" / "k3_tasks.jsonl"
        k3_tasks_stub.parent.mkdir(parents=True, exist_ok=True)
        k3_tasks_stub.write_text('{"cell":"IQ2_XXS.low.B","task":"HumanEval/0","pass":true}\n', encoding="utf-8")
        call_log5 = tmp_path / "calls5.txt"
        os.environ["FAKE_CLI_LOG"] = str(call_log5)
        rc5 = run_driver("k9_quant", "G4", True, "sess-k9-with-k3", cli_str, [], repo_root, runs_root)
        assert rc5 == 0, rc5
        assert "/content/poc/k3_tasks.jsonl" in call_log5.read_text(encoding="utf-8")

        # 5. k12_bed: secret scan aborts before any session; clean jobs upload bed files + jobs.tgz; refusal retry
        xset = tmp_path / "xset"
        (xset / "X1" / "src").mkdir(parents=True)
        (xset / "X1" / "ref").mkdir()
        (xset / "X1" / "job.json").write_text("{}", encoding="utf-8")
        (xset / "X1" / "src" / "a.py").write_text("mail = 'a@example.com'\nTOKEN_RE = 'x'\n", encoding="utf-8")
        (xset / "X1" / "ref" / "s.py").write_text("key = 'AKIAABCDEFGHIJKLMNOP'\n", encoding="utf-8")  # ref/ is not scanned or sent
        (repo_root / "bed").mkdir()
        for fname in (*BED_FILES, "variants_smoke.json", "k12_bed.py", "k1_llama.py"):
            (repo_root / ("bed/" + fname if fname in (*BED_FILES, "variants_smoke.json") else fname)).write_text("# stub\n", encoding="utf-8")
        sa = ["--variants", "/content/poc/variants_smoke.json", "--jobs", "X1", "--rounds", "1"]
        call_log6 = tmp_path / "calls6.txt"
        os.environ["FAKE_CLI_MODE"] = "refuse_once"
        os.environ["FAKE_CLI_LOG"] = str(call_log6)
        os.environ["FAKE_CLI_COUNT"] = str(tmp_path / "count6")
        global RETRY_SLEEP_S
        old_sleep, RETRY_SLEEP_S = RETRY_SLEEP_S, 0
        try:
            rc6 = run_driver("k12_bed", "G4", False, "sess-k12", cli_str, sa, repo_root, runs_root, wait_new_min=1, xset=xset)
        finally:
            RETRY_SLEEP_S = old_sleep
        assert rc6 == 0, rc6
        log6 = call_log6.read_text(encoding="utf-8")
        assert log6.count("new -s sess-k12") == 2, log6
        for need in ("/content/poc/jobs.tgz", "/content/poc/bed.py", "/content/poc/harness_linux.py", "/content/poc/variants_smoke.json"):
            assert need in log6, need
        with tarfile.open(runs_root / "sess-k12" / "jobs.tgz") as tf:
            assert sorted(tf.getnames()) == ["X1/job.json", "X1/src/a.py"], tf.getnames()
        (xset / "X1" / "src" / "a.py").write_text("hf = 'hf_" + "a" * 30 + "'\n", encoding="utf-8")
        call_log7 = tmp_path / "calls7.txt"
        os.environ["FAKE_CLI_MODE"] = "ok"
        os.environ["FAKE_CLI_LOG"] = str(call_log7)
        rc7 = run_driver("k12_bed", "G4", False, "sess-k12-secret", cli_str, sa, repo_root, runs_root, xset=xset)
        assert rc7 == 1, rc7
        assert not call_log7.exists() or "new -s" not in call_log7.read_text(encoding="utf-8")
        assert not (runs_root / "sess-k12-secret" / "jobs.tgz").exists()

        # 8. k15_p3: X-set ids refused before any session; train jobs upload k12_bed.py + the resume rows (only cells with local data); --resume-session is not forwarded
        (xset / "X1" / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
        (xset / "T001").mkdir()
        (xset / "T001" / "job.json").write_text("{}", encoding="utf-8")
        (repo_root / "k15_p3.py").write_text("# stub\n", encoding="utf-8")
        old_out = runs_root / "sess-old" / "out"   # a killed earlier session: one cell with its dir on the PC, one without
        (old_out / "res" / "O" / "r1" / "T001").mkdir(parents=True)
        have = json.dumps({"job": "T001", "variant": "O", "round": 1})
        lost = json.dumps({"job": "T002", "variant": "O", "round": 1})
        (runs_root / "sess-old" / "results.jsonl").write_text(have + "\n" + lost + "\n", encoding="utf-8")
        call_log8 = tmp_path / "calls8.txt"
        os.environ["FAKE_CLI_LOG"] = str(call_log8)
        rc8 = run_driver("k15_p3", "G4", False, "sess-p3-x", cli_str, ["--jobs", "X1"], repo_root, runs_root, xset=xset)
        assert rc8 == 1 and not call_log8.exists(), rc8
        rc9 = run_driver("k15_p3", "G4", False, "sess-p3", cli_str, ["--k", "2", "--resume-session", "sess-old"], repo_root, runs_root, xset=xset)
        assert rc9 == 0, rc9
        log9 = call_log8.read_text(encoding="utf-8")
        for need in ("/content/poc/jobs.tgz", "/content/poc/k12_bed.py", "/content/poc/resume_rows.jsonl", "/content/poc/k15_p3.py"):
            assert need in log9, need
        assert "--resume-session" not in (runs_root / "sess-p3" / "launcher.py").read_text(encoding="utf-8")
        assert (runs_root / "sess-p3" / "resume_rows.jsonl").read_text(encoding="utf-8") == have + "\n"   # resume only what has local data
        with tarfile.open(runs_root / "sess-p3" / "jobs.tgz") as tf:
            assert sorted(tf.getnames()) == ["T001/job.json"], tf.getnames()

    print("run_colab.py selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local Colab driver for colab-llmpoc")
    ap.add_argument("script", nargs="?", choices=SCRIPTS)
    ap.add_argument("--gpu", default="L4")
    ap.add_argument("--allow-a100", action="store_true")
    ap.add_argument("--allow-t4", action="store_true")
    ap.add_argument("--session", default=None)
    ap.add_argument("--cli", default="colab")
    ap.add_argument("--wait-new-min", type=int, default=0, help="retry 'too many sessions' every 10 min for up to N min")
    ap.add_argument("--xset", default=None, help="jobs dir (k12_bed: X-set, default $XSET_DIR; k15_p3: train jobs, default $TRAIN_DIR)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("script_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if not args.script:
        ap.error("script is required unless --selftest is given")

    extra_args = list(args.script_args)
    # REMAINDER after the positional script also swallows driver options (--gpu, --session, ...).
    # Driver options before "--" are parsed again; only the part after "--" goes to the script.
    if "--" in extra_args:
        cut = extra_args.index("--")
        pre, extra_args = extra_args[:cut], extra_args[cut + 1:]
        if pre:
            args = ap.parse_args([*pre, args.script])
    elif any(a in ("--gpu", "--session", "--wait-new-min", "--xset", "--allow-a100", "--allow-t4", "--cli") for a in extra_args):
        ap.error("put driver options before the script name, or end them with --")

    session = args.session or f"{args.script}-{time.strftime('%Y%m%d-%H%M%S')}"
    return run_driver(
        script_name=args.script,
        gpu=args.gpu,
        allow_a100=args.allow_a100,
        session=session,
        cli_str=args.cli,
        script_args=extra_args,
        allow_t4=args.allow_t4,
        wait_new_min=args.wait_new_min,
        xset=Path(args.xset) if args.xset else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
