"""Local driver for running colab-llmpoc benchmarks via Kaggle Kernels CLI."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time


SCRIPTS = ("k1_llama", "k2_strata", "k3_think")
DEFAULT_CLI = 'uvx --python 3.13 --from "kaggle>=1.8" --with six kaggle'
DEFAULT_MACHINE = "NvidiaTeslaT4"
TERMINAL_STATUSES = ("COMPLETE", "ERROR", "CANCEL")


def _parse_cli(cli_str: str) -> list[str]:
    parts = shlex.split(cli_str, posix=(os.name != "nt"))
    return [p.strip('"').strip("'") for p in parts]


def _run_cmd(cmd: list[str], capture: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=capture, text=True)


def _scrub(text: str) -> str:
    return re.sub(r"KGAT[A-Za-z0-9_]+", "[scrubbed]", text)


def _make_slug(name: str) -> str:
    raw = f"llmpoc-{name}".lower()
    slug = re.sub(r"[^a-z0-9-]+", "-", raw)
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug or "llmpoc"


def _parse_username(output: str) -> str | None:
    match = re.search(r"^\s*-\s*username:\s*(\S+)", output, re.MULTILINE)
    return match.group(1) if match else None


def _parse_status(output: str) -> str | None:
    match = re.search(r"\b(COMPLETE|ERROR|CANCEL|RUNNING|QUEUED)\b", output.upper())
    if match:
        return match.group(1)
    if re.search(r"\bCANCELLED\b", output.upper()):
        return "CANCEL"
    return None


def _make_main_py(path: Path, script_name: str, script_args: list[str], root: Path | None = None) -> None:
    root = root or Path(__file__).resolve().parent
    args_repr = repr(["python3", "-u", f"/kaggle/working/poc/{script_name}.py", *script_args])
    files_repr = repr(["prompts.json", "loadgen.py", f"{script_name}.py"])
    # Kaggle uploads only code_file (main.py): embed the helper files in it.
    import base64 as _b64
    embedded = {
        f: _b64.b64encode((root / f).read_bytes()).decode("ascii")
        for f in ["prompts.json", "loadgen.py", f"{script_name}.py"]
        if (root / f).exists()
    }
    code = (
        "import os, pathlib, shutil, subprocess\n"
        "os.makedirs('/kaggle/working/poc', exist_ok=True)\n"
        "os.makedirs('/kaggle/working/out', exist_ok=True)\n"
        "os.makedirs('/kaggle/working/work', exist_ok=True)\n"
        "import base64\n"
        f"_files = {embedded!r}\n"
        "for fname, data in _files.items():\n"
        "    (pathlib.Path('/kaggle/working/poc') / fname).write_bytes(base64.b64decode(data))\n"
        "os.environ['POC_OUT'] = '/kaggle/working/out'\n"
        "os.environ['POC_WORK'] = '/kaggle/working/work'\n"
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


def _write_kernel_folder(
    kernel_dir: Path,
    root: Path,
    script_name: str,
    script_args: list[str],
    user: str,
    slug: str,
    machine: str,
) -> None:
    kernel_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("prompts.json", "loadgen.py", f"{script_name}.py"):
        local_f = root / fname
        if not local_f.exists():
            raise FileNotFoundError(f"Missing local file: {local_f}")
        shutil.copy2(local_f, kernel_dir / fname)

    _make_main_py(kernel_dir / "main.py", script_name, script_args, root)

    metadata = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": machine,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def run_driver(
    script_name: str,
    name: str,
    machine: str = DEFAULT_MACHINE,
    cli_str: str | None = None,
    max_min: float = 600.0,
    script_args: list[str] | None = None,
    repo_root: Path | None = None,
    runs_root: Path | None = None,
    poll_interval_s: float = 60.0,
) -> int:
    """Build Kaggle kernel folder, push, poll status, and download outputs."""
    root = repo_root or Path(__file__).resolve().parent
    run_dir = (runs_root or (root / "runs")) / name
    kernel_dir = run_dir / "kernel"
    out_dir = run_dir / "out"
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_cli = cli_str or os.environ.get("KAGGLE_CLI") or DEFAULT_CLI
    cli_cmd = _parse_cli(resolved_cli)
    args_list = list(script_args or [])
    slug = _make_slug(name)

    start_ts = time.monotonic()
    pushed = False
    final_status = "ERROR"
    exit_code = 1
    kernel_id = ""
    log_path = run_dir / "kaggle.log"

    with open(log_path, "w", encoding="utf-8") as logf:

        def _log(msg: str, to_stderr: bool = False) -> None:
            clean = _scrub(msg)
            stream = sys.stderr if to_stderr else sys.stdout
            print(clean, file=stream, flush=True)
            logf.write(clean + "\n")
            logf.flush()

        def _cli_text(res: subprocess.CompletedProcess[str]) -> str:
            parts = [p.strip() for p in (res.stdout or "", res.stderr or "") if p and p.strip()]
            return _scrub("\n".join(parts))

        try:
            cfg_res = _run_cmd([*cli_cmd, "config", "view"])
            cfg_txt = _cli_text(cfg_res)
            if cfg_txt:
                logf.write(cfg_txt + "\n")
                logf.flush()
            if cfg_res.returncode != 0:
                raise RuntimeError(f"kaggle config view failed (rc={cfg_res.returncode}): {cfg_txt}")
            user = _parse_username(cfg_res.stdout or "")
            if not user:
                raise RuntimeError(f"Could not parse username from config view: {cfg_txt}")

            kernel_id = f"{user}/{slug}"
            _write_kernel_folder(kernel_dir, root, script_name, args_list, user, slug, machine)

            push_res = _run_cmd([*cli_cmd, "kernels", "push", "-p", str(kernel_dir), "--accelerator", machine])
            push_txt = _cli_text(push_res)
            if push_txt:
                _log(push_txt)
            if push_res.returncode != 0:
                raise RuntimeError(f"kaggle kernels push failed (rc={push_res.returncode}): {push_txt}")
            pushed = True

            last_status: str | None = None
            while True:
                st_res = _run_cmd([*cli_cmd, "kernels", "status", kernel_id])
                st_txt = _cli_text(st_res)
                if st_txt:
                    logf.write(st_txt + "\n")
                    logf.flush()

                status = _parse_status(st_txt)
                if status and status != last_status:
                    elapsed_min = (time.monotonic() - start_ts) / 60.0
                    _log(f"[{elapsed_min:.1f}m] {kernel_id}: {status}")
                    last_status = status

                if status in TERMINAL_STATUSES:
                    final_status = status
                    break

                elapsed_min = (time.monotonic() - start_ts) / 60.0
                if elapsed_min >= max_min:
                    final_status = "TIMEOUT"
                    _log(f"[{elapsed_min:.1f}m] {kernel_id}: TIMEOUT")
                    break

                remaining_s = max(0.0, (max_min - elapsed_min) * 60.0)
                time.sleep(min(poll_interval_s, remaining_s))

        except Exception as exc:
            _log(f"Driver error: {exc}", to_stderr=True)
            final_status = "ERROR"
        finally:
            if pushed and kernel_id:
                out_dir.mkdir(parents=True, exist_ok=True)
                out_res = _run_cmd([*cli_cmd, "kernels", "output", kernel_id, "-p", str(out_dir)])
                out_txt = _cli_text(out_res)
                if out_txt:
                    _log(out_txt)

            elapsed_min = (time.monotonic() - start_ts) / 60.0
            exit_code = 0 if final_status == "COMPLETE" else 1
            (run_dir / "status.txt").write_text(
                f"{final_status}, {elapsed_min:.2f}\n", encoding="utf-8"
            )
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

        fake_cli = tmp_path / "fake_kaggle.py"
        fake_cli.write_text(
            "import os, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "mode = os.environ.get('FAKE_KAGGLE_MODE', 'ok')\n"
            "state_file = pathlib.Path(os.environ['FAKE_KAGGLE_STATE'])\n"
            "if args[:2] == ['config', 'view']:\n"
            "    print('Configuration values from /root/.config/kaggle')\n"
            "    print('- username: testuser')\n"
            "    print('- path: /tmp')\n"
            "    sys.exit(0)\n"
            "if args[:2] == ['kernels', 'push']:\n"
            "    print('Kernel version 1 successfully pushed. Token KGAT_abc123 should be scrubbed')\n"
            "    sys.exit(0)\n"
            "if args[:2] == ['kernels', 'status']:\n"
            "    count = int(state_file.read_text(encoding='utf-8')) if state_file.exists() else 0\n"
            "    state_file.write_text(str(count + 1), encoding='utf-8')\n"
            "    if mode == 'error':\n"
            "        print('testuser/llmpoc has status \"ERROR\"')\n"
            "    elif count == 0:\n"
            "        print('testuser/llmpoc has status \"RUNNING\"')\n"
            "    else:\n"
            "        print('testuser/llmpoc has status \"COMPLETE\"')\n"
            "    sys.exit(0)\n"
            "if args[:2] == ['kernels', 'output']:\n"
            "    out_dir = pathlib.Path(args[args.index('-p') + 1])\n"
            "    out_dir.mkdir(parents=True, exist_ok=True)\n"
            "    (out_dir / 'k1_llama.jsonl').write_text('{\"ok\":true}\\n', encoding='utf-8')\n"
            "    print('Output files downloaded')\n"
            "    sys.exit(0)\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        cli_str = f"{sys.executable} {fake_cli.as_posix()}"

        # (a), (c), (d): push ok, RUNNING -> COMPLETE, output files appear, exit 0, scrubbing, metadata
        os.environ["FAKE_KAGGLE_MODE"] = "ok"
        os.environ["FAKE_KAGGLE_STATE"] = str(tmp_path / "state_ok.txt")
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            rc_ok = run_driver(
                script_name="k1_llama",
                name="Test_Run_1",
                machine="NvidiaTeslaT4",
                cli_str=cli_str,
                max_min=5.0,
                script_args=["--only", "IQ2_XXS.none"],
                repo_root=repo_root,
                runs_root=runs_root,
                poll_interval_s=0.0,
            )
        finally:
            sys.stdout = old_stdout
        out_ok = buf.getvalue()
        print(out_ok, end="")

        assert rc_ok == 0, rc_ok
        run_ok_dir = runs_root / "Test_Run_1"
        assert (run_ok_dir / "DONE").read_text(encoding="utf-8").strip() == "0"
        assert "COMPLETE" in (run_ok_dir / "status.txt").read_text(encoding="utf-8")
        assert (run_ok_dir / "out" / "k1_llama.jsonl").exists()
        assert "RUNNING" in out_ok and "COMPLETE" in out_ok

        # (c) Scrubbing check
        assert "KGAT_abc123" not in out_ok, out_ok
        assert "[scrubbed]" in out_ok, out_ok
        assert "KGAT_abc123" not in (run_ok_dir / "kaggle.log").read_text(encoding="utf-8")

        # (d) Metadata and main.py checks
        meta = json.loads((run_ok_dir / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8"))
        expected_meta = {
            "id": "testuser/llmpoc-test-run-1",
            "title": "llmpoc-test-run-1",
            "code_file": "main.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        assert meta == expected_meta, meta

        main_py = (run_ok_dir / "kernel" / "main.py").read_text(encoding="utf-8")
        assert "/kaggle/working/poc" in main_py
        assert "/kaggle/working/out" in main_py
        assert "/kaggle/working/work" in main_py
        assert "'--only', 'IQ2_XXS.none'" in main_py

        # (b): status ERROR, output still downloaded, exit 1
        os.environ["FAKE_KAGGLE_MODE"] = "error"
        os.environ["FAKE_KAGGLE_STATE"] = str(tmp_path / "state_err.txt")
        rc_err = run_driver(
            script_name="k1_llama",
            name="Test_Err_1",
            machine="NvidiaTeslaT4",
            cli_str=cli_str,
            max_min=5.0,
            script_args=[],
            repo_root=repo_root,
            runs_root=runs_root,
            poll_interval_s=0.0,
        )
        assert rc_err == 1, rc_err
        run_err_dir = runs_root / "Test_Err_1"
        assert (run_err_dir / "DONE").read_text(encoding="utf-8").strip() == "1"
        assert "ERROR" in (run_err_dir / "status.txt").read_text(encoding="utf-8")
        assert (run_err_dir / "out" / "k1_llama.jsonl").exists()

    print("run_kaggle.py selftest OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Local Kaggle driver for colab-llmpoc")
    ap.add_argument("script", nargs="?", choices=SCRIPTS)
    ap.add_argument("--name", default=None)
    ap.add_argument("--machine", default=DEFAULT_MACHINE)
    ap.add_argument("--cli", default=None)
    ap.add_argument("--max-min", type=float, default=600.0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("script_args", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if not args.script:
        ap.error("script is required unless --selftest is given")

    extra_args = list(args.script_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    name = args.name or f"{args.script}-{time.strftime('%Y%m%d-%H%M%S')}"
    return run_driver(
        script_name=args.script,
        name=name,
        machine=args.machine,
        cli_str=args.cli,
        max_min=args.max_min,
        script_args=extra_args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
