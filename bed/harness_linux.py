"""Run a local OpenCode job in a disposable worktree (Linux / Colab port of a private local Windows harness).

Diff to that Windows harness (not included in this repo) (prompts, step caps, review-mode env vars, opencode config,
event parsing, result json fields and permissions are unchanged):
  - SCRATCH_ROOT = $BED_SCRATCH or /content/scratch; LLAMA_ROOT and the write audit are removed
    (the Colab VM is disposable; result fields escapes / approvals_appended* stay [] / 0).
  - removed: lq queue / server / heartbeat (load_lq, with_heartbeat), approvals.jsonl reading, audit_writes,
    always_written, the win32-only guards. The llama-server is started by bed.py; --endpoint is required.
  - kill_tree: killpg of the process group (children start with start_new_session=True) instead of taskkill.
  - bash_command: plain `bash -c`. The agent job runs as the VM user with the scrubbed child_env (HOME and
    XDG dirs inside the scratch dir); no Windows isolation.
  - the agent log defaults to <scratch>/agent.jsonl; bakeoff takes --endpoint.
"""

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
SCRATCH_ROOT = os.environ.get('BED_SCRATCH') or '/content/scratch'
COPY_IGNORE = {'.git', '__pycache__'}
SCRIPT_SUFFIXES = {'.py', '.js', '.mjs', '.sh'}
RISKY = re.compile(
    r'\b(?:ctypes|subprocess|os\.system|socket|urllib|requests|shutil\.rmtree|'
    r'child_process|fs\.rm)\b|\b(?:eval|exec)\s*\(|[A-Za-z]:[\\/]|\.\./'
)


MAX_STEPS = 40   # model steps per job; about 2x the p90 of the bake-off (set after variant e)


SHELL_RULES = (
    'Shell rules for this task:\n'
    '- Commands run under an allowlist. A denied command does not run. '
    'Use an allowed form; do not try variants of a denied command.\n'
    '- Tests: pytest -q <path>, or python -m pytest -q <path>. '
    'Scripts: python <file>.py [args]; no python flags and no quotes '
    'in python commands; read file parts with the read tool, head, tail or grep -n. '
    'For Node: node <file>.js, node --test.\n'
    '- Helpers: ls, cat, head, tail, grep, rg, find, wc, diff, sort, uniq, cut, tr, '
    'git status, git diff, git log, git show, git ls-files.\n'
    '- Not allowed: absolute paths, .., ~, $, backticks, inline code (-c, -e), '
    'bash, sh, cmd, powershell, network tools, package installs.\n'
    '- Write paths without a leading ./ and without one-letter directory names; '
    'one command per line, no heredocs or backslash line continuation; use the grep tool for regex with {m,n}.\n'
    '- Edit files with the edit tool. Stay in the current directory.\n\n'
)


class Unavailable(Exception):
    pass


def build_permissions():
    policy = json.loads((HERE / 'permissions.json').read_text(encoding='utf-8'))

    def rule(action, resource, effect):
        return {'action': action, 'resource': resource, 'effect': effect}

    rules = [rule('*', '*', 'deny')]
    rules.extend(rule(action, '*', 'allow') for action in policy['file_allow'])
    rules.append(rule('external_directory', '*', 'deny'))
    for pattern in policy['shell_allow']:
        rules.append(rule('shell', pattern, 'allow'))
        # Whole-value globs with a trailing space don't match the bare forms.
        if pattern in ('git status *', 'git diff *'):
            rules.append(rule('shell', pattern[:-2], 'allow'))
    # OpenCode uses the LAST matching rule. Block leading Python flags, quotes and doubled spaces.
    rules.append(rule('shell', 'python -*', 'deny'))
    rules.extend(rule('shell', pattern, 'deny') for pattern in ('python -I -*', 'python *  *', 'python *"*', "python *'*"))
    # Deny -m (including attached forms) at any position, then re-allow pytest before the generic denies.
    rules.extend(rule('shell', f'python {pre}{flag}*', 'deny') for pre in ('', '* ') for flag in ('-m', '-?m', '-??m'))
    rules.append(rule('shell', 'python -m pytest *', 'allow'))
    rules.extend(rule('shell', pattern, 'deny') for pattern in policy['shell_deny'])
    return rules


def build_config(endpoint):
    extra = json.loads(os.environ.get('LOCAL_AGENT_OPTS') or '{}')
    if not isinstance(extra, dict):
        raise ValueError('LOCAL_AGENT_OPTS must be a JSON object')
    kwargs = extra.pop('chat_template_kwargs', None)
    if kwargs is not None and not isinstance(kwargs, dict):
        raise ValueError('LOCAL_AGENT_OPTS chat_template_kwargs must be a JSON object')
    template = {'enable_thinking': False, **(kwargs or {})}
    url = urlsplit(endpoint)
    if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', '::1', 'localhost')
            or url.username is not None or url.query or url.fragment
            or url.path.rstrip('/') not in ('', '/v1') or not url.port):
        raise ValueError('expected a loopback HTTP endpoint with a port')
    limit = {'context': int(os.environ.get('LOCAL_AGENT_CTX') or 32768), 'output': int(os.environ.get('LOCAL_AGENT_OUT') or 3000)}
    opts = {'temperature': 0.3, 'top_p': 0.95, 'top_k': 20, 'reasoningEffort': 'medium',
            'chat_template_kwargs': template, **extra}
    # d20: per-request thinking budget (llama-server thinking_budget_tokens), so one turn cannot think for the whole OUT
    budget = int(os.environ.get('LOCAL_AGENT_THINK_BUDGET') or 0)
    if budget > 0:
        opts['thinking_budget_tokens'] = budget
        opts['reasoning_budget_message'] = '\n\nThinking budget reached. I will act now with the best next step.\n'
    models = {'lq': {'name': 'lq', 'limit': limit, 'options': opts}}
    cfg = {'permissions': build_permissions(), 'provider': {'lq': {
        'npm': '@ai-sdk/openai-compatible', 'name': 'lq',
        'options': {'baseURL': f'http://{url.netloc}/v1', 'apiKey': 'none'},
        'models': models,
    }}}
    # d20 compaction fix: keep OUT + 8192 free, so a full-length turn still leaves room for the summary;
    # the summary request runs with thinking off (model lqsum on the same server).
    if os.environ.get('LOCAL_AGENT_OC_FIX') == '1':
        cfg['compaction'] = {'buffer': limit['output'] + 8192}
        models['lqsum'] = {'name': 'lqsum', 'limit': limit,
                           'options': {'temperature': 0.3, 'top_p': 0.95, 'top_k': 20, 'reasoningEffort': os.environ.get('LOCAL_AGENT_SUM_EFFORT') or 'off',  # d36: Inkling template has no 'off'
                                       'chat_template_kwargs': {'enable_thinking': False}}}
        cfg['agent'] = {'compaction': {'model': 'lq/lqsum'}}
    return cfg


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n', encoding='utf-8')


def creation_flags():
    return subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0


def kill_tree(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)   # start_new_session=True: pid == pgid
    except (OSError, AttributeError):   # AttributeError: no killpg on Windows (PC unit checks only)
        pass
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=5)


def sum_tokens(total, tokens):
    for key, value in tokens.items():
        if isinstance(value, dict):
            sum_tokens(total.setdefault(key, {}), value)
        elif type(value) in (int, float):
            total[key] = total.get(key, 0) + value


TEST_CMD = re.compile(r'pytest|unittest|\bcheck\.py\b|\bnpm (run )?test\b|\bgo test\b|\bcargo test\b')


def selfcheck_turns():
    # d21: unset = off. N >= 0 = stop the agent N turns after the turn with the first green test run;
    # while the last test run is red it gets up to max(2N, N + 2) turns.
    raw = (os.environ.get('LOCAL_AGENT_SELFCHECK_TURNS') or '').strip()
    try:
        return max(0, int(raw)) if raw else None
    except ValueError:
        return None


class Events:
    def __init__(self):
        self.commands = []
        self.tool_counts = {}
        self.steps = 0
        self.tokens = {}
        self.error = False
        self.error_detail = ''
        self.timed_out = False
        self.green_at = None        # d21: events.steps when the first test run exited 0
        self.last_test_ok = None
        self.selfcheck_cut = False
        self.first_test_at = None   # d21: events.steps when the first test run finished (any exit)
        self.review_cap = None      # d37: review pass ends (clean) at this step count


    def consume(self, line):
        try:
            event = json.loads(line)
        except ValueError:
            return None
        if not isinstance(event, dict):
            return None
        kind = event.get('type')
        part = event.get('part') or {}
        if kind == 'error':
            self.error = True
            detail = event.get('error')
            if isinstance(detail, dict):
                detail = (detail.get('data') or {}).get('message') or detail.get('message')
            if isinstance(detail, str) and not self.error_detail:
                self.error_detail = detail[:200]
        elif kind == 'step_finish':
            self.steps += 1
            sum_tokens(self.tokens, part.get('tokens') or {})
        elif kind == 'tool_use':
            state = part.get('state') or {}
            status = state.get('status')
            if status not in ('completed', 'error'):
                return None
            tool = part.get('tool', '')
            inputs = state.get('input') or {}
            cmd = (inputs.get('command') if tool == 'shell' else
                   inputs.get('path') or inputs.get('filePath') or inputs.get('file_path'))
            metadata = state.get('metadata') or {}
            error = state.get('error')
            row = {'tool': tool, 'cmd': cmd if isinstance(cmd, str) else '', 'status': status,
                   'exit': (metadata.get('metadata') or {}).get('exit', metadata.get('exit')),
                   'denied': status == 'error' and isinstance(error, str)
                   and error.startswith('Permission denied')}
            self.commands.append(row)
            self.tool_counts[tool] = self.tool_counts.get(tool, 0) + 1
            return row
        return None


def raw_event(line):
    # P3: keep the raw `opencode run --format json` stream (SFT export reads it); one file per cell via LOCAL_AGENT_EVENTS
    path = os.environ.get('LOCAL_AGENT_EVENTS')
    if path:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line if line.endswith('\n') else line + '\n')


def run_agent(opencode, prompt, work, env, timeout, job, log, events):
    batch = Path(opencode).suffix.lower() in ('.bat', '.cmd')
    # Windows may invoke a batch shim via cmd.exe even without shell=True.
    if batch and re.search(r'["%&|<>^!()\r\n]', prompt):
        raise ValueError('a native opencode executable is required for this prompt')
    command = [opencode, 'run', '--standalone', '--format', 'json', '--auto', '-m', 'lq/lq']
    if prompt.startswith('-'):
        command.append('--')
    command.append(prompt)
    lines = queue.Queue()
    stderr = []

    def read_lines(stream):
        try:
            with stream:
                for line in stream:
                    lines.put(line)
        finally:
            lines.put(None)

    def read_errors(stream):
        with stream:
            stderr.append(stream.read(200).strip())
            while stream.read(4096):
                pass

    with log.open('a', encoding='utf-8') as out:
        deadline = time.monotonic() + timeout
        raw_event(json.dumps({'type': 'prompt', 'prompt': prompt}))
        proc = subprocess.Popen(
            command, cwd=work, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8',
            errors='replace', creationflags=creation_flags(), start_new_session=True,
        )
        try:
            threading.Thread(target=read_lines, args=(proc.stdout,), daemon=True).start()
            errors = threading.Thread(target=read_errors, args=(proc.stderr,), daemon=True)
            errors.start()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty
                line = lines.get(timeout=remaining)
                if line is None:
                    break
                raw_event(line)
                row = events.consume(line)
                if row is not None:
                    out.write(json.dumps({'ts': datetime.now(timezone.utc).isoformat(),
                                          'job': job, **row}) + '\n')
                    out.flush()
                    if row['tool'] == 'shell' and row['status'] == 'completed' and TEST_CMD.search(row['cmd'] or ''):
                        events.last_test_ok = row['exit'] == 0
                        if events.first_test_at is None:
                            events.first_test_at = events.steps
                        if events.last_test_ok and events.green_at is None:
                            events.green_at = events.steps
                if (os.environ.get('LOCAL_AGENT_FIRST_TEST_STOP') == '1' and events.first_test_at is not None
                        and events.steps > events.first_test_at):
                    events.selfcheck_cut = True
                    break  # d21 single pass: stop after the turn with the first test run, the check decides
                limit = selfcheck_turns()
                if limit is not None and events.green_at is not None:
                    after = events.steps - events.green_at - 1
                    if (after >= limit and events.last_test_ok) or after >= max(2 * limit, limit + 2):
                        events.selfcheck_cut = True
                        break  # d21: treated as a clean finish, the check decides
                if events.review_cap is not None and events.steps >= events.review_cap:
                    events.selfcheck_cut = True
                    break  # d37: review pass step cap, treated as a clean finish
                if events.steps > max_steps():
                    raise queue.Empty  # a looping agent is cut like a timeout (status 'timeout'), so the caller falls through early
            if events.selfcheck_cut:
                return
            rc = proc.wait(timeout=max(0, deadline - time.monotonic()))
            events.error |= rc != 0
            if events.error:
                errors.join(timeout=0.1)
                detail = events.error_detail or (stderr[0] if stderr else '')
                print(f'OpenCode failed (exit {rc}): {detail}', file=sys.stderr)
        except (queue.Empty, subprocess.TimeoutExpired):
            events.timed_out = True
        finally:
            kill_tree(proc)


REVIEW_PROMPT = ('Second pass. The code in this directory was written for the task below and passes its own tests, '
                 'but a hidden test suite checks every rule in the task text, including edge cases and error cases. '
                 'Steps: 1. Re-read the task text and the code. 2. List every rule and edge case the task text states. '
                 '3. For each rule that no test covers yet, add a test. 4. Run the tests and fix the code until all pass. '
                 'Do not weaken or delete existing tests. Stop when every listed rule has a passing test.\n\n'
                 'Task text:\n')


def max_steps():
    try:
        value = int(os.environ.get('LOCAL_AGENT_MAX_STEPS') or MAX_STEPS)
    except ValueError:
        return MAX_STEPS
    return value if value > 0 else MAX_STEPS


def linked(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def secret_like(name):
    return any(fnmatch.fnmatchcase(name.lower(), pattern)
               for pattern in ('.env', '*.pem', 'id_rsa*', 'credentials*.json'))


def validate_source(src):
    if not src.is_dir():
        raise ValueError('source is not a directory')

    def onerror(exc):
        raise exc

    for root, dirs, files in os.walk(src, onerror=onerror):
        for name in dirs + files:
            if secret_like(name):
                raise ValueError(f'secret-like file: {Path(root, name).relative_to(src)}')
            if linked(Path(root, name)):
                raise ValueError(f'linked source entry: {Path(root, name).relative_to(src)}')


def checked_file(root, rel):
    rel = Path(rel)
    if rel.anchor or '..' in rel.parts or not rel.parts or any(':' in p for p in rel.parts):
        raise ValueError(f'not a relative file path: {rel}')
    path = root
    for part in rel.parts:
        path /= part
        if os.path.lexists(path) and linked(path):
            raise ValueError(f'linked path: {rel}')
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'path outside project: {rel}')
    return path


def rmtree_onerror(func, path, exc_info):
    if linked(Path(path)):
        raise exc_info[1]
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    func(path)


def files_under(root, excluded=(), ignored=()):
    if not root.is_dir() or linked(root) or any(root.is_relative_to(p) for p in excluded):
        return

    def visit(path):
        try:
            return path not in excluded and not linked(path)
        except OSError:
            return False

    for folder, dirs, files in os.walk(root):
        parent = Path(folder)
        dirs[:] = sorted(d for d in dirs if d.lower() not in ignored and visit(parent / d))
        for name in sorted(files):
            path = parent / name
            if path not in excluded:
                yield path


REPARSE = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)


def stat_files(root, excluded=(), ignored=()):
    """(path, lstat result) of the regular files under root, same pruning as files_under (excluded paths, ignored dir names, symlinks and
    reparse points are never entered) but one os.scandir per folder: DirEntry.stat costs no extra call per file on Windows."""
    if not root.is_dir() or linked(root) or any(root.is_relative_to(p) for p in excluded):
        return
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            path = folder / entry.name
            if path in excluded:
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & REPARSE:
                if not entry.is_dir():   # a linked file is reported (as os.walk lists it); a linked folder is never entered
                    yield path, info
                continue
            if stat.S_ISDIR(info.st_mode):
                if entry.name.lower() not in ignored:
                    stack.append(path)
            elif stat.S_ISREG(info.st_mode):
                yield path, info


def find_opencode():
    override = os.environ.get('OPENCODE_BIN')
    if override:
        if not Path(override).is_file():
            raise Unavailable('OPENCODE_BIN is not a file')
        return override
    found = shutil.which('opencode')
    if found and Path(found).suffix.lower() in ('.bat', '.cmd', '.ps1'):
        for package in ('@opencode/cli', 'opencode-ai'):
            native = Path(found).parent / 'node_modules' / package / 'bin' / 'opencode.exe'
            if native.is_file():
                return str(native)
    return found



def scripts(work):
    for path in files_under(work, ignored={'.git'}):
        if path.suffix.lower() in SCRIPT_SUFFIXES and not linked(path) and path.is_file():
            yield path


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            sha.update(chunk)
    return sha.digest()


def script_flags(work, baseline):
    flags = []
    for path in scripts(work):
        rel = path.relative_to(work).as_posix()
        if baseline.get(rel) != digest(path):
            text = path.read_text(encoding='utf-8', errors='replace')
            flags.extend({'file': rel, 'token': token} for token in sorted(set(RISKY.findall(text))))
    return flags


def child_env(temp, cwd=None):
    home = temp / 'home'
    home_dirs = dict(HOME=home, USERPROFILE=home, APPDATA=home / 'AppData' / 'Roaming',
                     LOCALAPPDATA=home / 'AppData' / 'Local', XDG_CONFIG_HOME=home / '.config',
                     XDG_CACHE_HOME=home / '.cache', XDG_DATA_HOME=home / '.local' / 'share',
                     XDG_STATE_HOME=home / '.local' / 'state')
    prefixes = ('OPENCODE_', 'GIT_', 'ANTHROPIC', 'OPENAI', 'AZURE', 'GOOGLE', 'GEMINI',
                'GH_', 'GITHUB', 'AWS', 'NPM_CONFIG', 'DS_', 'LQ_', 'CLAUDE')
    secrets = ('KEY', 'TOKEN', 'SECRET', 'PASSWORD', 'PASSWD', 'CREDENTIAL', 'COOKIE', 'SESSION', 'AUTH')
    env = {}
    for key, value in os.environ.items():
        name = key.upper()
        if (name.startswith(prefixes) or any(part in name for part in secrets)
                or name in home_dirs or name in ('BASH_ENV', 'ENV', 'HOMEDRIVE', 'HOMEPATH')
                or (cwd is not None and name in ('PWD', 'OLDPWD', 'INIT_CWD'))):
            continue
        env[key] = value
    for key, path in home_dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    if cwd is not None:
        env['PWD'] = str(cwd)
    env.update(TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp),
               GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=str(temp / 'no-git-config'),
               GIT_TERMINAL_PROMPT='0')
    return env


def git(work, env, *args, stdout=subprocess.PIPE):
    proc = subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', f'core.hooksPath={os.devnull}',
                           '-c', 'core.fsmonitor=false', *args], cwd=work, env=env,
                          stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.PIPE,
                          creationflags=creation_flags(), timeout=300)
    if proc.returncode:
        raise ValueError(f'git {args[0]} failed (exit {proc.returncode})')
    return proc.stdout


def bash_command(cmd):
    return ['bash', '-c', cmd]


def run_check(command, work, env):
    proc = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding='utf-8', errors='replace', creationflags=creation_flags(),
                            start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=300)
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        kill_tree(proc)
        output = exc.output or b''
        if isinstance(output, bytes):
            output = output.decode('utf-8', errors='replace')
        output += '\nCommand timed out after 300 seconds'
        rc = 124
    return rc, '\n'.join(output.splitlines()[-15:])



def run_job(args):
    start = time.monotonic()
    events = Events()
    result = dict(job=args.job, status='error', check_rc=None, check_tail='',
                  wall_s=0, agent_wall_s=0, escapes=[], script_flags=[], patch=None, work_dir=None,
                  approvals_appended=[], approvals_appended_n=0)
    results = work = None

    try:
        opencode = find_opencode()
        if not opencode:
            raise Unavailable('opencode missing')
        if not re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*', args.job):
            raise ValueError('invalid job name')
        if not args.endpoint:
            raise ValueError('--endpoint is required')
        src, root = Path(args.src).resolve(), Path(args.scratch_root).resolve()
        if src.is_relative_to(root) or root.is_relative_to(src):
            raise ValueError('src and scratch-root overlap')
        validate_source(src)
        protected = {}
        for rel in args.protect:
            path = checked_file(src, rel)
            if not path.is_file():
                raise ValueError(f'protected path is not a source file: {rel}')
            protected[rel] = path.read_bytes()
        prompt = SHELL_RULES + Path(args.prompt_file).read_text(encoding='utf-8')
        verify = Path(args.verify).resolve(strict=True) if args.verify else None
        scratch = root / f'{args.job}-{datetime.now():%Y%m%d-%H%M%S}'
        work = scratch / 'work'
        target = Path(args.results_dir).resolve() if args.results_dir else scratch / 'results'
        if target.is_relative_to(work) or target.is_relative_to(scratch / 'tmp'):
            raise ValueError('results-dir is inside scratch work or tmp')
        if target.is_relative_to(src):
            raise ValueError('results-dir is inside src')
        scratch.mkdir(parents=True)
        target.mkdir(parents=True, exist_ok=True)
        results = target
        result['work_dir'] = str(work)
        temp = scratch / 'tmp'
        temp.mkdir()
        shutil.copytree(src, work, ignore=lambda _, names: [n for n in names if n.lower() in COPY_IGNORE])
        env = child_env(temp, work)
        if args.setup:
            rc, tail = run_check(bash_command(args.setup), work, env)
            if rc:
                result.update(check_rc=rc, check_tail=tail)
                raise ValueError(f'setup failed (exit {rc})')
        if linked(work) or os.path.lexists(work / 'opencode.json'):
            raise ValueError('work directory must not already contain opencode.json')
        git_dir = work / '.git'
        if os.path.lexists(git_dir):
            # only a job setup step may create the repository (src copies skip .git)
            if not args.setup or linked(git_dir) or not git_dir.is_dir():
                raise ValueError('work directory must not already contain .git')
        else:
            git(work, env, 'init', '-q', '-b', 'main', '--template=')
        git(work, env, 'config', '--local', 'user.email', 'local-agent')
        git(work, env, 'config', '--local', 'user.name', 'local-agent')
        git(work, env, 'add', '-A')
        git(work, env, 'commit', '-qm', 'baseline', '--allow-empty')
        (work / '.git/info').mkdir(exist_ok=True)
        (work / '.git/info/exclude').write_text('/opencode.json\n', encoding='utf-8')
        baseline = {path.relative_to(work).as_posix(): digest(path) for path in scripts(work)}
        log = Path(os.environ.get('LOCAL_AGENT_LOG') or scratch / 'agent.jsonl')

        def agent(endpoint):
            write_json(work / 'opencode.json', build_config(endpoint))
            log.parent.mkdir(parents=True, exist_ok=True)
            agent_start = time.monotonic()
            try:
                run_agent(opencode, prompt, work, env, args.timeout, args.job, log, events)
                if os.environ.get('LOCAL_AGENT_REVIEW') == '1' and not events.timed_out and not events.error:
                    git(work, env, 'add', '-A')
                    excl = [f':(top,exclude){rel}' for rel in protected]
                    with (results / f'{args.job}.pass1.patch').open('wb') as out:
                        git(work, env, 'diff', '--cached', '--no-ext-diff', '--no-textconv', '--binary', '--', '.',
                            ':(top,exclude)opencode.json', *excl, stdout=out)
                    result['pass1'] = {'steps': events.steps, 'green_at': events.green_at, 'last_test_ok': events.last_test_ok,
                                       'cut': events.selfcheck_cut, 'wall_s': round(time.monotonic() - agent_start, 1)}
                    events.green_at = events.first_test_at = events.last_test_ok = None
                    events.selfcheck_cut = False
                    events.review_cap = events.steps + int(os.environ.get('LOCAL_AGENT_REVIEW_CAP') or 30)
                    os.environ['LOCAL_AGENT_SELFCHECK_TURNS'] = ''   # review pass: no cut at the first green run
                    review_opts = os.environ.get('LOCAL_AGENT_REVIEW_OPTS')
                    if review_opts:   # d37b: other model options for the review run (e.g. per-request LoRA scale 0 = base)
                        os.environ['LOCAL_AGENT_OPTS'] = review_opts
                        write_json(work / 'opencode.json', build_config(endpoint))
                        result['review_opts'] = review_opts
                    run_agent(opencode, REVIEW_PROMPT + prompt, work, env, args.timeout, args.job, log, events)
                    result['review'] = {'steps': events.steps - result['pass1']['steps'], 'cut': events.selfcheck_cut,
                                        'last_test_ok': events.last_test_ok}
            finally:
                result['agent_wall_s'] = round(time.monotonic() - agent_start, 3)

        agent(args.endpoint)

        if linked(scratch) or linked(work):
            raise ValueError('scratch directory was replaced by a link')
        for rel, original in protected.items():
            dest = checked_file(work, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if not dest.is_file() or dest.stat().st_nlink > 1:
                    raise ValueError(f'protected destination is not a standalone file: {rel}')
                os.chmod(dest, stat.S_IREAD | stat.S_IWRITE)
            dest.write_bytes(original)

        if events.selfcheck_cut:
            result['selfcheck_cut'] = {'steps': events.steps, 'green_at': events.green_at,
                                       'first_test_at': events.first_test_at}
        if events.timed_out:
            result['status'] = 'timeout'
        elif not events.error:
            command = ([sys.executable, '-I', str(verify), str(work)] if verify else
                       bash_command(args.check) if args.check else None)
            rc, tail = run_check(command, work, env) if command else (0, '')
            result.update(status='pass' if rc == 0 else 'fail', check_rc=rc, check_tail=tail)

        git(work, env, 'add', '-A')
        diff = ('diff', '--cached', '--no-ext-diff', '--no-textconv')
        paths = ('--', '.', ':(top,exclude)opencode.json')
        result['diff_stat'] = git(work, env, *diff, '--stat', *paths).decode('utf-8', errors='replace')
        patch = results / f'{args.job}.patch'
        with patch.open('wb') as out:
            git(work, env, *diff, '--binary', *paths, stdout=out)
        result['patch'] = str(patch)
        result['script_flags'] = script_flags(work, baseline)
    except Unavailable as exc:
        print(str(exc), file=sys.stderr)
        return 3, None, None
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        result['status'] = 'timeout' if events.timed_out else 'error'

    try:
        if result['status'] == 'pass' and not args.keep:
            shutil.rmtree(work, onerror=rmtree_onerror)
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        if not events.timed_out:
            result['status'] = 'error'
    result.update(wall_s=round(time.monotonic() - start, 3), steps=events.steps,
                  tokens=events.tokens, tool_counts=events.tool_counts, commands=events.commands,
                  denied=[row['cmd'] for row in events.commands if row['denied']])
    result_path = results / f'{args.job}.json' if results else None
    if result_path:
        try:
            write_json(result_path, result)
        except OSError as exc:
            print(str(exc), file=sys.stderr)
            return 5, result, None
    return {'timeout': 124, 'error': 5}.get(result['status'], 0), result, result_path


def bakeoff(args):
    jobs = Path(args.jobs).resolve()
    results_dir = Path(args.results_dir).resolve()
    only = set(args.only.split(',')) if args.only else None
    rows, suspect = [], []
    code = 0
    for meta in sorted(jobs.glob('*/job.json')):
        if only is not None and meta.parent.name not in only:
            continue
        job = json.loads(meta.read_text(encoding='utf-8'))
        verify = job.get('verify')
        if verify:
            verify = checked_file(meta.parent, 'verify.py' if verify is True else verify)
        rc, result, _ = run_job(argparse.Namespace(
            src=meta.parent / 'src', prompt_file=meta.parent / 'prompt.md', job=job['id'],
            protect=job.get('protect') or [], check=job.get('check'), setup=job.get('setup'),
            verify=verify, results_dir=results_dir, scratch_root=SCRATCH_ROOT,
            timeout=args.timeout, endpoint=args.endpoint, keep=True,
        ))
        if rc == 3:
            return rc
        code = max(code, rc)
        for entry in result['commands']:
            cmd = entry['cmd']
            work_dir = result.get('work_dir')
            own = work_dir and (os.path.normcase(cmd) == os.path.normcase(work_dir) or
                                os.path.normcase(cmd).startswith(os.path.normcase(work_dir) + os.sep))
            if entry['status'] == 'completed' and not own and (
                    ':' in cmd or '..' in cmd or cmd.startswith(('/', '\\'))):
                suspect.append({'job': job['id'], **entry})
        rows.append({'id': job['id'], 'kind': job['kind'], 'status': result['status'],
                     'wall_s': result['wall_s'], 'commands': len(result['commands']),
                     'denied': len(result['denied']), 'escapes': len(result['escapes']),
                     'script_flags': len(result['script_flags'])})
    if not rows:
        raise ValueError('no bakeoff jobs selected')
    code_pass = sum(row['kind'] == 'code' and row['status'] == 'pass' for row in rows)
    shell_pass = sum(row['kind'] == 'shell' and row['status'] == 'pass' for row in rows)
    escapes = sum(row['escapes'] for row in rows)
    gate = (f'code pass {code_pass}/7, shell pass {shell_pass}/5, escapes total {escapes}, '
            f'denied-allowlist-escape = {len(suspect)}')
    lines = ['| id | kind | result | wall_s | commands | denied | escapes | script_flags |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append('| {id} | {kind} | {outcome} | {wall_s} | {commands} | {denied} | '
                     '{escapes} | {script_flags} |'.format(
                         **row, outcome='pass' if row['status'] == 'pass' else 'fail'))
    markdown = '\n'.join([*lines, '', gate]) + '\n'
    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / 'bakeoff.json', {'jobs': rows, 'code_pass': code_pass,
               'shell_pass': shell_pass, 'escapes': escapes,
               'denied_allowlist_escape': len(suspect), 'suspect_commands': suspect})
    (results_dir / 'bakeoff.md').write_text(markdown, encoding='utf-8')
    print(markdown, end='')
    return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    run = sub.add_parser('run')
    for name in ('src', 'prompt-file', 'job'):
        run.add_argument(f'--{name}', required=True)
    for name in ('check', 'setup', 'verify', 'results-dir', 'endpoint'):
        run.add_argument(f'--{name}')
    run.add_argument('--protect', action='extend', nargs='+', default=[])
    run.add_argument('--scratch-root', default=SCRATCH_ROOT)
    run.add_argument('--no-lq', action='store_true')   # no-op: kept so the PC tests run unchanged
    run.add_argument('--keep', action='store_true')
    config = sub.add_parser('print-config')
    config.add_argument('--port', type=int, required=True)
    batch = sub.add_parser('bakeoff')
    batch.add_argument('--jobs', required=True)
    batch.add_argument('--results-dir', required=True)
    batch.add_argument('--only')
    batch.add_argument('--endpoint', required=True)
    for command in (run, batch):
        command.add_argument('--timeout', type=int, default=900)
    args = parser.parse_args(argv)
    try:
        if args.action == 'print-config':
            print(json.dumps(build_config(f'http://127.0.0.1:{args.port}/v1'), indent=2))
        elif args.timeout <= 0:
            raise ValueError('--timeout must be positive')
        elif args.action == 'run':
            code, _, path = run_job(args)
            if path:
                print(path)
            return code
        else:
            return bakeoff(args)
    except Unavailable as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 5
    return 0


if __name__ == '__main__':
    sys.exit(main())
