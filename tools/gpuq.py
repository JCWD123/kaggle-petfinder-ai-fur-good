#!/usr/bin/env python3
"""Lightweight cross-platform GPU/CPU job queue (Windows + WSL2 compatible).

Coordinates heavy jobs across all Orca worktrees of the same Git repository by
storing slot locks and run history inside `<git-common-dir>/mlq_state/`.

Examples:
  python tools/gpuq.py run --gpu --name exp-a --timeout 1800 -- python src/train.py
  python tools/gpuq.py run --cpu --name prep-1 --workers 4 -- python src/prep.py
  python tools/gpuq.py status
  python tools/gpuq.py doctor
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def git_info(cwd: Path) -> dict[str, str]:
    info = {"common_dir": "", "branch": "unknown", "commit": "unknown"}
    try:
        p = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            cd = Path(p.stdout.strip())
            if not cd.is_absolute():
                cd = (cwd / cd).resolve()
            info["common_dir"] = str(cd)
    except Exception:
        pass
    try:
        p = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            info["branch"] = p.stdout.strip()
    except Exception:
        pass
    try:
        p = subprocess.run(
            ["git", "-C", str(cwd), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            info["commit"] = p.stdout.strip()
    except Exception:
        pass
    return info


def state_dir() -> Path:
    env_dir = os.environ.get("MLQ_STATE_DIR")
    if env_dir:
        d = Path(env_dir)
    else:
        gi = git_info(repo_root())
        if gi["common_dir"]:
            d = Path(gi["common_dir"]) / "mlq_state"
        else:
            d = repo_root() / ".local" / "mlq_state"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_host_limits() -> dict[str, Any]:
    defaults = {
        "max_gpu_jobs": 1,
        "max_cpu_jobs": 2,
        "max_workers_per_cpu_job": 4,
    }
    candidates = [repo_root() / ".local" / "host_limits.json"]
    gi = git_info(repo_root())
    if gi["common_dir"]:
        candidates.append(Path(gi["common_dir"]).parent / ".local" / "host_limits.json")
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                lim = data.get("limits", data)
                for k in defaults:
                    if k in lim and isinstance(lim[k], int):
                        defaults[k] = lim[k]
                return defaults
            except Exception:
                pass
    return defaults


class SlotLock:
    """Crash-safe OS-level non-blocking file lock for a resource slot."""

    def __init__(self, lock_path: Path, meta_path: Path) -> None:
        self.lock_path = lock_path
        self.meta_path = meta_path
        self.fh: Any = None

    def try_acquire(self, meta: dict[str, Any]) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.lock_path.exists() or self.lock_path.stat().st_size == 0:
            with open(self.lock_path, "wb") as f:
                f.write(b" " * 64)
        fh = open(self.lock_path, "r+b")
        try:
            fh.seek(0)
            if os.name == "nt":
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self.fh = fh
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return True

    def release(self) -> None:
        try:
            if self.meta_path.exists():
                self.meta_path.unlink()
        except OSError:
            pass
        if self.fh is not None:
            try:
                self.fh.seek(0)
                if os.name == "nt":
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self.fh.close()
            except OSError:
                pass
            self.fh = None


def is_slot_locked(lock_path: Path) -> bool:
    if not lock_path.exists() or lock_path.stat().st_size == 0:
        return False
    fh = open(lock_path, "r+b")
    try:
        fh.seek(0)
        if os.name == "nt":
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        fh.close()


def query_vram_used_mb() -> float | None:
    smi = shutil.which("nvidia-smi")
    if not smi and os.name == "posix":
        for cand in ("/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi"):
            if Path(cand).exists():
                smi = cand
                break
    if not smi:
        return None
    try:
        p = subprocess.run(
            [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if p.returncode == 0 and p.stdout.strip():
            vals = [float(x.strip()) for x in p.stdout.splitlines() if x.strip()]
            return max(vals) if vals else None
    except Exception:
        return None
    return None


def terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            timeout=10,
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()


def append_history(sdir: Path, entry: dict[str, Any]) -> None:
    hist = sdir / "history.jsonl"
    lock_file = sdir / "history.lock"
    if not lock_file.exists() or lock_file.stat().st_size == 0:
        lock_file.write_bytes(b" " * 16)
    with open(lock_file, "r+b") as lf:
        lf.seek(0)
        if os.name == "nt":
            msvcrt.locking(lf.fileno(), msvcrt.LK_LOCK, 1)
        else:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            with open(hist, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        finally:
            lf.seek(0)
            if os.name == "nt":
                msvcrt.locking(lf.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def cmd_run(args: argparse.Namespace) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[gpuq] ERROR: missing command after `--`", file=sys.stderr)
        return 2

    limits = load_host_limits()
    resource = "gpu" if args.gpu else "cpu"
    n_slots = limits["max_gpu_jobs"] if resource == "gpu" else limits["max_cpu_jobs"]
    if args.slots is not None:
        n_slots = max(1, args.slots)
    if n_slots <= 0:
        print("[gpuq] ERROR: max_gpu_jobs=0 on this machine (no GPU detected by preflight).", file=sys.stderr)
        return 2

    workers = args.workers if args.workers is not None else limits["max_workers_per_cpu_job"]
    sdir = state_dir()
    gi = git_info(repo_root())
    job_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}"

    meta = {
        "job_id": job_id,
        "name": args.name,
        "resource": resource,
        "slot": -1,
        "pid": os.getpid(),
        "os": platform.system(),
        "worktree": str(repo_root()),
        "branch": gi["branch"],
        "commit": gi["commit"],
        "cwd": str(Path.cwd()),
        "command": cmd,
        "workers": workers,
        "timeout_s": args.timeout,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    wait_start = time.monotonic()
    announced_wait = False
    acquired: SlotLock | None = None
    slot_idx = -1

    while acquired is None:
        for idx in range(n_slots):
            lp = sdir / f"{resource}_slot_{idx}.lock"
            mp = sdir / f"{resource}_slot_{idx}.meta.json"
            lock = SlotLock(lp, mp)
            meta["slot"] = idx
            meta["started_at"] = datetime.now(timezone.utc).isoformat()
            if lock.try_acquire(meta):
                acquired = lock
                slot_idx = idx
                break
        if acquired is not None:
            break
        if args.wait_timeout and (time.monotonic() - wait_start) > args.wait_timeout:
            print(f"[gpuq] ERROR: timed out waiting for {resource} slot after {args.wait_timeout}s", file=sys.stderr)
            return 124
        if not announced_wait:
            holders = []
            for idx in range(n_slots):
                mp = sdir / f"{resource}_slot_{idx}.meta.json"
                if mp.exists():
                    try:
                        m = json.loads(mp.read_text(encoding="utf-8"))
                        holders.append(f"slot{idx}:{m.get('name')}({m.get('branch')})")
                    except Exception:
                        holders.append(f"slot{idx}:busy")
            print(f"[gpuq] queued '{args.name}' waiting for {resource} slot ({', '.join(holders) or 'busy'})...", flush=True)
            announced_wait = True
        time.sleep(0.5)

    wait_s = round(time.monotonic() - wait_start, 2)
    print(f"[gpuq] acquired {resource} slot {slot_idx} (waited {wait_s}s) | job={job_id} | name={args.name} | workers={workers}", flush=True)

    env = os.environ.copy()
    # Pin PYTHONPATH to THIS worktree's src/ so parallel worktrees never import stale code from main.
    src_dir = str(repo_root() / "src")
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_dir if not prev_pp else f"{src_dir}{os.pathsep}{prev_pp}"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = str(workers)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["MLQ_JOB_ID"] = job_id
    env["MLQ_RESOURCE"] = resource
    env["MLQ_CPUS"] = str(workers)
    env["MLQ_WORKTREE"] = str(repo_root())
    if resource == "cpu" and not args.allow_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    peak_vram: list[float] = []
    stop_evt = threading.Event()

    def sample_gpu() -> None:
        while not stop_evt.is_set():
            v = query_vram_used_mb()
            if v is not None:
                peak_vram.append(v)
            stop_evt.wait(1.5)

    sampler = None
    if resource == "gpu":
        sampler = threading.Thread(target=sample_gpu, daemon=True)
        sampler.start()

    run_start = time.monotonic()
    timed_out = False
    rc = 1
    try:
        popen_kwargs: dict[str, Any] = {"env": env}
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            rc = proc.wait(timeout=args.timeout if args.timeout and args.timeout > 0 else None)
        except subprocess.TimeoutExpired:
            timed_out = True
            print(f"[gpuq] TIMEOUT after {args.timeout}s — killing process tree for '{args.name}'", file=sys.stderr, flush=True)
            terminate_process_tree(proc)
            rc = 124
        except KeyboardInterrupt:
            terminate_process_tree(proc)
            rc = 130
    finally:
        stop_evt.set()
        if sampler is not None:
            sampler.join(timeout=2.0)
        acquired.release()

    wall_s = round(time.monotonic() - run_start, 2)
    peak_vram_mb = round(max(peak_vram), 1) if peak_vram else None
    receipt = {
        "job_id": job_id,
        "name": args.name,
        "resource": resource,
        "slot": slot_idx,
        "branch": gi["branch"],
        "commit": gi["commit"],
        "worktree": str(repo_root()),
        "command": cmd,
        "workers": workers,
        "wait_s": wait_s,
        "wall_s": wall_s,
        "peak_vram_mb": peak_vram_mb,
        "timed_out": timed_out,
        "exit_code": rc,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    append_history(sdir, receipt)
    vram_str = f", peak_vram={peak_vram_mb:.0f} MiB" if peak_vram_mb is not None else ""
    print(f"[gpuq] finished '{args.name}' rc={rc} wall={wall_s}s{vram_str}", flush=True)
    return rc


def cmd_status(args: argparse.Namespace) -> int:
    sdir = state_dir()
    limits = load_host_limits()
    print(f"Queue state dir : {sdir}")
    print(f"Host limits     : max_gpu_jobs={limits['max_gpu_jobs']}, max_cpu_jobs={limits['max_cpu_jobs']}, workers/job={limits['max_workers_per_cpu_job']}")
    print("\n--- Active Slots ---")
    any_active = False
    for res, n in (("gpu", max(1, limits["max_gpu_jobs"])), ("cpu", max(1, limits["max_cpu_jobs"]))):
        for idx in range(n):
            lp = sdir / f"{res}_slot_{idx}.lock"
            mp = sdir / f"{res}_slot_{idx}.meta.json"
            if is_slot_locked(lp):
                any_active = True
                meta = {}
                if mp.exists():
                    try:
                        meta = json.loads(mp.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                print(
                    f"  BUSY  {res}[{idx}]  name={meta.get('name','?')}  branch={meta.get('branch','?')}  "
                    f"pid={meta.get('pid','?')}  since={meta.get('started_at','?')}"
                )
            else:
                print(f"  IDLE  {res}[{idx}]")
    if not any_active:
        print("  (all slots idle)")

    hist = sdir / "history.jsonl"
    print(f"\n--- Recent Jobs (last {args.tail}) ---")
    if not hist.exists():
        print("  (none yet)")
        return 0
    lines = hist.read_text(encoding="utf-8", errors="ignore").splitlines()[-args.tail :]
    for line in lines:
        try:
            r = json.loads(line)
            vram = f"{r['peak_vram_mb']:.0f}MiB" if r.get("peak_vram_mb") is not None else "-"
            status = "TIMEOUT" if r.get("timed_out") else ("OK" if r.get("exit_code") == 0 else f"ERR({r.get('exit_code')})")
            print(
                f"  {r.get('finished_at','')[:19]}  [{r.get('resource','?'):3s}] {status:7s}  "
                f"wall={r.get('wall_s',0):6.1f}s  vram={vram:>8s}  {r.get('branch','?'):16s}  {r.get('name','?')}"
            )
        except Exception:
            pass
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    gi = git_info(repo_root())
    sdir = state_dir()
    limits_path = repo_root() / ".local" / "host_limits.json"
    print(f"Python       : {sys.executable} ({platform.python_version()})")
    print(f"OS           : {platform.system()} ({platform.release()})")
    print(f"Worktree     : {repo_root()}")
    print(f"Branch/SHA   : {gi['branch']} @ {gi['commit']}")
    print(f"Git common   : {gi['common_dir'] or 'not a git repo'}")
    print(f"Queue state  : {sdir}")
    print(f"Preflight    : {'OK (' + str(limits_path) + ')' if limits_path.exists() else 'NOT RUN YET -> run `python tools/preflight.py`'}")
    vram = query_vram_used_mb()
    print(f"GPU access   : {'OK (used=' + str(int(vram)) + ' MiB)' if vram is not None else 'No NVIDIA GPU detected'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-platform local GPU/CPU queue for parallel Orca worktrees.")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_run = sub.add_parser("run", help="Run a command under a GPU or CPU slot lock")
    grp = p_run.add_mutually_exclusive_group(required=True)
    grp.add_argument("--gpu", action="store_true", help="Acquire an exclusive GPU slot")
    grp.add_argument("--cpu", action="store_true", help="Acquire a bounded CPU slot (hides GPU by default)")
    p_run.add_argument("--name", required=True, help="Short job label, e.g. lineA-lr1e4")
    p_run.add_argument("--timeout", type=int, default=3600, help="Kill job after N seconds (default 3600)")
    p_run.add_argument("--wait-timeout", type=int, default=0, help="Fail if slot wait exceeds N seconds (0=infinite)")
    p_run.add_argument("--workers", type=int, default=None, help="Override thread budget (OMP/MKL/OPENBLAS)")
    p_run.add_argument("--slots", type=int, default=None, help="Override slot count (testing/advanced)")
    p_run.add_argument("--allow-gpu", action="store_true", help="With --cpu, do not clear CUDA_VISIBLE_DEVICES")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute after `--`")
    p_run.set_defaults(func=cmd_run)

    p_st = sub.add_parser("status", help="Show active leases and recent job history")
    p_st.add_argument("--tail", type=int, default=15, help="Number of recent runs to print")
    p_st.set_defaults(func=cmd_status)

    p_doc = sub.add_parser("doctor", help="Check worktree isolation, queue path, and GPU visibility")
    p_doc.set_defaults(func=cmd_doctor)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
