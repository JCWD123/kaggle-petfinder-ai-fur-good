#!/usr/bin/env python3
"""Stage-0 hardware & feasibility preflight gate (Windows + WSL2 compatible).

Run BEFORE launching research lines or training pipelines:
  python tools/preflight.py
  python tools/preflight.py --min-ram 43 --rec-ram 60 --min-vram 16 --min-disk 175
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def is_wsl() -> bool:
    if os.name != "posix":
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    rel = platform.release().lower()
    if "microsoft" in rel or "wsl" in rel:
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def detect_cpu() -> dict[str, Any]:
    logical = os.cpu_count() or 1
    physical = None
    model = platform.processor() or ""
    if os.name == "posix":
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in txt.splitlines():
                if line.startswith("model name") and not model:
                    model = line.split(":", 1)[1].strip()
                    break
            core_ids = set()
            phys_id = "0"
            for line in txt.splitlines():
                if line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_ids.add((phys_id, line.split(":", 1)[1].strip()))
            if core_ids:
                physical = len(core_ids)
        except OSError:
            pass
    elif os.name == "nt":
        try:
            p = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores | ConvertTo-Json -Compress)",
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if p.returncode == 0 and p.stdout.strip():
                info = json.loads(p.stdout.strip())
                model = str(info.get("Name") or model).strip()
                if info.get("NumberOfCores"):
                    physical = int(info["NumberOfCores"])
        except Exception:
            pass
    return {
        "model": model or "unknown",
        "logical_cores": logical,
        "physical_cores": physical,
    }


def detect_ram() -> dict[str, Any]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        gib = 1024**3
        return {
            "total_gb": round(st.ullTotalPhys / gib, 2),
            "available_gb": round(st.ullAvailPhys / gib, 2),
            "swap_total_gb": round(max(0, st.ullTotalPageFile - st.ullTotalPhys) / gib, 2),
            "source": "windows-GlobalMemoryStatusEx",
        }

    mem: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                mem[parts[0][:-1]] = int(parts[1])  # KiB
    except OSError:
        pass
    kib_to_gib = 1024**2
    total = mem.get("MemTotal", 0) / kib_to_gib
    avail = mem.get("MemAvailable", mem.get("MemFree", 0)) / kib_to_gib
    swap = mem.get("SwapTotal", 0) / kib_to_gib
    return {
        "total_gb": round(total, 2),
        "available_gb": round(avail, 2),
        "swap_total_gb": round(swap, 2),
        "source": "wsl2-/proc/meminfo" if is_wsl() else "linux-/proc/meminfo",
    }


def detect_gpus() -> list[dict[str, Any]]:
    smi = shutil.which("nvidia-smi")
    if not smi and os.name == "posix":
        for cand in ("/usr/lib/wsl/lib/nvidia-smi", "/usr/bin/nvidia-smi"):
            if Path(cand).exists():
                smi = cand
                break
    if not smi:
        return []
    try:
        p = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if p.returncode != 0:
            return []
        gpus = []
        for line in p.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "vram_total_gb": round(float(parts[2]) / 1024.0, 2),
                        "vram_free_gb": round(float(parts[3]) / 1024.0, 2),
                        "driver_version": parts[4],
                    }
                )
        return gpus
    except Exception:
        return []


def detect_disk(target_path: Path, wsl_mode: bool) -> dict[str, Any]:
    check_path = target_path if target_path.exists() else target_path.parent
    usage = shutil.disk_usage(check_path)
    gib = 1024**3
    info: dict[str, Any] = {
        "path": str(check_path),
        "total_gb": round(usage.total / gib, 2),
        "free_gb": round(usage.free / gib, 2),
        "wsl_virtual_warning": False,
        "host_drives_gb": {},
    }
    if wsl_mode:
        # Check Windows host drives visible under /mnt/<letter> so users do not get misled by virtual VHDX size.
        for letter in ("c", "d", "e", "f"):
            mp = Path(f"/mnt/{letter}")
            if mp.exists():
                try:
                    u = shutil.disk_usage(mp)
                    info["host_drives_gb"][f"{letter.upper()}:"] = round(u.free / gib, 2)
                except OSError:
                    pass
        if not str(check_path).startswith("/mnt/"):
            info["wsl_virtual_warning"] = True
    return info


def load_profile(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "project_name": repo_root().name,
            "data_dir": "",
            "requirements": {
                "min_ram_gb": 16,
                "recommended_ram_gb": 32,
                "min_vram_gb": 8,
                "recommended_vram_gb": 16,
                "min_disk_gb": 20,
                "recommended_disk_gb": 50,
                "requires_gpu": True,
            },
            "workload": {
                "est_gpu_job_vram_gb": 8,
                "est_gpu_job_ram_gb": 10,
                "est_cpu_job_ram_gb": 8,
                "allow_shared_gpu": False,
            },
            "scoping_options": [],
        }
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_feasibility(hw: dict[str, Any], profile: dict[str, Any]) -> dict[str, Any]:
    req = profile.get("requirements", {})
    wl = profile.get("workload", {})
    checks: list[dict[str, Any]] = []

    ram_total = hw["ram"]["total_gb"]
    ram_avail = hw["ram"]["available_gb"]
    min_ram = float(req.get("min_ram_gb", 0))
    rec_ram = max(min_ram, float(req.get("recommended_ram_gb", min_ram)))

    if ram_total < min_ram * 0.97:
        checks.append(
            {
                "resource": "RAM",
                "status": "FAIL",
                "measured": f"{ram_total:.1f} GB total ({ram_avail:.1f} GB free)",
                "required": f"min {min_ram:.1f} GB / rec {rec_ram:.1f} GB",
                "detail": f"Short by {min_ram - ram_total:.1f} GB vs minimum requirement.",
            }
        )
    elif ram_total < rec_ram * 0.97:
        checks.append(
            {
                "resource": "RAM",
                "status": "WARN",
                "measured": f"{ram_total:.1f} GB total ({ram_avail:.1f} GB free)",
                "required": f"min {min_ram:.1f} GB / rec {rec_ram:.1f} GB",
                "detail": "Meets minimum, below recommended. Scope down memory footprint and limit concurrency.",
            }
        )
    else:
        checks.append(
            {
                "resource": "RAM",
                "status": "PASS",
                "measured": f"{ram_total:.1f} GB total ({ram_avail:.1f} GB free)",
                "required": f"min {min_ram:.1f} GB / rec {rec_ram:.1f} GB",
                "detail": "Sufficient.",
            }
        )

    gpus = hw["gpus"]
    requires_gpu = bool(req.get("requires_gpu", False))
    min_vram = float(req.get("min_vram_gb", 0))
    rec_vram = max(min_vram, float(req.get("recommended_vram_gb", min_vram)))
    max_vram = max((g["vram_total_gb"] for g in gpus), default=0.0)
    gpu_desc = ", ".join(f"{g['name']} ({g['vram_total_gb']:.1f} GB)" for g in gpus) if gpus else "None detected"

    if requires_gpu and not gpus:
        checks.append(
            {
                "resource": "GPU/VRAM",
                "status": "FAIL",
                "measured": "No NVIDIA GPU detected",
                "required": f"min {min_vram:.1f} GB / rec {rec_vram:.1f} GB",
                "detail": "Project requires GPU but nvidia-smi found none.",
            }
        )
    elif max_vram < min_vram * 0.97:
        checks.append(
            {
                "resource": "GPU/VRAM",
                "status": "FAIL",
                "measured": gpu_desc,
                "required": f"min {min_vram:.1f} GB / rec {rec_vram:.1f} GB",
                "detail": f"Short by {min_vram - max_vram:.1f} GB VRAM vs minimum.",
            }
        )
    elif max_vram < rec_vram * 0.97:
        checks.append(
            {
                "resource": "GPU/VRAM",
                "status": "WARN",
                "measured": gpu_desc,
                "required": f"min {min_vram:.1f} GB / rec {rec_vram:.1f} GB",
                "detail": "Meets minimum, below recommended. Keep GPU concurrency=1 and shrink batch size.",
            }
        )
    else:
        checks.append(
            {
                "resource": "GPU/VRAM",
                "status": "PASS",
                "measured": gpu_desc,
                "required": f"min {min_vram:.1f} GB / rec {rec_vram:.1f} GB",
                "detail": "Sufficient.",
            }
        )

    disk_free = hw["disk"]["free_gb"]
    min_disk = float(req.get("min_disk_gb", 0))
    rec_disk = max(min_disk, float(req.get("recommended_disk_gb", min_disk)))
    disk_note = ""
    if hw["disk"].get("wsl_virtual_warning") and hw["disk"].get("host_drives_gb"):
        host_min = min(hw["disk"]["host_drives_gb"].values())
        disk_note = (
            f" WSL virtual disk reports {disk_free:.1f} GB; check real host Windows drives: "
            + ", ".join(f"{k}={v:.1f}GB" for k, v in sorted(hw["disk"]["host_drives_gb"].items()))
        )
        effective_disk = min(disk_free, host_min)
    else:
        effective_disk = disk_free

    if effective_disk < min_disk:
        checks.append(
            {
                "resource": "Disk",
                "status": "FAIL",
                "measured": f"{effective_disk:.1f} GB free (effective)",
                "required": f"min {min_disk:.1f} GB / rec {rec_disk:.1f} GB",
                "detail": f"Short by {min_disk - effective_disk:.1f} GB.{disk_note}",
            }
        )
    elif effective_disk < rec_disk:
        checks.append(
            {
                "resource": "Disk",
                "status": "WARN",
                "measured": f"{effective_disk:.1f} GB free (effective)",
                "required": f"min {min_disk:.1f} GB / rec {rec_disk:.1f} GB",
                "detail": f"Below recommended free space (consider storing large datasets on a larger drive).{disk_note}",
            }
        )
    else:
        checks.append(
            {
                "resource": "Disk",
                "status": "PASS",
                "measured": f"{effective_disk:.1f} GB free",
                "required": f"min {min_disk:.1f} GB / rec {rec_disk:.1f} GB",
                "detail": f"Sufficient.{disk_note}",
            }
        )

    statuses = {c["status"] for c in checks}
    if "FAIL" in statuses:
        verdict = "NO_GO"
    elif "WARN" in statuses:
        verdict = "GO_WITH_SCOPING"
    else:
        verdict = "GO"

    # Derive safe local resource limits for gpuq.py & Orca parallel lines
    reserve_ram = 3.0 if hw["is_wsl"] else 6.0
    safe_ram_budget = round(max(4.0, ram_total - reserve_ram), 1)
    est_gpu_vram = max(1.0, float(wl.get("est_gpu_job_vram_gb", 8.0)))
    est_cpu_ram = max(2.0, float(wl.get("est_cpu_job_ram_gb", 8.0)))
    allow_shared = bool(wl.get("allow_shared_gpu", False))

    if not gpus:
        max_gpu_jobs = 0
    elif allow_shared and max_vram >= (2.0 * est_gpu_vram + 4.0):
        max_gpu_jobs = min(2, int((max_vram - 2.0) // est_gpu_vram))
    else:
        max_gpu_jobs = 1

    max_cpu_jobs = max(1, min(3, int(safe_ram_budget // est_cpu_ram)))
    logical_cores = hw["cpu"]["logical_cores"]
    max_workers_per_cpu_job = max(2, min(8, logical_cores // max(2, max_cpu_jobs + 1)))

    # Parallel Orca agent lines (researchers + 1 reviewer)
    if ram_total < 24:
        rec_research_lines = 1
    elif ram_total < 48:
        rec_research_lines = 2
    else:
        rec_research_lines = 3

    limits = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verdict": verdict,
        "host_os": hw["os"],
        "is_wsl": hw["is_wsl"],
        "safe_ram_budget_gb": safe_ram_budget,
        "safe_vram_budget_gb": round(max(0.0, max_vram - 1.5), 1) if gpus else 0.0,
        "max_gpu_jobs": max_gpu_jobs,
        "max_cpu_jobs": max_cpu_jobs,
        "max_workers_per_cpu_job": max_workers_per_cpu_job,
        "recommended_parallel_research_lines": rec_research_lines,
        "recommended_total_orca_workers": rec_research_lines + 1,  # +1 independent reviewer
    }

    return {"verdict": verdict, "checks": checks, "limits": limits}


def print_report(hw: dict[str, Any], profile: dict[str, Any], res: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"STAGE-0 HARDWARE PREFLIGHT  |  Project: {profile.get('project_name', 'unnamed')}")
    print("=" * 72)
    env_tag = "WSL2 (Linux)" if hw["is_wsl"] else f"{hw['os']} ({hw['platform']})"
    print(f"Environment : {env_tag}")
    cpu = hw["cpu"]
    phys = f"{cpu['physical_cores']}C/" if cpu["physical_cores"] else ""
    print(f"CPU         : {cpu['model']} ({phys}{cpu['logical_cores']}T)")
    print(f"RAM         : {hw['ram']['total_gb']:.1f} GB total, {hw['ram']['available_gb']:.1f} GB available ({hw['ram']['source']})")
    if hw["gpus"]:
        for g in hw["gpus"]:
            print(f"GPU [{g['index']}]     : {g['name']} — {g['vram_total_gb']:.1f} GB total, {g['vram_free_gb']:.1f} GB free (driver {g['driver_version']})")
    else:
        print("GPU         : None detected")
    print(f"Disk        : {hw['disk']['free_gb']:.1f} GB free at {hw['disk']['path']}")
    if hw["disk"].get("host_drives_gb"):
        drives = ", ".join(f"{k} {v:.1f} GB" for k, v in sorted(hw["disk"]["host_drives_gb"].items()))
        print(f"Host Drives : {drives}")

    print("\n--- Feasibility Checks ---")
    for c in res["checks"]:
        print(f"  [{c['status']:4s}] {c['resource']:9s} | measured: {c['measured']} | req: {c['required']}")
        if c["status"] != "PASS" or hw["disk"].get("wsl_virtual_warning"):
            print(f"         -> {c['detail']}")

    lim = res["limits"]
    print("\n--- Verdict & Derived Concurrency Limits ---")
    print(f"  VERDICT                    : {res['verdict']}")
    print(f"  max_gpu_jobs               : {lim['max_gpu_jobs']}")
    print(f"  max_cpu_jobs               : {lim['max_cpu_jobs']} (max {lim['max_workers_per_cpu_job']} workers/job)")
    print(f"  safe_ram_budget_gb         : {lim['safe_ram_budget_gb']} GB")
    print(f"  safe_vram_budget_gb        : {lim['safe_vram_budget_gb']} GB")
    print(
        f"  Orca recommended topology  : {lim['recommended_parallel_research_lines']} parallel research line(s) "
        f"+ 1 independent reviewer = {lim['recommended_total_orca_workers']} workers"
    )

    if res["verdict"] != "GO" and profile.get("scoping_options"):
        print("\n--- Recommended Scoping / De-risking Options ---")
        for i, opt in enumerate(profile["scoping_options"], 1):
            print(f"  {i}. {opt}")
    if hw["is_wsl"] and hw["ram"]["total_gb"] < 30:
        print("\n[WSL2 Tip] Check %USERPROFILE%\\.wslconfig (`memory=28GB`) if WSL sees less RAM than your host allows.")
    print("=" * 72)


def main() -> int:
    ap = argparse.ArgumentParser(description="Assess local hardware feasibility before starting an ML study.")
    ap.add_argument("--profile", type=Path, default=repo_root() / "project_profile.json", help="Path to project_profile.json")
    ap.add_argument("--min-ram", type=float, default=None, help="Override min_ram_gb")
    ap.add_argument("--rec-ram", type=float, default=None, help="Override recommended_ram_gb")
    ap.add_argument("--min-vram", type=float, default=None, help="Override min_vram_gb")
    ap.add_argument("--rec-vram", type=float, default=None, help="Override recommended_vram_gb")
    ap.add_argument("--min-disk", type=float, default=None, help="Override min_disk_gb")
    ap.add_argument("--rec-disk", type=float, default=None, help="Override recommended_disk_gb")
    ap.add_argument("--no-gpu-required", action="store_true", help="Override requires_gpu=False")
    ap.add_argument("--data-dir", type=Path, default=None, help="Override disk check directory")
    ap.add_argument("--no-save", action="store_true", help="Do not write .local/host_limits.json")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of human-readable report")
    ap.add_argument("--strict", action="store_true", help="Return non-zero on GO_WITH_SCOPING as well as NO_GO")
    args = ap.parse_args()

    profile = load_profile(args.profile)
    req = profile.setdefault("requirements", {})
    if args.min_ram is not None:
        req["min_ram_gb"] = args.min_ram
    if args.rec_ram is not None:
        req["recommended_ram_gb"] = args.rec_ram
    if args.min_vram is not None:
        req["min_vram_gb"] = args.min_vram
    if args.rec_vram is not None:
        req["recommended_vram_gb"] = args.rec_vram
    if args.min_disk is not None:
        req["min_disk_gb"] = args.min_disk
    if args.rec_disk is not None:
        req["recommended_disk_gb"] = args.rec_disk
    if args.no_gpu_required:
        req["requires_gpu"] = False

    disk_target = args.data_dir or (Path(profile["data_dir"]) if profile.get("data_dir") else repo_root())
    wsl_mode = is_wsl()
    hw = {
        "os": platform.system(),
        "platform": platform.platform(),
        "is_wsl": wsl_mode,
        "cpu": detect_cpu(),
        "ram": detect_ram(),
        "gpus": detect_gpus(),
        "disk": detect_disk(disk_target, wsl_mode),
    }

    res = evaluate_feasibility(hw, profile)

    if not args.no_save:
        local_dir = repo_root() / ".local"
        local_dir.mkdir(parents=True, exist_ok=True)
        out_path = local_dir / "host_limits.json"
        out_path.write_text(json.dumps({"hardware": hw, **res}, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps({"profile": profile, "hardware": hw, **res}, indent=2))
    else:
        print_report(hw, profile, res)

    if res["verdict"] == "NO_GO":
        return 2
    if res["verdict"] == "GO_WITH_SCOPING" and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
