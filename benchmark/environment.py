"""Describe the machine and software a benchmark ran on, without naming the user or host."""

from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.metadata
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("autogen-core", "lark", "cedarpy", "regopy")


def _cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    if sys.platform.startswith("linux"):
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _ram_gb() -> Optional[float]:
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                             "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return round(status.ullTotalPhys / 2**30, 1)
    if hasattr(os, "sysconf"):
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    return None


def _on_ac_power() -> Optional[bool]:
    if sys.platform != "win32":
        return None

    class PowerStatus(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                    ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                    ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

    status = PowerStatus()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return {0: False, 1: True}.get(status.ACLineStatus)


def _system_busy_pct(seconds: float = 1.0) -> Optional[float]:
    """Share of CPU time in use by all processes, sampled while this process sleeps."""
    if sys.platform != "win32":
        return None

    def times() -> tuple[int, int]:
        idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value  # kernel time includes idle time

    idle0, total0 = times()
    time.sleep(seconds)
    idle1, total1 = times()
    return round(100.0 * (1 - (idle1 - idle0) / max(total1 - total0, 1)), 1)


def pin_to_cpu(index: int) -> None:
    """Keep this process on one logical CPU.

    Laptop CPUs with performance and efficiency cores give very different timings depending on
    where the scheduler puts the process.
    """
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        if not kernel32.SetProcessAffinityMask(ctypes.c_void_p(kernel32.GetCurrentProcess()), ctypes.c_size_t(1 << index)):
            raise OSError(f"could not pin the process to logical CPU {index}")
    else:
        os.sched_setaffinity(0, {index})


def _pinned_cpu() -> Optional[int]:
    """The one logical CPU this process may use, or None if it may use several."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        process, system = ctypes.c_size_t(), ctypes.c_size_t()
        kernel32.GetProcessAffinityMask(
            ctypes.c_void_p(kernel32.GetCurrentProcess()), ctypes.byref(process), ctypes.byref(system)
        )
        allowed = [i for i in range(process.value.bit_length()) if process.value >> i & 1]
    elif hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
    else:
        return None
    return allowed[0] if len(allowed) == 1 else None


def _os_name() -> str:
    release = platform.release()
    if sys.platform == "win32" and sys.getwindowsversion().build >= 22000:
        release = "11"  # older Pythons report Windows 11 as 10
    return f"{platform.system()} {release} ({platform.version()})"


def _engines_behind_the_bindings(versions: Dict[str, str]) -> Dict[str, str]:
    """The policy engines inside the Python packages, as far as the packages tell."""
    engines: Dict[str, str] = {}
    if versions["cedarpy"] != "not installed":
        major, minor = versions["cedarpy"].split(".")[:2]
        # cedarpy's documentation: its major and minor version are those of the Cedar engine
        engines["cedarpy"] = f"Cedar {major}.{minor} (Rust); the package does not report the patch version"
    if versions["regopy"] != "not installed":
        import regopy

        engines["regopy"] = f"rego-cpp {regopy.build_info()}"
    return engines


def describe_environment() -> Dict[str, Any]:
    versions: Dict[str, str] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return {
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "os": _os_name(),
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "packages": versions,
        "engines_behind_the_bindings": _engines_behind_the_bindings(versions),
        "garbage_collector_enabled": gc.isenabled(),
        "clock": "time.perf_counter_ns",
        "pinned_to_logical_cpu": _pinned_cpu(),
        "on_ac_power": _on_ac_power(),
        "cpu_in_use_before_start_pct": _system_busy_pct(),
    }


def source_hashes(*relative_paths: str) -> Dict[str, str]:
    """SHA-256 of the files that produced a result, with line endings normalised."""
    return {
        p: hashlib.sha256((REPO_ROOT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in relative_paths
    }
