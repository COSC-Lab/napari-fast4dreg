"""Torch device discovery, selection and capability probing.

Auto-selection priority:

1. ``cuda:*``: NVIDIA GPUs, or AMD GPUs through a ROCm build of torch
   (``torch.version.hip`` is set). With several, the one with the most free
   memory wins.
2. Other dedicated GPU backends: Apple ``mps``, Intel ``xpu:*``.
3. ``cpu``.

A device is probed before use (a tiny FFT and a 3D ``grid_sample``). If the
FFT/complex ops fail, estimation runs on the CPU while resampling stays on the
device; if ``grid_sample`` 3D is missing (historically on MPS), resampling
uses a portable gather-based trilinear kernel. If basic tensor ops fail, the
next device in priority order is used and a warning says so.
"""

from __future__ import annotations

import contextlib
import os
import threading
import warnings
from dataclasses import dataclass

import torch

__all__ = [
    "DeviceInfo",
    "Capabilities",
    "list_devices",
    "set_device",
    "get_device",
    "resolve_device",
    "probe",
    "device_semaphore",
    "default_num_workers",
    "configure_cpu_threads",
]

ENV_VAR = "FAST4DREG_DEVICE"


@dataclass(frozen=True)
class DeviceInfo:
    """A usable torch device."""

    id: str                 # torch device string: "cuda:0", "mps", "xpu:0", "cpu"
    label: str              # human readable, shown in the widget dropdown
    kind: str               # "nvidia", "amd", "mps", "xpu", "cpu"
    priority: int           # lower is preferred by auto selection
    free_memory: int | None = None  # bytes, when known

    @property
    def torch_device(self) -> torch.device:
        return torch.device(self.id)

    @property
    def is_cpu(self) -> bool:
        return self.kind == "cpu"


@dataclass(frozen=True)
class Capabilities:
    usable: bool            # basic tensor ops work
    fft: bool               # torch.fft + complex matmul work (estimation)
    grid_sample_3d: bool    # F.grid_sample on 5D input works (resampling)
    error: str | None = None


# ---------------------------------------------------------------------------
# Enumeration
# ---------------------------------------------------------------------------

def _fmt_mem(nbytes):
    return f" ({nbytes / 1024**3:.0f} GB)" if nbytes else ""


def _cuda_devices() -> list[DeviceInfo]:
    out: list[DeviceInfo] = []
    try:
        if not torch.cuda.is_available():
            return out
        kind = "amd" if getattr(torch.version, "hip", None) else "nvidia"
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            total = torch.cuda.get_device_properties(i).total_memory
            try:
                free, _ = torch.cuda.mem_get_info(i)
            except Exception:  # noqa: BLE001
                free = None
            vendor = "AMD" if kind == "amd" else "NVIDIA"
            if vendor.lower() in name.lower():
                vendor = ""
            label = f"GPU {i}: {vendor + ' ' if vendor else ''}{name}{_fmt_mem(total)} [cuda:{i}]"
            out.append(DeviceInfo(f"cuda:{i}", label, kind, 0, free))
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"CUDA/ROCm enumeration failed: {exc}", stacklevel=2)
    return out


def _mps_devices() -> list[DeviceInfo]:
    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return [DeviceInfo("mps", "GPU: Apple Silicon (Metal) [mps]", "mps", 1)]
    except Exception:  # noqa: BLE001
        pass
    return []


def _xpu_devices() -> list[DeviceInfo]:
    out: list[DeviceInfo] = []
    try:
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            return out
        for i in range(xpu.device_count()):
            try:
                name = xpu.get_device_name(i)
            except Exception:  # noqa: BLE001
                name = "Intel GPU"
            out.append(DeviceInfo(f"xpu:{i}", f"GPU {i}: {name} [xpu:{i}]", "xpu", 1))
    except Exception:  # noqa: BLE001
        pass
    return out


def _cpu_device() -> DeviceInfo:
    return DeviceInfo("cpu", f"CPU ({available_cpus()} threads) [cpu]", "cpu", 2)


def auto_order(devices: list[DeviceInfo]) -> list[DeviceInfo]:
    """Order devices by auto-selection preference."""
    def key(d: DeviceInfo):
        free = d.free_memory if d.free_memory is not None else -1
        return (d.priority, -free, d.id)

    return sorted(devices, key=key)


def list_devices() -> list[DeviceInfo]:
    """All torch devices on this machine, in auto-selection order (CPU last)."""
    return auto_order(_cuda_devices() + _mps_devices() + _xpu_devices() + [_cpu_device()])


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------

_PROBES: dict[str, Capabilities] = {}
_PROBE_LOCK = threading.Lock()


def _probe_uncached(device_id: str) -> Capabilities:
    dev = torch.device(device_id)
    try:
        x = torch.arange(16, dtype=torch.float32, device=dev).reshape(4, 4)
        float((x * 2 + 1).sum().item())
    except Exception as exc:  # noqa: BLE001
        return Capabilities(False, False, False, f"{type(exc).__name__}: {exc}")

    fft_ok = True
    try:
        f = torch.fft.fft2(x)
        k = torch.complex(torch.ones(3, 4, device=dev), torch.zeros(3, 4, device=dev))
        torch.tensordot(k, f, dims=([1], [1])).abs().sum().item()
        torch.fft.ifft2(f).real.sum().item()
    except Exception:  # noqa: BLE001
        fft_ok = False

    gs_ok = True
    try:
        vol = torch.rand(1, 1, 4, 4, 4, device=dev)
        grid = torch.zeros(1, 2, 2, 2, 3, device=dev)
        torch.nn.functional.grid_sample(
            vol, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        ).sum().item()
    except Exception:  # noqa: BLE001
        gs_ok = False
    return Capabilities(True, fft_ok, gs_ok)


def describe(device_id: str) -> str:
    """One line on what a device can do, for the widget and logs."""
    caps = probe(device_id)
    if not caps.usable:
        return f"{device_id} failed its self-test ({caps.error}); the next device will be used."
    if device_id == "cpu":
        return "Runs on the CPU."
    parts = []
    if not caps.fft:
        parts.append("drift estimation falls back to the CPU (no FFT support)")
    if not caps.grid_sample_3d:
        parts.append("resampling uses the portable kernel (no 3D grid_sample; slower)")
    return f"{device_id} ready" + (": " + "; ".join(parts) + "." if parts else ": all steps on the GPU.")


def probe(device_id: str) -> Capabilities:
    """Probe (and cache) what a device can do."""
    with _PROBE_LOCK:
        if device_id not in _PROBES:
            _PROBES[device_id] = _probe_uncached(device_id)
        return _PROBES[device_id]


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

_ACTIVE: DeviceInfo | None = None
_USER_SELECTED = False          # True once set_device() was called
_ACTIVE_LOCK = threading.Lock()


def _is_auto(spec: str | None) -> bool:
    return not spec or str(spec).strip().lower().startswith("auto")


def _normalise_spec(spec: str | None) -> str:
    """"auto"/None defer to $FAST4DREG_DEVICE; anything else is explicit."""
    if _is_auto(spec):
        spec = os.environ.get(ENV_VAR, "").strip() or "auto"
    spec = str(spec).strip().lower()
    if spec.startswith("auto"):
        return "auto"
    return spec


def _install_hint(spec: str) -> str:
    family = spec.split(":")[0]
    if family in ("cuda", "gpu"):
        built = "a CUDA/ROCm build" if (torch.version.cuda or torch.version.hip) else "a CPU-only build"
        return (f"The installed PyTorch is {built}; for an NVIDIA GPU install a CUDA "
                "wheel, for AMD a ROCm wheel (see the README, 'GPU acceleration'), and "
                "check that the driver works (nvidia-smi / rocm-smi). ")
    if family == "mps":
        return "MPS needs an Apple Silicon Mac with macOS 12.3 or newer. "
    if family == "xpu":
        return "Intel GPUs need a PyTorch XPU build (see the README). "
    return ""


def resolve_device(spec: str | None = None,
                   devices: list[DeviceInfo] | None = None) -> DeviceInfo:
    """Turn a device spec into a probed, usable device.

    ``spec`` is "auto", a torch device string ("cuda:1", "mps", "xpu:0",
    "cpu"), or a family name ("cuda", "gpu") meaning the best device of that
    family. ``None`` reads ``$FAST4DREG_DEVICE`` and falls back to "auto".
    """
    from_env = _is_auto(spec) and bool(os.environ.get(ENV_VAR, "").strip())
    spec = _normalise_spec(spec)
    devices = auto_order(list(devices) if devices is not None else list_devices())
    if not any(d.is_cpu for d in devices):
        devices.append(_cpu_device())

    if spec == "auto":
        candidates = devices
    else:
        if spec == "gpu":
            wanted = [d for d in devices if not d.is_cpu]
        elif ":" in spec or spec in ("cpu", "mps"):
            wanted = [d for d in devices if d.id == spec]
        else:  # family: "cuda", "xpu"
            wanted = [d for d in devices if d.id.split(":")[0] == spec]
        if not wanted:
            available = ", ".join(d.id for d in devices)
            source = f" (from ${ENV_VAR})" if from_env else ""
            raise ValueError(
                f"Device {spec!r}{source} is not available on this computer. Available: "
                f"{available}. {_install_hint(spec)}Use device='auto' to pick the "
                "best available device.")
        candidates = wanted + [d for d in devices if d not in wanted]

    for i, dev in enumerate(candidates):
        caps = probe(dev.id)
        if caps.usable:
            if i > 0 and spec != "auto":
                warnings.warn(
                    f"Device {candidates[0].id} failed its self-test "
                    f"({probe(candidates[0].id).error}); using {dev.id} instead.",
                    stacklevel=2,
                )
            return dev
        if spec == "auto":
            warnings.warn(f"Skipping device {dev.id}: {caps.error}", stacklevel=2)
    return _cpu_device()


def set_device(spec: str | None = "auto") -> DeviceInfo:
    """Select the device used by later registrations (``device="auto"``)."""
    global _ACTIVE, _USER_SELECTED
    dev = resolve_device(spec)
    with _ACTIVE_LOCK:
        _ACTIVE = dev
        _USER_SELECTED = True
    return dev


def device_for_run(spec: str | None = "auto") -> DeviceInfo:
    """Device for one registration run.

    Precedence: an explicit ``spec`` ("cuda:1", "cpu", ...) > the device
    chosen with :func:`set_device` > ``$FAST4DREG_DEVICE`` > automatic.
    """
    if _is_auto(spec):
        with _ACTIVE_LOCK:
            if _USER_SELECTED and _ACTIVE is not None:
                return _ACTIVE
    return resolve_device(spec)


def get_device() -> DeviceInfo:
    """The active device (auto-selected on first use)."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        if _ACTIVE is None:
            _ACTIVE = resolve_device(None)
        return _ACTIVE


# ---------------------------------------------------------------------------
# Concurrency helpers
# ---------------------------------------------------------------------------

_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_SEM_LOCK = threading.Lock()
GPU_CONCURRENCY = int(os.environ.get("FAST4DREG_GPU_CONCURRENCY", "2"))


def device_semaphore(dev: DeviceInfo):
    """Context manager limiting concurrent work on an accelerator."""
    if dev.is_cpu:
        return contextlib.nullcontext()
    with _SEM_LOCK:
        if dev.id not in _SEMAPHORES:
            _SEMAPHORES[dev.id] = threading.BoundedSemaphore(max(1, GPU_CONCURRENCY))
        return _SEMAPHORES[dev.id]


def available_cpus() -> int:
    """CPU cores available to this process (honours Slurm and affinity)."""
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        val = os.environ.get(var)
        if val and val.isdigit() and int(val) > 0:
            return int(val)
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def default_num_workers() -> int:
    return max(1, available_cpus())


def configure_cpu_threads(dev: DeviceInfo, num_workers: int) -> None:
    """Avoid oversubscription: dask threads x torch intra-op threads <= cores."""
    if dev.is_cpu:
        torch.set_num_threads(max(1, available_cpus() // max(1, num_workers)))


def process_rss_bytes() -> int:
    """Resident memory of this process now (0 if it cannot be read)."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:  # macOS / BSD: peak, not current, so an upper bound
        import resource
        import sys

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss) if sys.platform == "darwin" else int(rss) * 1024
    except (ImportError, OSError, ValueError):
        return 0


def release_memory() -> None:
    """Hand memory freed by the previous stage back to the OS.

    glibc keeps freed blocks in its per-thread arenas; without a trim a
    finished stage's buffers still count as resident memory (and against a
    Slurm limit) while the next stage allocates its own.
    """
    import gc

    gc.collect()
    with contextlib.suppress(Exception):
        import ctypes
        import ctypes.util

        name = ctypes.util.find_library("c")
        if name:
            ctypes.CDLL(name).malloc_trim(0)


def _system_available_bytes():
    """Memory the OS could hand out now (Linux MemAvailable, else psutil)."""
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001  (psutil missing or unsupported)
        return None


def free_memory_bytes() -> int:
    """Memory this process can still allocate: the job limit (Slurm, else
    physical RAM) minus what it already holds, capped by what the system
    has available (other programs on a desktop, other jobs on a node)."""
    free = available_memory_bytes() - process_rss_bytes()
    system = _system_available_bytes()
    if system is not None:
        free = min(free, system)
    return max(int(free), 0)


def available_memory_bytes() -> int:
    """Rough memory available to this job (Slurm limit, else physical RAM)."""
    mb = os.environ.get("SLURM_MEM_PER_NODE")
    if mb and mb.isdigit():
        return int(mb) * 1024**2
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU")
    if per_cpu and per_cpu.isdigit():
        return int(per_cpu) * 1024**2 * available_cpus()
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return 8 * 1024**3
