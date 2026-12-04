"""
Capability probe — detect the silicon, then MEASURE rather than assume.

This module and the rest of `backends/` are the only places in the codebase
permitted to mention vendor names. Everything above the boundary speaks in
aliases ("llm.main") and capabilities, never in hardware.

WHY MEASURE INSTEAD OF PICK
---------------------------
Backend performance splits by WORKLOAD, not just by device. Measured on
RDNA4 with Llama-2-7B Q4_0:

    ROCm/HIP + flash-attn :  4903 t/s prefill  /   97 t/s decode
    Vulkan                :  1943 t/s prefill  /  124 t/s decode

ROCm wins prefill; Vulkan wins decode. There is no single right answer, and
a hand-picked default would be wrong half the time. So we run a ~5s
micro-benchmark on first sight of a machine and pin the winner PER WORKLOAD,
then cache it keyed on a hardware+driver fingerprint.

The preference order is declarative (config), never hard-coded logic.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .base import BackendUnavailable, LLMBackend, Message, SamplingParams

# Declarative preference. Config, not logic: reorder this list (or override
# via GENESIS_BACKEND_PREFERENCE) and the probe's behaviour changes with no
# code edit. Entries are candidate compute runtimes in descending priority.
DEFAULT_PREFERENCE: tuple[str, ...] = (
    "cuda", "rocm", "vulkan", "metal", "sycl", "cpu",
)

_CACHE_NAME = "backend_probe.json"
_PROBE_VERSION = 1


# ---------------------------------------------------------------------------
# Hardware enumeration
# ---------------------------------------------------------------------------

@dataclass
class HardwareReport:
    os: str
    arch: str
    cpu_count: int
    runtimes: list[str] = field(default_factory=list)   # detected, ordered
    devices: list[str] = field(default_factory=list)    # human-readable
    fingerprint: str = ""

    def banner(self) -> str:
        dev = "; ".join(self.devices) if self.devices else "cpu only"
        rt = ", ".join(self.runtimes) if self.runtimes else "cpu"
        return f"{self.os}/{self.arch} | {self.cpu_count} cores | {dev} | runtimes: {rt}"


def _run(cmd: Sequence[str], timeout: float = 6.0) -> str:
    """Run a probe command, returning '' on any failure. Never raises.

    A NON-ZERO EXIT IS A FAILURE. This used to return stdout+stderr whatever
    the exit code, so `nvidia-smi` printing "Failed to initialize NVML:
    Driver/library version mismatch" came back truthy, contained no "not
    found", and got "cuda" appended to the runtime list -- where it became
    `preference_order()[0]`, i.e. the SELECTED backend. A broken driver read
    as the best available one.
    """
    if shutil.which(cmd[0]) is None:
        return ""
    try:
        out = subprocess.run(list(cmd), capture_output=True, text=True,
                             timeout=timeout)
        if out.returncode != 0:
            return ""
        return (out.stdout or "") + (out.stderr or "")
    except Exception:
        return ""


def detect_hardware() -> HardwareReport:
    """Enumerate available compute runtimes. Detection only — no ranking."""
    rep = HardwareReport(
        os=platform.system().lower(),
        arch=platform.machine().lower(),
        cpu_count=os.cpu_count() or 1,
    )
    found: list[str] = []
    devices: list[str] = []

    # NVIDIA
    # driver_version is part of the query because a driver upgrade is the
    # single most likely cause of a prefill/decode flip, and the fingerprint
    # has to notice it. The old query omitted it entirely.
    smi = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader"])
    # Require a line that actually describes a device: a name and a memory
    # figure. "Failed to initialize NVML" is neither, and used to pass.
    nv_lines = [ln.strip() for ln in smi.splitlines()
                if ln.count(",") >= 1 and any(c.isdigit() for c in ln)]
    if nv_lines:
        found.append("cuda")
        devices += [f"NVIDIA {ln}" for ln in nv_lines]

    # AMD
    rocm = _run(["rocminfo"]) or _run(["hipInfo"])
    if "gfx" in rocm.lower():
        found.append("rocm")
        gfx = sorted({tok for tok in rocm.split() if tok.startswith("gfx")})
        if gfx:
            devices.append("AMD " + ",".join(gfx))
        for ln in rocm.splitlines():
            low = ln.lower()
            if ("runtime version" in low or "driver version" in low
                    or "hip version" in low):
                devices.append("ROCm " + ln.split(":")[-1].strip())

    # Vulkan — the widest-coverage GPU path (NVIDIA, AMD, Intel, more)
    vk = _run(["vulkaninfo", "--summary"])
    if "deviceName" in vk or "GPU id" in vk:
        found.append("vulkan")
        for ln in vk.splitlines():
            # driverVersion and driverName were dropped here, which is why a
            # Mesa or ROCm upgrade left the cached winner pinned.
            if any(k in ln for k in ("deviceName", "driverVersion", "driverName")):
                devices.append("Vulkan " + ln.split("=")[-1].strip())

    # Apple
    if rep.os == "darwin" and rep.arch in ("arm64", "aarch64"):
        found.append("metal")
        devices.append("Apple Silicon")

    # Intel oneAPI
    if _run(["sycl-ls"]).strip():
        found.append("sycl")

    found.append("cpu")   # always available, always last resort
    rep.runtimes = found
    rep.devices = devices
    rep.fingerprint = _fingerprint(rep)
    return rep


def _fingerprint(rep: HardwareReport) -> str:
    """Stable hash of hardware + runtime set. Changes on a driver/GPU change,
    which invalidates the cached benchmark."""
    import hashlib
    blob = "|".join([rep.os, rep.arch, str(rep.cpu_count),
                     ",".join(sorted(rep.runtimes)), ",".join(sorted(rep.devices))])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def preference_order(detected: Sequence[str]) -> list[str]:
    """Rank detected runtimes against the declarative preference table."""
    env = os.environ.get("GENESIS_BACKEND_PREFERENCE", "")
    pref = tuple(p.strip() for p in env.split(",") if p.strip()) or DEFAULT_PREFERENCE
    ranked = [p for p in pref if p in detected]
    ranked += [d for d in detected if d not in ranked]   # anything unlisted, last
    return ranked


# ---------------------------------------------------------------------------
# Micro-benchmark
# ---------------------------------------------------------------------------

@dataclass
class BenchResult:
    label: str
    prefill_tps: float = 0.0     # prompt processing throughput
    decode_tps: float = 0.0      # generation throughput
    ok: bool = False
    error: str = ""


_BENCH_PROMPT = ("Summarize the following in one sentence. " + ("data " * 96)).strip()


def micro_benchmark(llm: LLMBackend, label: str,
                    decode_tokens: int = 32) -> BenchResult:
    """~5s benchmark: one prefill-heavy call, one decode-heavy call.

    Deliberately crude — we only need to ORDER candidates, not publish
    numbers. Never raises; a failed candidate is simply not selected.
    """
    res = BenchResult(label=label)
    try:
        n_prompt = llm.count_tokens(_BENCH_PROMPT)
    except Exception:
        n_prompt = max(1, len(_BENCH_PROMPT) // 4)

    def _count(text: str) -> int:
        try:
            return max(1, llm.count_tokens(text))
        except Exception:
            return max(1, len(text) // 4)

    try:
        msgs = [Message(role="user", content=_BENCH_PROMPT)]

        # ── prefill: the COLD call, before anything is cached ──────────────
        t0 = time.perf_counter()
        llm.generate(msgs, SamplingParams(max_tokens=1, temperature=0.0, seed=0))
        t_cold = max(time.perf_counter() - t0, 1e-6)
        res.prefill_tps = n_prompt / t_cold

        # ── decode: the SLOPE between two warm calls ───────────────────────
        #
        # This was `t_decode = max(t_total - t_prefill, 1e-6)`, subtracting a
        # cold-call duration from a warm one. llama-server caches the prompt,
        # so the second call's prefill is nearly free and `t_total < t_cold`
        # is the normal case, not the exception -- the clamp then yielded
        # `n_out / 1e-6`. A backend with 0.40s/0.35s calls scored
        # decode_tps = 12,000,000 while a genuinely faster one scored 60, and
        # `probe()` pinned the slow one. The cache made a worse backend look
        # five orders of magnitude better.
        #
        # Two warm calls of different lengths cancel the prefill instead of
        # estimating it: the slope between them is decode cost per token.
        short_n = max(1, decode_tokens // 4)
        t0 = time.perf_counter()
        out_short = llm.generate(msgs, SamplingParams(
            max_tokens=short_n, temperature=0.0, seed=0))
        t_short = time.perf_counter() - t0

        t0 = time.perf_counter()
        out_long = llm.generate(msgs, SamplingParams(
            max_tokens=decode_tokens, temperature=0.0, seed=0))
        t_long = time.perf_counter() - t0

        n_short, n_long = _count(out_short), _count(out_long)
        d_tokens = n_long - n_short
        d_time = t_long - t_short

        if d_tokens > 0 and d_time > 0:
            res.decode_tps = d_tokens / d_time
            res.ok = True
        else:
            # Refuse to guess. A non-positive slope means the two calls are
            # indistinguishable -- the model stopped early, hit a cache, or
            # the timer resolution swamped the difference. Reporting 0.0 and
            # ok=False keeps this candidate out of the decode ranking
            # instead of letting noise win it.
            res.decode_tps = 0.0
            res.error = (
                f"decode slope not measurable: {n_short}->{n_long} tokens in "
                f"{t_short:.4f}s->{t_long:.4f}s (need both to increase)")
    except Exception as exc:
        res.error = f"{type(exc).__name__}: {exc}"
    return res


# ---------------------------------------------------------------------------
# Selection + cache
# ---------------------------------------------------------------------------

@dataclass
class ProbeResult:
    version: int
    fingerprint: str
    hardware: dict
    # Winner per workload — this is the whole point of measuring.
    prefill_backend: str = "cpu"
    decode_backend: str = "cpu"
    benchmarks: list[dict] = field(default_factory=list)
    measured: bool = False

    def banner(self) -> str:
        mode = "measured" if self.measured else "assumed"
        return (f"backends [{mode}]  prefill={self.prefill_backend}  "
                f"decode={self.decode_backend}")


def _cache_path(cache_dir: str | os.PathLike | None) -> Path:
    base = Path(cache_dir) if cache_dir else Path(
        os.environ.get("GENESIS_HOME", Path.home() / ".genesis"))
    base.mkdir(parents=True, exist_ok=True)
    return base / _CACHE_NAME


def load_cached(fingerprint: str,
                cache_dir: str | os.PathLike | None = None) -> ProbeResult | None:
    path = _cache_path(cache_dir)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    # Valid JSON that is not an object used to reach `data.get(...)` and
    # raise AttributeError straight out of `probe()` -- a cache file
    # containing `null`, `[1,2]` or `"hello"` took the whole startup down.
    # A cache is an optimization; a corrupt one must degrade to "no cache".
    if not isinstance(data, dict):
        return None
    if (data.get("version") != _PROBE_VERSION
            or data.get("fingerprint") != fingerprint):
        return None                       # hardware or driver changed
    # `ProbeResult(**data)` did no type checking, so
    # `{"prefill_backend": 123, "benchmarks": "nope"}` was accepted verbatim
    # and the bad types surfaced somewhere far from here.
    expected = {
        "version": int, "fingerprint": str, "hardware": dict,
        "prefill_backend": str, "decode_backend": str,
        "benchmarks": list, "measured": bool,
    }
    for key, kind in expected.items():
        if key in data and not isinstance(data[key], kind):
            return None
    if set(data) - set(expected):
        return None                       # unknown keys: not ours, or stale
    try:
        return ProbeResult(**data)
    except TypeError:
        return None


def save_cached(result: ProbeResult,
                cache_dir: str | os.PathLike | None = None) -> None:
    """Write the cache atomically.

    A partial write leaves JSON that parses as far as it goes, and the
    previous direct `write_text` could be interrupted mid-file. Write to a
    sibling temp file and rename, which is atomic on every platform we run
    on.
    """
    path = _cache_path(cache_dir)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(asdict(result), indent=2))
        os.replace(tmp, path)
    except Exception:
        pass                              # cache is an optimization, never required
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def probe(candidates: dict[str, LLMBackend] | None = None,
          cache_dir: str | os.PathLike | None = None,
          force: bool = False) -> ProbeResult:
    """Detect hardware, then benchmark any provided candidate backends.

    `candidates` maps a runtime label ("rocm", "vulkan") to a live LLMBackend
    already pointed at a server built with that runtime. With no candidates
    the result is detection-only (`measured=False`) and falls back to the
    declarative preference order.
    """
    hw = detect_hardware()

    if not force:
        cached = load_cached(hw.fingerprint, cache_dir)
        # An UNMEASURED cached result is not an answer, it is a record that
        # measuring did not happen. Returning it regardless meant one
        # transient outage -- a server not yet up when the first probe ran --
        # pinned `measured=False` forever: every later probe short-circuited
        # on the cache and never benchmarked again without `force=True`.
        # Re-measure whenever candidates are available to measure WITH.
        if cached is not None and (cached.measured or not candidates):
            return cached

    ranked = preference_order(hw.runtimes)
    result = ProbeResult(
        version=_PROBE_VERSION,
        fingerprint=hw.fingerprint,
        hardware=asdict(hw),
        prefill_backend=ranked[0] if ranked else "cpu",
        decode_backend=ranked[0] if ranked else "cpu",
    )

    if candidates:
        benches = [micro_benchmark(be, label) for label, be in candidates.items()]
        result.benchmarks = [asdict(b) for b in benches]
        good = [b for b in benches if b.ok]
        if good:
            result.prefill_backend = max(good, key=lambda b: b.prefill_tps).label
            result.decode_backend = max(good, key=lambda b: b.decode_tps).label
            result.measured = True

    # Do not persist a failed measurement. Caching it is what turned a
    # momentary outage into a permanent one; the fallback order is still
    # returned to the caller, it just is not written down as if it had been
    # measured.
    if result.measured or not candidates:
        save_cached(result, cache_dir)
    return result
