"""Hardware telemetry during benchmarking (tegrastats on Jetson or Linux sysfs/procfs)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any

from compiler.config import get_settings

_TEGRA_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_TEGRA_GPU = re.compile(r"GR3D_FREQ (\d+)%(?:@\[?(\d+)\]?)?")
_TEGRA_TEMP = re.compile(r"([A-Za-z0-9_]+)@(-?[\d.]+)C")
_TEGRA_POWER = re.compile(r"\b(VDD_[A-Z0-9_]+|VIN_[A-Z0-9_]+|POM_[A-Z0-9_]+|VDD_IN)\s+(\d+)mW")
_TEGRA_CPU = re.compile(r"CPU \[([^\]]*)\]")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _throttle_thresholds() -> tuple[float, float]:
    cfg = get_settings().telemetry
    temp_c = float(os.environ.get("NNC_THROTTLE_TEMP_C", str(cfg.throttle_temp_c)))
    freq_drop = float(os.environ.get("NNC_THROTTLE_FREQ_DROP", str(cfg.throttle_freq_drop)))
    return temp_c, freq_drop


def read_temperatures_c() -> dict[str, float]:
    """Read Linux thermal zone temperatures in Celsius."""
    temps: dict[str, float] = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        raw = _read_text(zone / "temp")
        kind = _read_text(zone / "type") or zone.name
        if raw and raw.lstrip("-").isdigit():
            val = int(raw) / 1000.0
            if -40.0 < val < 150.0:
                temps[kind] = val
    return temps


def read_cpu_freqs_mhz() -> list[float]:
    """Read per-core CPU frequencies in MHz from sysfs cpufreq, falling back to /proc/cpuinfo."""
    freqs: list[float] = []
    for path in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
        raw = _read_text(path)
        if raw and raw.isdigit():
            freqs.append(int(raw) / 1000.0)
    if freqs:
        return freqs
    cpuinfo = _read_text(Path("/proc/cpuinfo"))
    if cpuinfo:
        for line in cpuinfo.splitlines():
            if line.lower().startswith("cpu mhz"):
                try:
                    freqs.append(float(line.split(":", 1)[1].strip()))
                except ValueError:
                    continue
    return freqs


def read_mem_used_mb() -> float | None:
    """Read host RAM usage (MemTotal - MemAvailable) in MB from /proc/meminfo."""
    raw = _read_text(Path("/proc/meminfo"))
    if not raw:
        return None
    vals: dict[str, int] = {}
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            vals[parts[0].rstrip(":")] = int(parts[1])
    if "MemTotal" in vals and "MemAvailable" in vals:
        return (vals["MemTotal"] - vals["MemAvailable"]) / 1024.0
    return None


def host_load_snapshot() -> dict[str, Any]:
    """Capture point-in-time host load averages, CPU frequencies, temperatures, and memory."""
    loadavg: list[float] | None = None
    if hasattr(os, "getloadavg"):
        try:
            loadavg = [round(float(x), 4) for x in os.getloadavg()]
        except OSError:
            loadavg = None
    freqs = read_cpu_freqs_mhz()
    temps = read_temperatures_c()
    affinity = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except OSError:
            affinity = None
    mean_freq = round(sum(freqs) / len(freqs), 2) if freqs else None
    return {
        "loadavg": loadavg,
        "loadavg_1m": loadavg[0] if loadavg else None,
        "loadavg_5m": loadavg[1] if loadavg else None,
        "loadavg_15m": loadavg[2] if loadavg else None,
        "cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "cpu_freq_mhz": mean_freq,
        "cpu_freq_mhz_mean": mean_freq,
        "cpu_freq_mhz_min": min(freqs) if freqs else None,
        "max_temp_c": max(temps.values()) if temps else None,
        "mem_used_mb": read_mem_used_mb(),
        "measured_at": time.time(),
    }


def parse_tegrastats_line(line: str) -> dict[str, Any]:
    """Parse a single line of NVIDIA tegrastats output into structured metrics."""
    out: dict[str, Any] = {}
    if match := _TEGRA_RAM.search(line):
        out["ram_used_mb"] = float(match.group(1))
        out["ram_total_mb"] = float(match.group(2))
    if match := _TEGRA_GPU.search(line):
        out["gpu_util_pct"] = float(match.group(1))
        if match.group(2):
            out["gpu_freq_mhz"] = float(match.group(2))
    temps = {
        k: float(v)
        for k, v in _TEGRA_TEMP.findall(line)
        if k.lower() != "cpu_freq" and -40.0 < float(v) < 150.0
    }
    if temps:
        out["temps_c"] = temps
    rails = {k: float(v) / 1000.0 for k, v in _TEGRA_POWER.findall(line)}
    if rails:
        out["rails_w"] = rails
        total = rails.get("VDD_IN") or rails.get("POM_5V_IN") or rails.get("VIN_SYS_5V0")
        out["power_w"] = total if total is not None else sum(rails.values())
    if match := _TEGRA_CPU.search(line):
        freqs = []
        for core in match.group(1).split(","):
            if fm := re.search(r"@(\d+)", core):
                freqs.append(float(fm.group(1)))
        if freqs:
            out["cpu_freq_mhz"] = freqs
    return out


def summarize_samples(samples: list[dict[str, Any]], *, source: str) -> dict[str, Any]:
    """Aggregate raw telemetry samples and flag thermal or clock throttling."""
    throttle_temp_c, throttle_freq_drop = _throttle_thresholds()
    temps = [max(s["temps_c"].values()) for s in samples if s.get("temps_c")]
    power = [float(s["power_w"]) for s in samples if isinstance(s.get("power_w"), (int, float))]
    ram = [float(s["ram_used_mb"]) for s in samples if isinstance(s.get("ram_used_mb"), (int, float))]
    gpu = [float(s["gpu_util_pct"]) for s in samples if isinstance(s.get("gpu_util_pct"), (int, float))]
    cpu_means = [sum(s["cpu_freq_mhz"]) / len(s["cpu_freq_mhz"]) for s in samples if s.get("cpu_freq_mhz")]
    throttled: bool | None = None
    reasons: list[str] = []
    if temps:
        throttled = False
        if max(temps) >= throttle_temp_c:
            throttled = True
            reasons.append(f"temp>={throttle_temp_c}C")
    if len(cpu_means) >= 3:
        throttled = bool(throttled)
        peak = max(cpu_means)
        if peak > 0 and min(cpu_means) < (1.0 - throttle_freq_drop) * peak:
            throttled = True
            reasons.append(f"cpu_freq_drop>{int(throttle_freq_drop * 100)}%")
    return {
        "source": source,
        "samples": len(samples),
        "max_temp_c": max(temps) if temps else None,
        "mean_temp_c": (sum(temps) / len(temps)) if temps else None,
        "mean_power_w": (sum(power) / len(power)) if power else None,
        "max_power_w": max(power) if power else None,
        "energy_proxy_j_per_s": (sum(power) / len(power)) if power else None,
        "peak_ram_mb": max(ram) if ram else None,
        "gpu_util_pct": (sum(gpu) / len(gpu)) if gpu else None,
        "cpu_freq_mhz_min": min(cpu_means) if cpu_means else None,
        "cpu_freq_mhz_max": max(cpu_means) if cpu_means else None,
        "throttled": throttled,
        "throttle_reasons": reasons,
    }


@dataclass
class TelemetrySampler:
    """Context manager sampling host or Jetson telemetry during timed benchmark execution."""

    interval_s: float | None = None
    source: str | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _proc: subprocess.Popen[str] | None = None
    active_source: str = "off"

    def __post_init__(self) -> None:
        cfg = get_settings().telemetry
        if self.interval_s is None:
            self.interval_s = cfg.interval_s
        if self.source is None:
            self.source = cfg.source

    def __enter__(self) -> "TelemetrySampler":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        _ = exc
        self.stop()

    def start(self) -> None:
        """Start background polling via tegrastats or sysfs unless source is 'off'."""
        if self.source == "off":
            self.active_source = "off"
            return
        interval = float(self.interval_s or 0.25)
        use_tegra = self.source == "tegrastats" or (self.source == "auto" and shutil.which("tegrastats") is not None)
        self._stop.clear()
        if use_tegra:
            try:
                self._proc = subprocess.Popen(
                    ["tegrastats", "--interval", str(max(100, int(interval * 1000)))],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
                self.active_source = "tegrastats"
                self._thread = threading.Thread(target=self._read_tegra, daemon=True)
                self._thread.start()
                return
            except OSError:
                self._proc = None
        self.active_source = "sysfs"
        self._thread = threading.Thread(target=self._poll_sysfs, daemon=True)
        self._thread.start()

    def _read_tegra(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            parsed = parse_tegrastats_line(line)
            if parsed:
                parsed["t"] = time.time()
                self.samples.append(parsed)

    def _poll_sysfs(self) -> None:
        interval = float(self.interval_s or 0.25)
        while not self._stop.is_set():
            self.samples.append(
                {
                    "t": time.time(),
                    "temps_c": read_temperatures_c(),
                    "cpu_freq_mhz": read_cpu_freqs_mhz(),
                    "ram_used_mb": read_mem_used_mb(),
                }
            )
            self._stop.wait(interval)

    def stop(self) -> None:
        """Signal sampler shutdown and join background workers cleanly."""
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                try:
                    self._proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        """Return aggregated metrics and throttling status across collected samples."""
        return summarize_samples(self.samples, source=self.active_source)
