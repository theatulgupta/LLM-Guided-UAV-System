"""Spawned-process peak memory measurement isolating per-configuration RSS."""

from __future__ import annotations

import multiprocessing as mp
import platform
from typing import Any


def _measure_child(
    model_bytes: bytes,
    compile_kwargs: dict[str, Any],
    feeds: dict[str, Any],
    runs: int,
    queue: Any,
) -> None:
    try:
        import resource

        from nnc.backends.ort_cpu import OrtCpuBackend

        backend = OrtCpuBackend()
        compiled = backend.compile(model_bytes, **compile_kwargs)
        for _ in range(max(1, int(runs))):
            backend.infer(compiled, feeds)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = peak / (1024.0 * 1024.0) if platform.system() == "Darwin" else peak / 1024.0
        queue.put({"ok": True, "peak_rss_mb": float(peak_mb)})
    except Exception as exc:  # noqa: BLE001
        queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def measure_peak_rss_isolated(
    model_bytes: bytes,
    compile_kwargs: dict[str, Any],
    feeds: dict[str, Any],
    *,
    runs: int = 5,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Measure isolated per-configuration peak RSS (MB) in a spawned child process."""
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_measure_child, args=(model_bytes, compile_kwargs, feeds, runs, queue))
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        return {"ok": False, "error": "timeout"}
    try:
        return queue.get_nowait()
    except Exception:  # noqa: BLE001
        return {"ok": False, "error": f"child exited with code {proc.exitcode}"}
