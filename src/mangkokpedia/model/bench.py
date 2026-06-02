"""``model.bench`` — p95 inference-latency benchmark.

Implements the protocol from the design's
"Performance Measurement Methodology" section against a released model
artifact directory:

1. Pin the runtime to a deterministic, single-thread configuration:
   ``torch.set_num_threads(1)`` + ``torch.set_grad_enabled(False)``.
2. Build a deterministic 224×224×3 input tensor seeded from
   ``metadata.version`` so the same artifact always benchmarks against
   the same payload.
3. Run ``--warmup`` warm-up iterations whose timings are discarded
   (defaults to 10) — these absorb JIT, cuDNN/cuBLAS, and lazy-init
   costs that would otherwise dominate the first sample.
4. Run ``--iters`` timed iterations (defaults to 100), measuring only
   the forward pass + softmax with ``time.perf_counter()``. This is
   the same window as ``inference_ms`` in the runtime API so a
   regression in either is comparable.
5. Compute p50/p95/p99 with ``numpy.percentile`` (linear interpolation,
   numpy's default) and capture host environment fields for
   reproducibility (Requirement 10.8).
6. Atomically write ``bench.json`` (temp file + ``os.replace``) and
   exit with code ``3`` when ``p95 >= --p95-budget-ms`` (Requirement
   10.4) so CI can gate releases.

Invocation::

    python -m mangkokpedia.model.bench --model models/<version>/

The bench bypasses ``Classifier.predict`` preprocessing (which expects
a ``PIL.Image``) and runs the synthetic tensor directly through the
underlying ``nn.Module`` forward + softmax. This matches the
``inference_ms`` window from the runtime classifier exactly.

Synthetic input choice
----------------------
The task specifies a deterministic 1×3×224×224 float32 tensor in the
[0, 1] range. We hash ``metadata.version`` with SHA-256 and use the
first 32 bits as a seed for ``numpy.random.RandomState``; that RNG
draws from ``N(0, 1)`` and the result is clipped to ``[0, 1]``. This
keeps the payload stable per-version while exercising the full
forward path; using ``Normalize`` on a generated uint8 array would add
a torchvision dependency on the bench hot path without changing what
the model actually sees in float space.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mangkokpedia.model.predictor import Classifier

__all__ = (
    "main",
    "run_benchmark",
    "BenchmarkReport",
    "DEFAULT_WARMUP",
    "DEFAULT_ITERS",
    "DEFAULT_P95_BUDGET_MS",
    "EXIT_BUDGET_EXCEEDED",
)


DEFAULT_WARMUP: int = 10
DEFAULT_ITERS: int = 100
DEFAULT_P95_BUDGET_MS: float = 200.0
EXIT_BUDGET_EXCEEDED: int = 3


@dataclass(frozen=True)
class BenchmarkReport:
    """In-memory representation of ``bench.json``.

    ``samples_ms`` carries every timed iteration in millisecond units so
    the published artifact is fully auditable: a reviewer can re-derive
    p50/p95/p99 from the raw samples without re-running the benchmark.
    """

    model_version: str
    warmup: int
    iters: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    samples_ms: tuple[float, ...]
    environment: dict[str, Any]


# --- Environment capture -----------------------------------------------------


def _detect_cpu_model() -> str:
    """Best-effort CPU model string.

    Tries, in order: ``platform.processor()``, ``/proc/cpuinfo`` on
    Linux, ``sysctl -n machdep.cpu.brand_string`` on Darwin. Returns
    ``"unknown"`` on every failure path so the report still serializes.
    """

    proc = platform.processor()
    if proc:
        return proc

    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        _, _, value = line.partition(":")
                        value = value.strip()
                        if value:
                            return value
        except OSError:
            pass
    elif system == "Darwin":
        try:
            output = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
            )
            value = output.decode("utf-8", errors="replace").strip()
            if value:
                return value
        except (OSError, subprocess.CalledProcessError):
            pass

    return "unknown"


def _detect_ram_bytes() -> int | None:
    """Best-effort total physical memory in bytes.

    Tries POSIX ``sysconf`` (Linux), ``sysctl -n hw.memsize`` (Darwin),
    and ``/proc/meminfo`` ``MemTotal`` as fallbacks. Returns ``None``
    when the host can't be probed without an external dependency — the
    JSON report serializes that as ``null`` so the field is always
    present.
    """

    # POSIX sysconf — works on most Linuxes; raises ValueError for
    # unknown names on macOS.
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages)
    except (ValueError, OSError, AttributeError):
        pass

    system = platform.system()
    if system == "Darwin":
        try:
            output = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL
            )
            value = output.decode("utf-8", errors="replace").strip()
            if value.isdigit():
                return int(value)
        except (OSError, subprocess.CalledProcessError):
            pass
    elif system == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        match = re.search(r"(\d+)\s*kB", line)
                        if match is not None:
                            return int(match.group(1)) * 1024
        except OSError:
            pass

    return None


def _capture_environment() -> dict[str, Any]:
    """Collect the per-host fields required by Requirement 10.8."""

    return {
        "cpu_model": _detect_cpu_model(),
        "logical_cores": os.cpu_count(),
        "ram_bytes": _detect_ram_bytes(),
        "os": f"{platform.system()} {platform.release()}".strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }


# --- Benchmark core ----------------------------------------------------------


def _seed_from_version(version: str) -> int:
    """Derive a deterministic 32-bit seed from a version string.

    Hashing is purely for distribution (different versions → different
    payloads); the security of SHA-256 isn't relied on here.
    """

    digest = hashlib.sha256(version.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _build_synthetic_input(version: str) -> torch.Tensor:
    """Return a deterministic 1×3×224×224 float32 tensor in [0, 1].

    Seeds ``numpy.random.RandomState`` with the first 32 bits of
    ``sha256(version)`` and draws from ``N(0, 1)`` clipped to [0, 1].
    The same ``version`` always produces byte-identical bytes, so two
    bench runs against the same artifact compare apples-to-apples.
    """

    seed = _seed_from_version(version)
    rng = np.random.RandomState(seed)
    array = rng.normal(0.0, 1.0, size=(1, 3, 224, 224)).clip(0.0, 1.0).astype(np.float32)
    return torch.from_numpy(array)


def _time_forward_softmax(
    model: torch.nn.Module, tensor: torch.Tensor
) -> float:
    """Time a single forward + softmax pass in milliseconds.

    Wraps ``time.perf_counter()`` around exactly the same window the
    runtime ``Classifier.predict`` measures so that bench numbers are
    directly comparable to ``inference_ms`` in production responses.
    """

    start = time.perf_counter()
    logits = model(tensor)
    torch.softmax(logits, dim=-1)
    end = time.perf_counter()
    return (end - start) * 1000.0


def run_benchmark(
    classifier: Classifier,
    *,
    warmup: int,
    iters: int,
) -> BenchmarkReport:
    """Run the bench protocol against a loaded ``Classifier``.

    Pure function over the classifier and run parameters; does no I/O.
    Callers (the CLI ``main`` and tests) own writing the report to
    disk and exit-code mapping.
    """

    if warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {warmup}")
    if iters < 1:
        raise ValueError(f"--iters must be >= 1, got {iters}")

    tensor = _build_synthetic_input(classifier.model_version)

    model = classifier.model
    model.eval()

    # Warm-ups absorb lazy initialization; their timings are discarded.
    for _ in range(warmup):
        _time_forward_softmax(model, tensor)

    samples = [_time_forward_softmax(model, tensor) for _ in range(iters)]

    # ``numpy.percentile`` (linear interpolation) is stable across
    # platforms and matches the design's percentile definition.
    p50 = float(np.percentile(samples, 50))
    p95 = float(np.percentile(samples, 95))
    p99 = float(np.percentile(samples, 99))

    return BenchmarkReport(
        model_version=classifier.model_version,
        warmup=warmup,
        iters=iters,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        samples_ms=tuple(samples),
        environment=_capture_environment(),
    )


# --- Serialization -----------------------------------------------------------


def _report_to_dict(report: BenchmarkReport) -> dict[str, Any]:
    return {
        "model_version": report.model_version,
        "warmup": report.warmup,
        "iters": report.iters,
        "p50_ms": report.p50_ms,
        "p95_ms": report.p95_ms,
        "p99_ms": report.p99_ms,
        "samples_ms": list(report.samples_ms),
        "environment": dict(report.environment),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` atomically.

    Writes to a sibling temp file then ``os.replace``-s into place so a
    crash mid-write never leaves a half-written ``bench.json`` around.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_path_str = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_path_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except Exception:
        # Clean up the temp file on any failure path so partial state
        # doesn't accumulate alongside the artifact.
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# --- CLI ---------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mangkokpedia.model.bench",
        description=(
            "Run the p95 inference-latency benchmark against a released "
            "model artifact and write bench.json."
        ),
    )
    parser.add_argument(
        "--model",
        "--model-dir",
        dest="model_dir",
        type=Path,
        required=True,
        help="Path to the model artifact directory (e.g. models/v1.2.3/).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=(
            "Number of warm-up iterations whose timings are discarded "
            f"(default: {DEFAULT_WARMUP})."
        ),
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=DEFAULT_ITERS,
        help=(
            "Number of timed iterations to feed into p50/p95/p99 "
            f"(default: {DEFAULT_ITERS})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Destination for the benchmark report. Defaults to "
            "<model_dir>/bench.json."
        ),
    )
    parser.add_argument(
        "--p95-budget-ms",
        dest="p95_budget_ms",
        type=float,
        default=DEFAULT_P95_BUDGET_MS,
        help=(
            "Exit non-zero if p95 latency in ms is greater than or equal "
            f"to this value (default: {DEFAULT_P95_BUDGET_MS})."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns the process exit code.

    Returns 0 when the benchmark completes and ``p95 < --p95-budget-ms``;
    returns ``EXIT_BUDGET_EXCEEDED`` (3) when ``p95 >=`` the budget so
    CI can distinguish a budget regression from a generic crash. Other
    failure modes (artifact-load errors, I/O errors) propagate as
    unhandled exceptions which surface to the user as a non-zero exit.
    """

    args = _build_parser().parse_args(argv)

    # Pin runtime to the documented configuration before loading the
    # classifier so the very first forward pass is single-threaded.
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    model_dir: Path = args.model_dir
    output_path: Path = args.output or (model_dir / "bench.json")

    classifier = Classifier.load(model_dir)

    report = run_benchmark(
        classifier,
        warmup=args.warmup,
        iters=args.iters,
    )

    _atomic_write_json(output_path, _report_to_dict(report))

    budget_ms = float(args.p95_budget_ms)
    passed = report.p95_ms < budget_ms
    summary = (
        f"bench: model_version={report.model_version} "
        f"warmup={report.warmup} "
        f"iters={report.iters} "
        f"p50={report.p50_ms:.2f}ms "
        f"p95={report.p95_ms:.2f}ms "
        f"p99={report.p99_ms:.2f}ms "
        f"budget={budget_ms:.2f}ms "
        f"-> {'PASS' if passed else 'FAIL'} "
        f"(written to {output_path})"
    )
    print(summary)

    if not passed:
        print(
            f"error: p95 {report.p95_ms:.2f}ms >= budget "
            f"{budget_ms:.2f}ms (Requirement 10.4)",
            file=sys.stderr,
        )
        return EXIT_BUDGET_EXCEEDED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
