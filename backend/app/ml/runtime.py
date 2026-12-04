"""CPU budget for ONNX Runtime sessions.

``os.cpu_count()`` reports the host's cores, not the container's share. On serverless runtimes the
function may be limited by a cgroup CPU quota (e.g. 1 vCPU on a many-core host); creating more
intra-op threads than that only adds contention. Order of precedence:

1. ``INFERENCE_THREADS`` environment variable (explicit override);
2. the cgroup CPU quota (v2 ``cpu.max`` or v1 ``cpu.cfs_quota_us`` / ``cpu.cfs_period_us``);
3. the process CPU affinity;

capped at 4 (more threads give little for these small models).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

MAX_THREADS = 4


def _cgroup_quota(root: Path = Path("/sys/fs/cgroup")) -> float | None:
    try:
        v2 = root / "cpu.max"
        if v2.exists():
            quota, period = v2.read_text().split()[:2]
            return None if quota == "max" else int(quota) / int(period)
        q, p = root / "cpu" / "cpu.cfs_quota_us", root / "cpu" / "cpu.cfs_period_us"
        if q.exists() and p.exists():
            quota = int(q.read_text())
            return None if quota <= 0 else quota / int(p.read_text())
    except (OSError, ValueError):
        return None
    return None


def inference_threads(root: Path = Path("/sys/fs/cgroup")) -> int:
    env = os.environ.get("INFERENCE_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    quota = _cgroup_quota(root)
    if quota is not None:
        cpus = min(cpus, max(1, math.ceil(quota)))
    return max(1, min(MAX_THREADS, cpus))
