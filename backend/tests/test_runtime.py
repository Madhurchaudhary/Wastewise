from pathlib import Path

from app.ml.runtime import inference_threads


def _cg(tmp_path: Path, text: str) -> Path:
    (tmp_path / "cpu.max").write_text(text)
    return tmp_path


def test_cgroup_quota_limits_threads(tmp_path, monkeypatch):
    monkeypatch.delenv("INFERENCE_THREADS", raising=False)
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(16)), raising=False)
    assert inference_threads(_cg(tmp_path, "100000 100000\n")) == 1
    assert inference_threads(_cg(tmp_path, "150000 100000\n")) == 2
    assert inference_threads(_cg(tmp_path, "max 100000\n")) == 4   # unlimited quota -> capped at 4


def test_env_override_and_affinity(tmp_path, monkeypatch):
    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: {0, 1}, raising=False)
    monkeypatch.delenv("INFERENCE_THREADS", raising=False)
    assert inference_threads(tmp_path) == 2                      # no cgroup files -> affinity
    monkeypatch.setenv("INFERENCE_THREADS", "3")
    assert inference_threads(_cg(tmp_path, "100000 100000\n")) == 3
