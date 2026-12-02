import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sucor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("SUCOR_N_CPUS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)


def test_cpu_budget_prefers_explicit_request(monkeypatch):
    monkeypatch.setenv("SUCOR_N_CPUS", "3")
    assert sucor.cpu_budget() == 3


def test_cpu_budget_rejects_nonpositive(monkeypatch):
    monkeypatch.setenv("SUCOR_N_CPUS", "0")
    with pytest.raises(ValueError):
        sucor.cpu_budget()


def test_available_cpus_respects_affinity(monkeypatch):
    # A SLURM/taskset-restricted process sees the whole machine in os.cpu_count().
    monkeypatch.setattr(sucor.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    monkeypatch.setattr(sucor, "_cgroup_cpu_quota", lambda: None)
    assert sucor.available_cpus() == 2
    assert sucor.cpu_budget() == 2


def test_available_cpus_capped_by_slurm_cpus_per_task(monkeypatch):
    # A SLURM install without core binding leaves the affinity mask at the whole node.
    monkeypatch.setattr(sucor.os, "sched_getaffinity", lambda pid: set(range(128)),
                        raising=False)
    monkeypatch.setattr(sucor, "_cgroup_cpu_quota", lambda: None)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    assert sucor.available_cpus() == 8


def test_available_cpus_respects_container_quota(monkeypatch):
    # docker --cpus sets a CFS quota without narrowing the affinity mask.
    monkeypatch.setattr(sucor.os, "sched_getaffinity", lambda pid: set(range(16)),
                        raising=False)
    monkeypatch.setattr(sucor, "_cgroup_cpu_quota", lambda: 3)
    assert sucor.available_cpus() == 3


def test_plan_workers_default_cap_and_explicit_override(monkeypatch):
    monkeypatch.setattr(sucor, "available_cpus", lambda: 64)
    monkeypatch.setattr(sucor, "_available_memory_gb", lambda: 1e6)
    n, _, _ = sucor._plan_workers(1000, np.float32, 10)
    assert n == 8                                   # unchanged default cap
    monkeypatch.setenv("SUCOR_N_CPUS", "20")
    n, _, _ = sucor._plan_workers(1000, np.float32, 10)
    assert n == 20                                  # explicit request lifts it


def test_apply_field_to_4d_independent_of_cpu_count(monkeypatch):
    rng = np.random.default_rng(0)
    shape = (20, 18, 6, 9)
    plus = rng.random(shape).astype(np.float32)
    minus = rng.random(shape).astype(np.float32)
    n = shape[0]
    field = np.moveaxis(0.7 * rng.standard_normal(shape[:3]), 0, -1)
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    out = {}
    for k in ("1", "4"):
        monkeypatch.setenv("SUCOR_N_CPUS", k)
        out[k] = sucor._apply_field_to_4d(plus, minus, field, 0, n, edges)
    assert np.array_equal(out["1"][0], out["4"][0])
    assert np.array_equal(out["1"][1], out["4"][1])
