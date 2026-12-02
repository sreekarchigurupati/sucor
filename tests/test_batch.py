"""Batch jobs keep single-pair outputs unchanged and never publish failed jobs."""
import json
import subprocess
import sys

import nibabel as nib
import numpy as np
import pytest

import sucor
import sucor_batch


def _pairs(tmp_path):
    grid = np.indices((48, 40, 12), dtype=np.float64)
    x, y, z = [(axis - n / 2) / n for axis, n in zip(grid, (48, 40, 12), strict=True)]
    image = np.exp(-15 * (x*x + y*y + z*z)) * (1 + 0.1 * np.cos(9 * y))
    for index, scale in enumerate((1.0, 1.1)):
        for tag, shift in (("plus", 0), ("minus", 1)):
            array = np.roll(image * scale, shift, axis=0).astype(np.float32)
            nib.save(nib.Nifti1Image(array, np.eye(4)), tmp_path / f"{index}-{tag}.nii.gz")
    return [{"plus": f"{i}-plus.nii.gz", "minus": f"{i}-minus.nii.gz",
             "out_dir": f"batch-{i}", "args": ["--no-align-arms", "--pe-axis", "0"]} for i in range(2)]


def _manifest(tmp_path, jobs):
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps(job) + "\n" for job in jobs))
    return path


def test_plan_respects_memory_and_cpu_allocation(tmp_path):
    jobs = _pairs(tmp_path)
    assert sucor_batch.plan(jobs, tmp_path, 8, 6.8) == (2, 4, 2.5)
    assert sucor_batch.plan(jobs, tmp_path, 8, 5.9) == (1, 8, 2.5)
    assert sucor_batch.plan(jobs, tmp_path, 2, 8.5) == (2, 1, 2.5)
    with pytest.raises(ValueError, match="exceed"):
        sucor_batch.plan(jobs, tmp_path, 2, 8.5, threads=2)
    assert sucor_batch.plan(jobs, tmp_path, 8, 18.0) == (2, 4, 2.5)
    assert sucor_batch.plan(jobs, tmp_path, 8, 18.0, requested_jobs=2) == (2, 4, 2.5)
    assert sucor_batch.plan(jobs, tmp_path, 8, 18.0, threads=2,
                            requested_jobs=2) == (2, 2, 2.5)
    with pytest.raises(ValueError, match="RAM budget"):
        sucor_batch.plan(jobs, tmp_path, 8, 5.9, requested_jobs=2)
    with pytest.raises(ValueError, match="one job"):
        sucor_batch.plan(jobs, tmp_path, 8, 3.4)
    with pytest.raises(ValueError, match="exceed"):
        sucor_batch.plan(jobs, tmp_path, 8, 18.0, threads=5, requested_jobs=2)
    with pytest.raises(ValueError, match="pairs/CPUs"):
        sucor_batch.plan(jobs, tmp_path, 8, 18.0, requested_jobs=3)


def test_allocation_caps_total_host_memory(tmp_path):
    cgroup = tmp_path / "cgroup"
    cgroup.mkdir()
    (cgroup / "memory.max").write_text(str(16 * 2**30))
    (cgroup / "memory.current").write_text(str(12 * 2**30))
    assert sucor_batch.effective_memory_gb(
        482.0, 8, {"SLURM_MEM_PER_NODE": "49152"}, cgroup) == 16.0
    (cgroup / "memory.max").write_text("max")
    assert sucor_batch.effective_memory_gb(
        482.0, 8, {"SLURM_MEM_PER_NODE": "49152"}, cgroup) == 48.0
    assert sucor_batch.effective_memory_gb(
        482.0, 4, {"SLURM_MEM_PER_CPU": "2048"}, cgroup) == 8.0
    assert sucor_batch.effective_memory_gb(18.0, 8, {}, cgroup) == 18.0


def test_duplicate_or_preexisting_output_is_rejected(tmp_path):
    jobs = _pairs(tmp_path)
    jobs[1]["out_dir"] = jobs[0]["out_dir"]
    with pytest.raises(ValueError, match="reused"):
        sucor_batch.load_manifest(_manifest(tmp_path, jobs))
    jobs[1]["out_dir"] = "batch-1"
    (tmp_path / "batch-1").mkdir()
    with pytest.raises(ValueError, match="exists"):
        sucor_batch.load_manifest(_manifest(tmp_path, jobs))


def test_parallel_results_match_serial_and_failed_job_is_not_published(tmp_path, monkeypatch, capsys):
    jobs = _pairs(tmp_path)
    for i, job in enumerate(jobs):
        completed = subprocess.run([
            sys.executable, "-m", "sucor", "--plus", job["plus"], "--minus", job["minus"],
            "--out-dir", f"serial-{i}", "--n-cpus", "1", *job["args"]
        ], cwd=tmp_path, capture_output=True, text=True, timeout=180)
        assert completed.returncode == 0, completed.stderr[-1000:]
    monkeypatch.setattr(sucor, "available_cpus", lambda: 8)
    monkeypatch.setattr(sucor_batch, "physical_memory_gb", lambda: 18.0)
    monkeypatch.setattr(sucor, "_available_memory_gb",
                        lambda: pytest.fail("currently free RAM must not cap the batch"))
    assert sucor_batch.main([str(_manifest(tmp_path, jobs)),
                             "--jobs", "2", "--threads-per-job", "4"]) == 0
    result = capsys.readouterr()
    assert "2 jobs x 4 threads" in result.out
    assert "18.0 GiB RAM budget" in result.out
    for i in range(2):
        for name in (f"{i}-plus_corrected.nii.gz", f"{i}-minus_corrected.nii.gz",
                     f"{i}-plus_field.nii.gz", f"{i}-plus_jacobian.nii.gz"):
            a = np.asarray(nib.load(tmp_path / f"serial-{i}" / name).dataobj)
            b = np.asarray(nib.load(tmp_path / f"batch-{i}" / name).dataobj)
            assert a.tobytes() == b.tobytes(), (i, name)
    with pytest.raises(SystemExit, match="2"):
        sucor_batch.main([str(_manifest(tmp_path, [dict(jobs[0], out_dir="invalid")])),
                          "--jobs", "2"])
    bad = [dict(jobs[0], out_dir="failed", args=["--mode", "fmri"])]
    assert sucor_batch.main([str(_manifest(tmp_path, bad))]) == 1
    assert not (tmp_path / "failed").exists()
