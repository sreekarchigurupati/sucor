"""Run independent SuCor pairs concurrently without changing per-pair calculations.

Manifest: one JSON object per line with plus, minus, out_dir and optional args (a list
of additional single-pair CLI flags). Paths are relative to the manifest directory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


_RESERVED = ("--plus", "--minus", "--out-dir", "--n-cpus", "--device")


def load_manifest(path: Path) -> list[dict]:
    """Read the jobs of a manifest file, one per line, and check them."""
    jobs = []
    outputs = set()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        job = json.loads(line)
        if not isinstance(job, dict) or set(job) - {"plus", "minus", "out_dir", "args"} or not all(
            isinstance(job.get(key), str) and job[key] for key in ("plus", "minus", "out_dir")
        ):
            raise ValueError(f"line {line_no}: expected plus, minus, out_dir and optional args")
        args = job.get("args", [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError(f"line {line_no}: args must be a list of CLI strings")
        if any(arg == flag or arg.startswith(flag + "=") for arg in args for flag in _RESERVED):
            raise ValueError(f"line {line_no}: plus, minus, out_dir, n-cpus and device are set by the scheduler")
        job = {**job, "args": args}
        job["out_dir"] = (path.parent / job["out_dir"]).resolve()
        if job["out_dir"] in outputs or job["out_dir"].exists():
            raise ValueError(f"line {line_no}: output directory already exists or is reused: {job['out_dir']}")
        outputs.add(job["out_dir"])
        for key in ("plus", "minus"):
            if not (path.parent / job[key]).is_file():
                raise ValueError(f"line {line_no}: missing input {job[key]}")
        jobs.append(job)
    if not jobs:
        raise ValueError("manifest has no pairs")
    return jobs


def _input_bytes(job: dict, base: Path) -> int:
    """Size in memory of a job's input images, in bytes."""
    import nibabel as nib

    files = [job["plus"], job["minus"]]
    for index, flag in enumerate(job["args"]):
        if flag == "--bold" and index + 1 < len(job["args"]):
            files.append(job["args"][index + 1])
        elif flag.startswith("--bold="):
            files.append(flag.split("=", 1)[1])
    total = 0
    for filename in files:
        image = nib.load(str(base / filename))
        total += math.prod(image.shape) * image.get_data_dtype().itemsize
    return total


def physical_memory_gb() -> float:
    """Installed RAM, independent of reclaimable memory and current pressure."""
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)) / 2**30
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (AttributeError, OSError, ValueError):
        try:
            import psutil
            return psutil.virtual_memory().total / 2**30
        except ImportError as exc:
            raise ValueError("cannot determine total RAM; install psutil") from exc


def effective_memory_gb(total_gb: float, cpus: int, environ=None,
                        cgroup_root=Path("/sys/fs/cgroup")) -> float:
    """Cap installed RAM by this allocation's SLURM/cgroup memory limit."""
    environ = os.environ if environ is None else environ
    limits = [total_gb]
    for key, scale in (("SLURM_MEM_PER_NODE", 1), ("SLURM_MEM_PER_CPU", cpus)):
        try:
            megabytes = int(environ[key])
            if megabytes > 0:
                limits.append(megabytes * scale / 1024)
        except (KeyError, ValueError):
            pass
    for limit_file in ("memory.max", "memory/memory.limit_in_bytes"):
        try:
            limit = int((cgroup_root / limit_file).read_text().strip())
            if 0 < limit < 2**50:  # unlimited cgroup v1 sentinel
                limits.append(limit / 2**30)
                break
        except (OSError, ValueError):
            continue
    return min(limits)


def plan(jobs: list[dict], base: Path, cpus: int, memory_gb: float,
         max_jobs: int | None = None, threads: int | None = None,
         requested_jobs: int | None = None) -> tuple[int, int, float]:
    """Keep simultaneous workers within the CPU and allocated-RAM budgets."""
    # The measured b0 peak was about 2.2 GiB on a Mac; leave per-job and
    # system margins without wasting the space needed for a second worker.
    # Large 4-D series need proportionally more room for eddy intermediates.
    per_job_gb = max(2.5, max(_input_bytes(job, base) for job in jobs) * 8 / 2**30)
    memory_slots = int((memory_gb - 1.0) // per_job_gb)
    if memory_slots < 1:
        raise ValueError(f"one job needs >= {1.0 + per_job_gb:.1f} GiB; RAM budget is {memory_gb:.1f} GiB")
    if requested_jobs is not None:
        if requested_jobs > min(len(jobs), cpus):
            raise ValueError(f"{requested_jobs} jobs exceed {min(len(jobs), cpus)} pairs/CPUs")
        if requested_jobs > memory_slots:
            raise ValueError(f"{requested_jobs} jobs need >= {1.0 + requested_jobs * per_job_gb:.1f} GiB; "
                             f"RAM budget is {memory_gb:.1f} GiB")
        slots = requested_jobs
    else:
        slots = min(len(jobs), cpus, memory_slots)
        if max_jobs is not None:
            slots = min(slots, max_jobs)
    threads = threads if threads is not None else min(8, cpus // slots)
    if threads * slots > cpus:
        raise ValueError(f"{slots} jobs at {threads} threads exceed {cpus} available CPUs")
    return slots, threads, per_job_gb


def _run_job(job: dict, base: Path, threads: int) -> str:
    """Run one job as a ``sucor.py`` subprocess with ``threads`` CPUs."""
    out = job["out_dir"]
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ("SUCOR_N_CPUS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    tmp = Path(tempfile.mkdtemp(prefix=".sucor-batch-", dir=out.parent))
    try:
        cmd = [sys.executable, "-m", "sucor", "--plus", job["plus"], "--minus", job["minus"],
               "--out-dir", str(tmp), "--n-cpus", str(threads), *job["args"]]
        result = subprocess.run(cmd, cwd=base, env=env, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"{job['plus']}: SuCor exited {result.returncode}\n{result.stderr[-3000:]}")
        if out.exists():
            raise RuntimeError(f"output directory appeared during run: {out}")
        tmp.rename(out)
        return f"{job['plus']} -> {out}"
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Correct independent pairs with CPU/RAM-aware process scheduling")
    parser.add_argument("manifest", type=Path, help="JSONL with plus, minus, out_dir, optional args")
    parser.add_argument("--max-jobs", type=int, help="cap automatically selected simultaneous pairs")
    parser.add_argument("--jobs", type=int, help="run this many pairs concurrently, within the RAM allocation")
    parser.add_argument("--threads-per-job", type=int, help="set CPU threads per pair (default: split allocated CPUs)")
    parser.add_argument("--cpus", type=int, help="limit usable CPUs (default: process allocation)")
    parser.add_argument("--memory-gb", type=float, help="lower the total or allocated RAM budget in GiB")
    args = parser.parse_args(argv)
    if any(x is not None and x <= 0 for x in
           (args.max_jobs, args.jobs, args.threads_per_job, args.cpus, args.memory_gb)):
        parser.error("CPU, memory, jobs and thread limits must be positive")
    if args.jobs is not None and args.max_jobs is not None:
        parser.error("--jobs and --max-jobs are mutually exclusive")
    import sucor

    cpus = sucor.available_cpus()
    if args.cpus is not None:
        cpus = min(cpus, args.cpus)
    memory_gb = effective_memory_gb(physical_memory_gb(), cpus)
    if args.memory_gb is not None:
        memory_gb = min(memory_gb, args.memory_gb)
    manifest = args.manifest.resolve()
    try:
        jobs = load_manifest(manifest)
        slots, threads, estimate = plan(jobs, manifest.parent, cpus, memory_gb,
                                        args.max_jobs, args.threads_per_job, args.jobs)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(jobs)} pairs; {cpus} CPUs; {memory_gb:.1f} GiB RAM budget; "
          f"{slots} jobs x {threads} threads (>= {estimate:.1f} GiB/job)", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=slots) as pool:
        futures = {pool.submit(_run_job, job, manifest.parent, threads): job for job in jobs}
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as exc:
                failures.append(str(exc))
                print(f"FAILED: {exc}", file=sys.stderr, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
