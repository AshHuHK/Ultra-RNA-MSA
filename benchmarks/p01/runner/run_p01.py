#!/usr/bin/env python3
"""
P01 Unified Runner for Target I (Infernal-GPU) and Target R (rMSA).
Owned by AGY; outputs raw artifacts + `run_manifest.json` for Codex #1's independent
differential comparator (`rmsa/p01/comparator/`).

Design guarantees:
- Strictly unmodified A0 execution (fresh output dir, fresh process, external monotonic clock).
- Optional A1 mode uses external line-buffered stdout timestamp capture ONLY (zero changes to
  rMSA.pl or infernal-gpu arguments, branches, threads, or outputs).
- Captures before/after cgroup v2 `cpu.stat` (throttling), `memory.current`/`memory.peak`,
  CPU affinity (`taskset -c 56-79`), and GPU 0 telemetry.
- Never silently skips failures; writes `DONE.ok` atomically only when exit_code == 0 and
  required outputs exist.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

RMSA_ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
A0_PYPKG = RMSA_ROOT / "builds/infernal-gpu-a0-installed/pypkg"
INF115_BIN = RMSA_ROOT / "assets/candidates/tools/infernal_1.1.5/binaries"
RMSA_PL = RMSA_ROOT / "repos/rMSA/rMSA.pl"
DEFAULT_CPUS = "56-79"


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_cgroup_stats() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    cg = Path("/sys/fs/cgroup")
    cpu_stat = cg / "cpu.stat"
    if cpu_stat.is_file():
        d = {}
        for ln in cpu_stat.read_text().splitlines():
            parts = ln.split()
            if len(parts) == 2:
                d[parts[0]] = int(parts[1])
        out["cpu_stat"] = d
    for name in ("cpu.max", "memory.current", "memory.peak", "memory.max"):
        p = cg / name
        if p.is_file():
            out[name] = p.read_text().strip()
    return out


def query_gpu0() -> Dict[str, Any]:
    try:
        s = subprocess.check_output(
            [
                "nvidia-smi", "-i", "0",
                "--query-gpu=name,driver_version,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        return {"raw": s}
    except Exception as exc:
        return {"error": repr(exc)}


def classify_rmsa_line(line: str) -> Optional[str]:
    s = line.strip()
    if s.startswith("===="):
        return f"stage:{s.strip('= ')}"
    if "cmscan " in s:
        return "cmd:cmscan"
    if "blastn " in s:
        return "cmd:blastn"
    if "blastdbcmd " in s:
        return "cmd:blastdbcmd"
    if "qnhmmer " in s:
        return "cmd:qnhmmer"
    if "cmbuild " in s:
        return "cmd:cmbuild"
    if "cmcalibrate " in s:
        return "cmd:cmcalibrate"
    if "qcmsearch " in s:
        if " -A " in s:
            return "cmd:qcmsearch_A"
        return "cmd:qcmsearch_db"
    if "hhfilter " in s:
        return "cmd:hhfilter"
    if "fastNf " in s:
        return "cmd:fastNf"
    if "trimBlastN " in s:
        return "cmd:trimBlastN"
    if "cd-hit-est" in s:
        return "cmd:cdhit"
    if "RNAfold " in s:
        return "cmd:RNAfold"
    if "plmc " in s:
        return "cmd:plmc"
    if "cp " in s and "db0to" in s:
        return "cmd:rfam_map_copy"
    if "zcat " in s and "db0to" in s:
        return "cmd:rfam_map_grep"
    if s.startswith("output ") and "as final MSA" in s:
        return f"exit:{s}"
    return None


def run_with_optional_timestamps(
    cmd: List[str],
    env: Dict[str, str],
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
    capture_events: bool,
) -> Dict[str, Any]:
    t0_ns = time.monotonic_ns()
    events: List[Dict[str, Any]] = []

    if not capture_events:
        with stdout_path.open("wb") as so, stderr_path.open("wb") as se:
            proc = subprocess.run(cmd, env=env, cwd=str(cwd), stdout=so, stderr=se)
        t1_ns = time.monotonic_ns()
        return {
            "exit_code": proc.returncode,
            "t0_mono_ns": t0_ns,
            "t1_mono_ns": t1_ns,
            "wall_s": (t1_ns - t0_ns) / 1e9,
            "events": events,
        }

    # A1 external line-buffered timestamp tee (stderr merged to separate file, stdout line-timed)
    # Note: stdbuf -oL flushes Perl/C stdout per line without altering computation.
    timed_cmd = ["stdbuf", "-oL", *cmd]
    with stdout_path.open("wb") as so, stderr_path.open("wb") as se:
        proc = subprocess.Popen(
            timed_cmd,
            env=env,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=se,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            now_ns = time.monotonic_ns()
            so.write(raw_line)
            so.flush()
            text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            tag = classify_rmsa_line(text)
            if tag:
                events.append({
                    "t_rel_s": round((now_ns - t0_ns) / 1e9, 6),
                    "mono_ns": now_ns,
                    "tag": tag,
                    "line": text[:300],
                })
        rc = proc.wait()
    t1_ns = time.monotonic_ns()
    # Compute step durations between consecutive cmd/stage events
    for i in range(len(events)):
        nxt = events[i + 1]["t_rel_s"] if i + 1 < len(events) else round((t1_ns - t0_ns) / 1e9, 6)
        events[i]["dt_to_next_s"] = round(nxt - events[i]["t_rel_s"], 6)

    return {
        "exit_code": rc,
        "t0_mono_ns": t0_ns,
        "t1_mono_ns": t1_ns,
        "wall_s": (t1_ns - t0_ns) / 1e9,
        "events": events,
    }


def cmd_run_i(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        raise SystemExit(f"ERROR: out_dir already exists (must be fresh): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    igpu_out = out_dir / "igpu_out"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env.pop("GPU_W2_NOFIX", None)
    env.pop("GPU_ONLY_ECMLI", None)
    env["PYTHONPATH"] = str(Path(args.pypkg).resolve())

    base_cmd = [
        "/usr/bin/python3", "-m", "infernal_gpu.cli", "search",
        "--cm-lib", str(Path(args.cm_lib).resolve()),
        "--n-models", str(args.n_models),
        "--fasta", str(Path(args.fasta).resolve()),
        "--infernal-bin", str(Path(args.infernal_bin).resolve()),
        "--parallel", str(args.parallel),
        "--jobs", str(args.jobs),
        "--poll-s", str(args.poll_s),
        "--out-dir", str(igpu_out),
    ]
    if args.cpus:
        cmd = ["taskset", "-c", args.cpus, *base_cmd]
    else:
        cmd = base_cmd

    cg_before = read_cgroup_stats()
    gpu_before = query_gpu0()
    res = run_with_optional_timestamps(
        cmd=cmd,
        env=env,
        cwd=out_dir,
        stdout_path=out_dir / "runner.stdout",
        stderr_path=out_dir / "runner.stderr",
        capture_events=False,
    )
    cg_after = read_cgroup_stats()
    gpu_after = query_gpu0()

    outputs: Dict[str, Any] = {}
    for rel in ("hits.tbl", "refined_hits.tsv", "candidates.tsv", "summary.json"):
        p = igpu_out / rel
        if p.is_file():
            outputs[rel] = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}

    complete = res["exit_code"] == 0 and "hits.tbl" in outputs and "summary.json" in outputs
    cg_delta = {}
    if "cpu_stat" in cg_before and "cpu_stat" in cg_after:
        for k in ("nr_throttled", "throttled_usec", "usage_usec"):
            if k in cg_before["cpu_stat"] and k in cg_after["cpu_stat"]:
                cg_delta[k] = cg_after["cpu_stat"][k] - cg_before["cpu_stat"][k]

    manifest = {
        "schema_version": 1,
        "target": "I",
        "mode": args.mode,
        "tier": args.tier,
        "created_at_utc": utc_now(),
        "argv": cmd,
        "cpus": args.cpus,
        "inputs": {
            "cm_lib": {"path": str(Path(args.cm_lib).resolve()), "sha256": sha256_file(Path(args.cm_lib))},
            "fasta": {"path": str(Path(args.fasta).resolve()), "sha256": sha256_file(Path(args.fasta))},
            "n_models": args.n_models,
            "parallel": args.parallel,
            "jobs": args.jobs,
            "poll_s": args.poll_s,
        },
        "timing": res,
        "cgroup_before": cg_before,
        "cgroup_after": cg_after,
        "cgroup_delta": cg_delta,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "outputs": outputs,
        "complete": complete,
    }
    atomic_write_text(out_dir / "run_manifest.json", json.dumps(manifest, indent=2) + "\n")
    if complete:
        atomic_write_text(out_dir / "DONE.ok", f"{utc_now()} wall_s={res['wall_s']:.6f}\n")
    print(json.dumps({"target": "I", "mode": args.mode, "complete": complete, "wall_s": res["wall_s"], "cgroup_delta": cg_delta, "out_dir": str(out_dir)}, indent=2))
    return 0 if complete else 1


def cmd_run_r(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        raise SystemExit(f"ERROR: out_dir already exists (must be fresh): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    # Copy single-sequence query into out_dir/query.fa (rMSA writes outputs alongside query)
    q_src = Path(args.query).resolve()
    q_dst = out_dir / "query.fa"
    shutil.copy2(q_src, q_dst)
    tmpdir = out_dir / "rmsa_tmp"

    env = os.environ.copy()
    env.setdefault("USER", "root")
    base_cmd = [
        str(Path(args.rmsa_pl).resolve()),
        str(q_dst),
        f"-db0={Path(args.db0).resolve()}",
        f"-db1={Path(args.db1).resolve()}",
        f"-db2={Path(args.db2).resolve()}",
        f"-db0to1={Path(args.db0to1).resolve() if args.db0to1 else ''}",
        f"-db0to2={Path(args.db0to2).resolve() if args.db0to2 else ''}",
        f"-cpu={args.cpu}",
        f"-fast={args.fast}",
        f"-tmpdir={tmpdir}",
    ]
    if args.cpus:
        cmd = ["taskset", "-c", args.cpus, *base_cmd]
    else:
        cmd = base_cmd

    cg_before = read_cgroup_stats()
    res = run_with_optional_timestamps(
        cmd=cmd,
        env=env,
        cwd=out_dir,
        stdout_path=out_dir / "rmsa.stdout",
        stderr_path=out_dir / "rmsa.stderr",
        capture_events=(args.mode == "A1"),
    )
    cg_after = read_cgroup_stats()

    outputs: Dict[str, Any] = {}
    for p in sorted(out_dir.glob("query.*")):
        if p.name == "query.fa" or not p.is_file():
            continue
        outputs[p.name] = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}

    afa_path = out_dir / "query.afa"
    complete = res["exit_code"] == 0 and afa_path.is_file() and afa_path.stat().st_size > 0
    # Aggregate stage seconds for A1
    stage_totals: Dict[str, float] = {}
    for ev in res["events"]:
        stage_totals[ev["tag"]] = round(stage_totals.get(ev["tag"], 0.0) + ev["dt_to_next_s"], 6)

    cg_delta = {}
    if "cpu_stat" in cg_before and "cpu_stat" in cg_after:
        for k in ("nr_throttled", "throttled_usec", "usage_usec"):
            if k in cg_before["cpu_stat"] and k in cg_after["cpu_stat"]:
                cg_delta[k] = cg_after["cpu_stat"][k] - cg_before["cpu_stat"][k]

    manifest = {
        "schema_version": 1,
        "target": "R",
        "mode": args.mode,
        "tier": args.tier,
        "created_at_utc": utc_now(),
        "argv": cmd,
        "cpus": args.cpus,
        "inputs": {
            "query": {"path": str(q_src), "sha256": sha256_file(q_src)},
            "db0": str(Path(args.db0).resolve()),
            "db1": str(Path(args.db1).resolve()),
            "db2": str(Path(args.db2).resolve()),
            "db0to1": str(Path(args.db0to1).resolve()) if args.db0to1 else "",
            "db0to2": str(Path(args.db0to2).resolve()) if args.db0to2 else "",
            "cpu": args.cpu,
            "fast": args.fast,
        },
        "timing": res,
        "stage_totals_s": stage_totals,
        "cgroup_before": cg_before,
        "cgroup_after": cg_after,
        "cgroup_delta": cg_delta,
        "outputs": outputs,
        "complete": complete,
    }
    atomic_write_text(out_dir / "run_manifest.json", json.dumps(manifest, indent=2) + "\n")
    if complete:
        atomic_write_text(out_dir / "DONE.ok", f"{utc_now()} wall_s={res['wall_s']:.6f}\n")
    print(json.dumps({"target": "R", "mode": args.mode, "query": q_src.name, "complete": complete, "wall_s": res["wall_s"], "stage_totals_s": stage_totals, "cgroup_delta": cg_delta}, indent=2))
    return 0 if complete else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="P01 Runner for Target I and Target R")
    sub = ap.add_subparsers(dest="sub", required=True)

    pi = sub.add_parser("run-i", help="Run Target I (infernal-gpu search)")
    pi.add_argument("--mode", choices=["A0", "A1", "F"], default="A0")
    pi.add_argument("--tier", default="DEV_ONLY")
    pi.add_argument("--pypkg", default=str(A0_PYPKG))
    pi.add_argument("--infernal-bin", default=str(INF115_BIN))
    pi.add_argument("--cm-lib", required=True)
    pi.add_argument("--n-models", type=int, required=True)
    pi.add_argument("--fasta", required=True)
    pi.add_argument("--parallel", type=int, default=4)
    pi.add_argument("--jobs", type=int, default=4)
    pi.add_argument("--poll-s", type=float, default=0.02)
    pi.add_argument("--cpus", default=DEFAULT_CPUS)
    pi.add_argument("--out-dir", required=True)
    pi.set_defaults(func=cmd_run_i)

    pr = sub.add_parser("run-r", help="Run Target R (rMSA.pl)")
    pr.add_argument("--mode", choices=["A0", "A1", "F"], default="A0")
    pr.add_argument("--tier", default="DEV_ONLY")
    pr.add_argument("--rmsa-pl", default=str(RMSA_PL))
    pr.add_argument("--query", required=True)
    pr.add_argument("--db0", required=True)
    pr.add_argument("--db1", required=True)
    pr.add_argument("--db2", required=True)
    pr.add_argument("--db0to1", default="")
    pr.add_argument("--db0to2", default="")
    pr.add_argument("--cpu", type=int, default=24)
    pr.add_argument("--fast", type=int, default=1)
    pr.add_argument("--cpus", default=DEFAULT_CPUS)
    pr.add_argument("--out-dir", required=True)
    pr.set_defaults(func=cmd_run_r)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
