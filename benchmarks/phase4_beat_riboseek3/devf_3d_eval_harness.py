#!/usr/bin/env python3
"""Zero-leakage Paired Confirmation & Protenix-v2 3D / Retrieval Gate Evaluator (work_agy/exec87).

Implements ALL frozen acceptance rules from:
  - work_agy/exec84/BENCH65_AND_3D_GATE.md
  - work_codex1/step0_beat_riboseek3/DEV_F.md & panel_checks.py

Strictly zero-leakage: operates ONLY on sealed custodian manifests + paired run JSONL/JSON outputs.
Never inspects unreleased structures, ground-truth labels, or network endpoints.
Includes comprehensive --selftest suite (synthetic data only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SEEDS = (42, 101, 202, 303, 404)
FROZEN_PROTENIX_CKPT_SHA256 = "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599"
FROZEN_BENCH_SCRIPT_SHA256 = "353536f5fa798d6cc308373c339a0b7be715fc5367e77f1803315eb87a1d9432"
CONSUMPTION_STATES = {
    "distinct_homologs_sampled",
    "self_copy_only",
    "true_zero_hit",
    "query_only_no_msa",
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def clopper_pearson_upper_95(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for Binomial(n, p)."""
    require(0 <= k <= n and n >= 1, f"invalid binomial counts k={k}, n={n}")
    if k == n:
        return 1.0
    if k == 0:
        return 1.0 - (alpha ** (1.0 / n))
    # Solve P(Bin(n, p) <= k) = alpha via monotone bisection in p in (0, 1)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        # Exact log-space binomial CDF P(X <= k)
        log_p = math.log(mid)
        log_q = math.log(1.0 - mid)
        cdf = 0.0
        for i in range(k + 1):
            lc = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            cdf += math.exp(lc + i * log_p + (n - i) * log_q)
        if cdf > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def paired_bootstrap_ci(values: Sequence[float], n_draws: int = 20000, seed: int = 770) -> Dict[str, float]:
    """One-sided 95% lower/upper bootstrap quantiles + LOO min/max across independent components."""
    n = len(values)
    require(n >= 2, "need at least 2 independent components")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_draws))
    idx_lo = max(0, int(math.floor(0.05 * n_draws)) - 1)
    idx_hi = min(n_draws - 1, int(math.ceil(0.95 * n_draws)) - 1)
    total = sum(values)
    loo_means = [(total - v) / (n - 1) for v in values]
    return {
        "n": n,
        "mean": total / n,
        "median": st.median(values),
        "lb95": means[idx_lo],
        "ub95": means[idx_hi],
        "loo_min": min(loo_means),
        "loo_max": max(loo_means),
        "min": min(values),
        "max": max(values),
    }


def validate_custodian_panel(panel: List[dict], lock: dict) -> Dict[str, int]:
    """Strict mirror of panel_checks.groups() with zero-outcome firewall."""
    req_flags = (
        "exclusion_set_complete",
        "transitive_closure",
        "sequence_rc_fragment_screen",
        "families_and_clans_screen",
        "template_off",
        "frozen_before_outcomes",
    )
    require(all(lock.get(k) is True for k in req_flags), "incomplete custody lock flags")
    cut = lock.get("last_model_exposure")
    require(isinstance(cut, dict) and bool(cut) and all(cut.values()), "unknown model cutoff")
    cutoff = max(date.fromisoformat(v) for v in cut.values())
    lim = max(cutoff, date(2024, 12, 31))

    seen_comp: Dict[str, str] = {}
    seen_ids = set()
    counts: Dict[str, int] = defaultdict(int)
    allowed_fields = {"role", "id", "component", "release", "unseen", "experimental"}
    for row in panel:
        role = row.get("role")
        require(
            role in ("excluded", "dev_f", "confirm_3d", "confirm_ret", "reserve_3d", "reserve_ret"),
            f"invalid role: {role}",
        )
        require(set(row.keys()) <= allowed_fields, f"unexpected fields (possible outcome leak): {set(row.keys()) - allowed_fields}")
        comp = row.get("component")
        tid = row.get("id")
        require(isinstance(comp, str) and bool(comp) and isinstance(tid, str) and bool(tid) and tid not in seen_ids, "bad/dup id")
        seen_ids.add(tid)
        if comp in seen_comp:
            require(role == seen_comp[comp] == "excluded", f"component overlap across roles: {comp}")
        seen_comp[comp] = role
        if role != "excluded":
            require(row.get("unseen") is True, f"non-unseen target in {role}: {tid}")
            dt = date.fromisoformat(row["release"])
            if role in ("confirm_3d", "reserve_3d"):
                require(dt > lim and dt.year <= 2026 and row.get("experimental") is True, f"confirm_3d cutoff violation: {tid}")
            elif role == "dev_f":
                require(2022 <= dt.year <= 2024 and row.get("experimental") is True, f"dev_f scope violation: {tid}")
            else:
                require(dt > cutoff, f"confirm_ret pre-cutoff: {tid}")
        counts[role] += 1
    require(all(counts.get(r, 0) > 0 for r in ("excluded", "dev_f", "confirm_3d", "confirm_ret")), "missing required role")
    return dict(counts)


def decompose_devf_variance(rows: List[dict]) -> dict:
    """Exact DEV-F balanced variance decomposition (2 arms x 5 seeds x 2 full repeats = 20 runs/group)."""
    table: Dict[Tuple[str, int, int, str], float] = {}
    fhash: Dict[Tuple[str, str, int], str] = {}
    for r in rows:
        g, a, sd, rep = r["id"], r["blind_arm"], r["seed"], r["run"]
        key = (g, sd, rep, a)
        require(key not in table and sd in SEEDS and rep in (1, 2) and a in ("X", "Y"), f"bad/dup row {key}")
        require((r.get("n_samples"), r.get("cycles")) == (5, 10), f"unequal budget on {key}")
        require(r.get("use_template") is False, f"template enabled on {key}")
        require(r.get("consumption_state") in CONSUMPTION_STATES, f"bad consumption_state on {key}")
        fh = r.get("feature_hash")
        require(isinstance(fh, str) and bool(fh), f"missing feature_hash on {key}")
        prev = fhash.setdefault((g, a, sd), fh)
        require(prev == fh, f"feature_hash drifted on identical-seed replay {key}")
        tm = float(r["top1_tm"])
        require(0.0 <= tm <= 1.0 and math.isfinite(tm), f"invalid top1_tm={tm} on {key}")
        table[key] = tm

    ids = sorted({k[0] for k in table})
    require(len(ids) >= 2 and len(rows) == 20 * len(ids), "incomplete balanced DEV-F design")
    diffs = {g: [[table[(g, sd, rep, "X")] - table[(g, sd, rep, "Y")] for rep in (1, 2)] for sd in SEEDS] for g in ids}
    v_r = st.mean(st.variance(pair) for ds in diffs.values() for pair in ds)
    ms_seed = st.mean(st.variance(st.mean(pair) for pair in ds) for ds in diffs.values())
    ms_group = st.variance(st.mean(st.mean(pair) for pair in ds) for ds in diffs.values())
    v_s_raw = ms_seed - 0.5 * v_r
    v_g_raw = ms_group - ms_seed / 5.0
    v_plan = max(0.0, v_g_raw) + max(0.0, v_s_raw) / 5.0 + v_r / 5.0
    first_rep_group_means = [st.mean(pair[0] for pair in diffs[g]) for g in ids]
    severe_tail_count = sum(1 for d in first_rep_group_means if d < -0.10)
    return {
        "n_groups": len(ids),
        "v_r_repeat": v_r,
        "v_s_seed_raw": v_s_raw,
        "v_g_group_raw": v_g_raw,
        "v_plan_5seed_1rep": v_plan,
        "primary_paired_sd": math.sqrt(v_plan),
        "first_rep_direct_sd": st.stdev(first_rep_group_means),
        "severe_tail_lt_m010_count": severe_tail_count,
        "severe_tail_cp95_upper": clopper_pearson_upper_95(severe_tail_count, len(ids)),
    }


def evaluate_confirm_3d(rows: List[dict], n_draws: int = 20000, seed: int = 770) -> dict:
    """Evaluate locked same-budget 5-seed Protenix-v2 3D confirmation gates (first-observation only!)."""
    by_g: Dict[str, Dict[Tuple[int, str], dict]] = defaultdict(dict)
    for r in rows:
        g, sd, arm = r["id"], r["seed"], r["arm"]
        require(sd in SEEDS and arm in ("cand", "ctrl"), f"bad row {(g, sd, arm)}")
        require((r.get("n_samples"), r.get("cycles")) == (5, 10) and r.get("use_template") is False, f"budget/template violation {g}")
        require(r.get("consumption_state") in CONSUMPTION_STATES, f"bad consumption_state {g}")
        require((sd, arm) not in by_g[g], f"duplicate {(g, sd, arm)}")
        by_g[g][(sd, arm)] = r

    ids = sorted(by_g.keys())
    require(len(ids) >= 2, "need >= 2 independent confirmation components")
    dtm_list, dlddt_list, drmsd_list = [], [], []
    severe_ids = []
    for g in ids:
        require(len(by_g[g]) == 10, f"incomplete 5-seed pair on component {g}")
        dtm = st.mean(by_g[g][(sd, "cand")]["top1_tm"] - by_g[g][(sd, "ctrl")]["top1_tm"] for sd in SEEDS)
        dlddt = st.mean(by_g[g][(sd, "cand")]["top1_lddt30"] - by_g[g][(sd, "ctrl")]["top1_lddt30"] for sd in SEEDS)
        drmsd = st.mean(by_g[g][(sd, "cand")]["top1_rmsd"] - by_g[g][(sd, "ctrl")]["top1_rmsd"] for sd in SEEDS)
        dtm_list.append(dtm)
        dlddt_list.append(dlddt)
        drmsd_list.append(drmsd)
        if dtm < -0.10:
            severe_ids.append(g)

    tm_ci = paired_bootstrap_ci(dtm_list, n_draws=n_draws, seed=seed)
    lddt_ci = paired_bootstrap_ci(dlddt_list, n_draws=n_draws, seed=seed)
    rmsd_ci = paired_bootstrap_ci(drmsd_list, n_draws=n_draws, seed=seed)
    tail_ub95 = clopper_pearson_upper_95(len(severe_ids), len(ids))

    gates = {
        "tm_point_ge_0010": tm_ci["mean"] >= 0.010,
        "tm_lb95_gt_0": tm_ci["lb95"] > 0.0,
        "tm_loo_min_gt_0": tm_ci["loo_min"] > 0.0,
        "lddt30_lb95_ge_m001": lddt_ci["lb95"] >= -0.01,
        "rmsd_ub95_le_p100": rmsd_ci["ub95"] <= 1.0,
        "severe_tail_ub95_le_005": tail_ub95 <= 0.05,
    }
    return {
        "n_components": len(ids),
        "tm": tm_ci,
        "lddt30": lddt_ci,
        "rmsd": rmsd_ci,
        "severe_tail_ids": severe_ids,
        "severe_tail_cp95_upper": tail_ub95,
        "gates": gates,
        "all_3d_gates_pass": all(gates.values()),
    }


def evaluate_confirm_retrieval(component_rows: List[dict], n_draws: int = 20000, seed: int = 770) -> dict:
    """Evaluate independent retrieval confirmation gates (20,000 component bootstrap draws)."""
    require(len(component_rows) >= 2, "need >= 2 independent retrieval components")
    drec = [float(r["cand_rec"]) - float(r["ctrl_rec"]) for r in component_rows]
    dprec = [float(r["cand_blind_prec"]) - float(r["ctrl_blind_prec"]) for r in component_rows]
    rec_ci = paired_bootstrap_ci(drec, n_draws=n_draws, seed=seed)
    prec_ci = paired_bootstrap_ci(dprec, n_draws=n_draws, seed=seed)
    gates = {
        "rec_point_ge_0020": rec_ci["mean"] >= 0.020,
        "rec_lb95_gt_0": rec_ci["lb95"] > 0.0,
        "rec_loo_min_gt_0": rec_ci["loo_min"] > 0.0,
        "worst_family_ge_m005": rec_ci["min"] >= -0.05,
        "blind_prec_lb95_ge_m001": prec_ci["lb95"] >= -0.01,
    }
    return {
        "n_components": len(component_rows),
        "rec": rec_ci,
        "blind_prec": prec_ci,
        "gates": gates,
        "all_retrieval_gates_pass": all(gates.values()),
    }


def run_selftest() -> None:
    # 1. Custodian firewall tests
    panel = [
        {"role": r, "id": f"t{i}", "component": f"c{i}", "release": "2023-06-01" if r == "dev_f" else "2026-01-15", "experimental": True, "unseen": True}
        for i, r in enumerate(["excluded", "dev_f", "confirm_3d", "confirm_ret", "reserve_3d", "reserve_ret"])
    ]
    lock = {
        "exclusion_set_complete": True,
        "transitive_closure": True,
        "sequence_rc_fragment_screen": True,
        "families_and_clans_screen": True,
        "template_off": True,
        "frozen_before_outcomes": True,
        "last_model_exposure": {"protenix_v2": "2021-09-30"},
    }
    assert validate_custodian_panel(panel, lock)["confirm_3d"] == 1
    rejected = 0
    for bad in [
        {"component": "c0"},
        {"release": "2024-12-31"},
        {"unseen": False},
        {"experimental": False},
        {"top1_tm": 0.65},
    ]:
        try:
            validate_custodian_panel(panel[:2] + [{**panel[2], **bad}] + panel[3:], lock)
            raise AssertionError(f"failed to reject {bad}")
        except ValueError:
            rejected += 1
    assert rejected == 5

    # 2. Clopper-Pearson sanity (k=0, n=59 -> 1 - 0.05^(1/59) = 0.049505 <= 0.05; n=58 -> 0.050337 > 0.05)
    assert clopper_pearson_upper_95(0, 59) <= 0.05
    assert clopper_pearson_upper_95(0, 58) > 0.05
    assert clopper_pearson_upper_95(1, 93) <= 0.05
    assert clopper_pearson_upper_95(1, 92) > 0.05

    # 3. DEV-F variance decomposition + arm symmetry + feature_hash drift rejection
    rng = random.Random(2026)
    devf_rows = []
    for g in range(6):
        for arm in ("X", "Y"):
            for sd in SEEDS:
                for rep in (1, 2):
                    devf_rows.append({
                        "id": f"df{g}",
                        "blind_arm": arm,
                        "seed": sd,
                        "run": rep,
                        "n_samples": 5,
                        "cycles": 10,
                        "use_template": False,
                        "consumption_state": "distinct_homologs_sampled",
                        "feature_hash": f"h_{g}_{arm}_{sd}",
                        "top1_tm": 0.55 + rng.uniform(-0.02, 0.02),
                    })
    res_a = decompose_devf_variance(devf_rows)
    res_b = decompose_devf_variance([{**x, "blind_arm": "Y" if x["blind_arm"] == "X" else "X"} for x in devf_rows])
    assert abs(res_a["primary_paired_sd"] - res_b["primary_paired_sd"]) < 1e-12
    # Must reject feature_hash drift on identical seed replay
    bad_rows = list(devf_rows)
    bad_rows[1] = {**bad_rows[1], "feature_hash": "DRIFTED"}
    try:
        decompose_devf_variance(bad_rows)
        raise AssertionError("failed to reject feature_hash drift")
    except ValueError:
        pass

    # 4. Confirm 3D synthetic pass (n=60) & tail-failure rejection
    c3d = []
    for g in range(60):
        for sd in SEEDS:
            c3d.append({"id": f"g{g}", "seed": sd, "arm": "ctrl", "n_samples": 5, "cycles": 10, "use_template": False, "consumption_state": "distinct_homologs_sampled", "top1_tm": 0.60, "top1_lddt30": 0.65, "top1_rmsd": 6.0})
            c3d.append({"id": f"g{g}", "seed": sd, "arm": "cand", "n_samples": 5, "cycles": 10, "use_template": False, "consumption_state": "distinct_homologs_sampled", "top1_tm": 0.62, "top1_lddt30": 0.67, "top1_rmsd": 5.5})
    out3d = evaluate_confirm_3d(c3d, n_draws=2000)
    assert out3d["all_3d_gates_pass"] is True
    # Inject 1 severe tail event in n=60 -> CP95 upper = 0.0766 > 0.05 -> must fail!
    c3d_tail = [({**x, "top1_tm": 0.45} if x["id"] == "g0" and x["arm"] == "cand" else x) for x in c3d]
    out3d_tail = evaluate_confirm_3d(c3d_tail, n_draws=2000)
    assert out3d_tail["gates"]["severe_tail_ub95_le_005"] is False

    # 5. Confirm retrieval synthetic pass & worst-family fail
    cret = [{"cand_rec": 0.90, "ctrl_rec": 0.87, "cand_blind_prec": 0.91, "ctrl_blind_prec": 0.91} for _ in range(40)]
    assert evaluate_confirm_retrieval(cret, n_draws=2000)["all_retrieval_gates_pass"] is True
    cret_bad = [{**cret[0], "cand_rec": 0.80}] + cret[1:]
    assert evaluate_confirm_retrieval(cret_bad, n_draws=2000)["gates"]["worst_family_ge_m005"] is False

    print("DEVF_3D_EVAL_HARNESS_SELFTEST_ALL_PASS (synthetic only; zero real blind targets accessed)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-leakage DEV-F / 3D / Retrieval confirmation evaluator")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-env", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    if args.check_env:
        root = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
        ckpt = root / "Protenix/checkpoint/protenix-v2.pt"
        bscr = root / "rmsa/ultra-rna-msa/benchmarks/nextgen/bench_protenix_3d_msa.py"
        def fsha(p: Path) -> str:
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            return h.hexdigest()
        c_sha, b_sha = fsha(ckpt), fsha(bscr)
        assert c_sha == FROZEN_PROTENIX_CKPT_SHA256, f"ckpt sha mismatch: {c_sha}"
        assert b_sha == FROZEN_BENCH_SCRIPT_SHA256, f"bench script sha mismatch: {b_sha}"
        print(json.dumps({"protenix_v2_ckpt_sha256": c_sha, "bench_script_sha256": b_sha, "env_verified": True}, indent=2))


if __name__ == "__main__":
    main()
