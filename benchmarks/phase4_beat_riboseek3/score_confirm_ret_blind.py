#!/usr/bin/env python3
"""Pre-frozen Zero-Leakage Blind Scorer for Independent Unseen Retrieval Confirmation (confirm_ret).

Frozen and SHA-256 sealed in §92 BEFORE any §93 blind retrieval executes.
Executed ONCE in §94 after §93 S_opt and W2 MSAs are sealed, with zero parameter tuning.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
R25_ANN = ROOT / "assets/candidates/db/rnacentral_r25_rfam_ann_ref/release25_rfam_annotations.tsv.gz"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def parse_a3m_ids(path: Path, expected_qid: str) -> list[str]:
    parts = path.read_bytes().split(b">")
    assert not parts[0] and len(parts) >= 2, f"malformed a3m: {path}"
    qhdr = parts[1].split(None, 1)[0].decode()
    assert qhdr == expected_qid, f"query header mismatch {qhdr} != {expected_qid} in {path}"
    return [row.split(None, 1)[0].decode() for row in parts[2:]]


def norm_urs(acc: str) -> str:
    return acc.split("/")[0].split("_")[0]


def paired_bootstrap_ci(vals: list[float], n_draws: int = 20000, seed: int = 770) -> dict:
    n = len(vals)
    assert n >= 2
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(n_draws))
    lo = means[max(0, int(math.floor(0.05 * n_draws)) - 1)]
    hi = means[min(n_draws - 1, int(math.ceil(0.95 * n_draws)) - 1)]
    tot = sum(vals)
    loo = [(tot - v) / (n - 1) for v in vals]
    return {
        "n": n,
        "mean": tot / n,
        "median": st.median(vals),
        "lb95": lo,
        "ub95": hi,
        "loo_min": min(loo),
        "min": min(vals),
        "max": max(vals),
    }


def load_r25_subset(target_urs: set[str]) -> tuple[dict[str, list[str]], int]:
    need = {u.encode() for u in target_urs}
    hits: dict[str, set[str]] = collections.defaultdict(set)
    n_rows = 0
    with gzip.open(R25_ANN, "rb") as fh:
        for n_rows, line in enumerate(fh, 1):
            x, y, _ = line.split(b"\t", 2)
            x = x.partition(b"_")[0]
            if x in need:
                hits[x.decode()].add(y.decode())
    return {k: sorted(v) for k, v in sorted(hits.items())}, n_rows


def score_blind(
    manifest_path: Path,
    sealed_gt_path: Path,
    s_dir: Path,
    w_dir: Path,
    out_dir: Path,
    w_dedup_sub: str = "msas",
    w_all_sub: str = "all",
) -> dict:
    pub = json.loads(manifest_path.read_text())
    actual_gt_sha = sha256_file(sealed_gt_path)
    assert actual_gt_sha == pub["sealed_gt_sha256"], (
        f"Custodian GT SHA mismatch! {actual_gt_sha} != {pub['sealed_gt_sha256']}"
    )
    gt_doc = json.loads(sealed_gt_path.read_text())
    fams = gt_doc["families"]
    qids = sorted(fams.keys())
    assert len(qids) == pub["n_queries"]

    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {"S_opt": (s_dir, "msas", "all"), "W2": (w_dir, w_dedup_sub, w_all_sub)}
    arm_ids: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    arm_base_urs: dict[tuple[str, str], set[str]] = {}
    arm_non_urs: dict[tuple[str, str], int] = {}

    for arm, (adir, dsub, asub) in arms.items():
        for qid in qids:
            dedup = parse_a3m_ids(adir / dsub / f"{qid}.a3m", qid)
            full = parse_a3m_ids(adir / asub / f"{qid}.a3m", qid)
            assert len(set(dedup)) == len(dedup), f"duplicate acc in {arm}/{dsub}/{qid}.a3m"
            assert set(dedup) == set(full), f"dedup/all acc set mismatch in {arm}/{qid}"
            # Verify .afa and .dna.afa exist for all queries
            for ext in (".afa", ".dna.afa"):
                assert (adir / dsub / (qid + ext)).is_file()
                assert (adir / asub / (qid + ext)).is_file()
            arm_ids[(arm, qid)] = (dedup, full)
            ign = {fams[qid]["query_urs"]} | set(fams[qid]["ignore_ambiguous_urs"])
            arm_base_urs[(arm, qid)] = {norm_urs(a) for a in dedup if a.startswith("URS")} - ign
            arm_non_urs[(arm, qid)] = sum(1 for a in dedup if not a.startswith("URS"))

    all_obs_urs = set().union(*arm_base_urs.values())
    ann, r25_lines = load_r25_subset(all_obs_urs)

    per_family_rows = []
    rec_s, rec_w, drec = [], [], []
    r25c_s, r25c_w, dr25c = [], [], []
    tp_s_tot = tp_w_tot = den_tot = 0
    gain_tp_tot = loss_tp_tot = 0
    oth_s_tot = oth_w_tot = new_oth_tot = rem_oth_tot = 0
    unk_s_tot = unk_w_tot = nonurs_s_tot = nonurs_w_tot = 0
    rows_dedup_s = rows_dedup_w = rows_all_s = rows_all_w = 0

    for qid in qids:
        meta = fams[qid]
        rf = meta["rfam_family"]
        gold = set(meta["positive_base_urs"])
        us = arm_base_urs[("S_opt", qid)]
        uw = arm_base_urs[("W2", qid)]
        tps = len(us & gold)
        tpw = len(uw & gold)
        gtp = len((uw - us) & gold)
        ltp = len((us - uw) & gold)
        rs = tps / len(gold)
        rw = tpw / len(gold)
        rec_s.append(rs)
        rec_w.append(rw)
        drec.append(rw - rs)
        tp_s_tot += tps
        tp_w_tot += tpw
        den_tot += len(gold)
        gain_tp_tot += gtp
        loss_tp_tot += ltp

        ks = {u for u in us if u in ann}
        kw = {u for u in uw if u in ann}
        ws = {u for u in ks if rf not in ann[u]}
        ww = {u for u in kw if rf not in ann[u]}
        oth_s_tot += len(ws)
        oth_w_tot += len(ww)
        new_oth_tot += len(ww - ws)
        rem_oth_tot += len(ws - ww)
        unk_s_tot += len(us - ks)
        unk_w_tot += len(uw - kw)
        nonurs_s_tot += arm_non_urs[("S_opt", qid)]
        nonurs_w_tot += arm_non_urs[("W2", qid)]
        rows_dedup_s += len(arm_ids[("S_opt", qid)][0])
        rows_dedup_w += len(arm_ids[("W2", qid)][0])
        rows_all_s += len(arm_ids[("S_opt", qid)][1])
        rows_all_w += len(arm_ids[("W2", qid)][1])

        p_s = (1.0 - len(ws) / len(ks)) if ks else None
        p_w = (1.0 - len(ww) / len(kw)) if kw else None
        if ks and kw:
            r25c_s.append(p_s)
            r25c_w.append(p_w)
            dr25c.append(p_w - p_s)

        per_family_rows.append({
            "query_id": qid,
            "rfam_family": rf,
            "length": meta["length"],
            "n_gold": len(gold),
            "tp_S": tps,
            "tp_W2": tpw,
            "gain_tp": gtp,
            "loss_tp": ltp,
            "rec_S": rs,
            "rec_W2": rw,
            "delta_rec_pp": 100.0 * (rw - rs),
            "other_S": len(ws),
            "other_W2": len(ww),
            "new_other": len(ww - ws),
            "removed_other": len(ws - ww),
            "r25c_S": p_s,
            "r25c_W2": p_w,
            "unknown_urs_S": len(us - ks),
            "unknown_urs_W2": len(uw - kw),
            "non_urs_S": arm_non_urs[("S_opt", qid)],
            "non_urs_W2": arm_non_urs[("W2", qid)],
            "rows_dedup_S": len(arm_ids[("S_opt", qid)][0]),
            "rows_dedup_W2": len(arm_ids[("W2", qid)][0]),
        })

    rec_ci = paired_bootstrap_ci(drec, n_draws=20000, seed=770)
    r25c_ci = paired_bootstrap_ci(dr25c, n_draws=20000, seed=770) if len(dr25c) >= 2 else None
    wtl = [sum(1 for d in drec if d > 0), sum(1 for d in drec if d == 0), sum(1 for d in drec if d < 0)]

    gates = {
        "rec_point_ge_2pp": rec_ci["mean"] >= 0.020,
        "rec_lb95_gt_0": rec_ci["lb95"] > 0.0,
        "rec_loo_min_gt_0": rec_ci["loo_min"] > 0.0,
        "worst_family_ge_m5pp": rec_ci["min"] >= -0.05,
        "r25c_delta_lb95_ge_m1pp": (r25c_ci is not None and r25c_ci["lb95"] >= -0.01),
    }

    report = {
        "schema_version": 1,
        "sealed_gt_sha256": actual_gt_sha,
        "r25_lines_streamed": r25_lines,
        "n_families": len(qids),
        "S_opt": {
            "tp": tp_s_tot,
            "den": den_tot,
            "macro_rec_pct": 100.0 * st.mean(rec_s),
            "paired_r25c_n": len(r25c_s),
            "paired_r25c_pct": 100.0 * st.mean(r25c_s) if r25c_s else None,
            "other_r25": oth_s_tot,
            "unknown_urs": unk_s_tot,
            "non_urs": nonurs_s_tot,
            "rows_dedup": rows_dedup_s,
            "rows_all": rows_all_s,
        },
        "W2": {
            "tp": tp_w_tot,
            "den": den_tot,
            "macro_rec_pct": 100.0 * st.mean(rec_w),
            "paired_r25c_n": len(r25c_w),
            "paired_r25c_pct": 100.0 * st.mean(r25c_w) if r25c_w else None,
            "other_r25": oth_w_tot,
            "unknown_urs": unk_w_tot,
            "non_urs": nonurs_w_tot,
            "rows_dedup": rows_dedup_w,
            "rows_all": rows_all_w,
        },
        "contrast_W2_vs_S_opt": {
            "delta_macro_rec_pp": 100.0 * rec_ci["mean"],
            "lb95_pp": 100.0 * rec_ci["lb95"],
            "loo_min_pp": 100.0 * rec_ci["loo_min"],
            "worst_family_pp": 100.0 * rec_ci["min"],
            "best_family_pp": 100.0 * rec_ci["max"],
            "wtl": wtl,
            "gain_tp": gain_tp_tot,
            "loss_tp": loss_tp_tot,
            "new_other_r25": new_oth_tot,
            "removed_other_r25": rem_oth_tot,
            "net_other_r25": oth_w_tot - oth_s_tot,
            "paired_r25c_delta_pp": 100.0 * r25c_ci["mean"] if r25c_ci else None,
            "paired_r25c_lb95_pp": 100.0 * r25c_ci["lb95"] if r25c_ci else None,
        },
        "gates": gates,
        "all_confirm_retrieval_gates_pass": all(gates.values()),
    }

    with (out_dir / "per_family.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_family_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(per_family_rows)
    (out_dir / "confirm_ret_score.json").write_text(json.dumps(report, indent=2))
    return report


def selftest() -> None:
    ci = paired_bootstrap_ci([0.03] * 50 + [0.0] * 10, n_draws=5000, seed=770)
    assert ci["mean"] >= 0.020 and ci["lb95"] > 0.0 and ci["loo_min"] > 0.0 and ci["min"] >= -0.05
    ci_bad = paired_bootstrap_ci([-0.06] + [0.03] * 59, n_draws=5000, seed=770)
    assert ci_bad["min"] < -0.05
    print("SCORE_CONFIRM_RET_BLIND_SELFTEST_OK (synthetic only; zero sealed GT opened)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-frozen blind scorer for confirm_ret")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--sealed-gt", type=Path)
    ap.add_argument("--s-dir", type=Path)
    ap.add_argument("--w-dir", type=Path)
    ap.add_argument("--w-dedup-sub", type=str, default="msas")
    ap.add_argument("--w-all-sub", type=str, default="all")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    rep = score_blind(args.manifest, args.sealed_gt, args.s_dir, args.w_dir, args.out_dir, args.w_dedup_sub, args.w_all_sub)
    print(json.dumps(rep["contrast_W2_vs_S_opt"], indent=2))
    print("GATES:", rep["gates"], "ALL_PASS:", rep["all_confirm_retrieval_gates_pass"])


if __name__ == "__main__":
    main()
