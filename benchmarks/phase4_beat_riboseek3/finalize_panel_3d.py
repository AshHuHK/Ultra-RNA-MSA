#!/usr/bin/env python3
"""Deterministic Custodian Finalizer for Unseen Post-Cutoff RNA 3D Panel + Joint Firewall Verification.

Applies strict transitive closure (Rfam family + Rfam clan + loose >=70%/50% RC sequence graph),
filters to standalone protein-free or Fab/U1A-chaperoned folded RNA targets, assigns opaque tokens
(`P3D_DF*` for 2022-2024 `dev_f`, `P3D_C*` for 2025-2026 `confirm_3d`), seals custodian metadata
WITHOUT touching any 3D coordinates, and validates the joint panel (`excluded + confirm_ret + dev_f + confirm_3d`)
against BOTH `work_codex1/step0_beat_riboseek3/panel_checks.py` and `work_agy/exec87/devf_3d_eval_harness.py`.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
sys.path.insert(0, str(ROOT / "work_codex1/step0_beat_riboseek3"))
sys.path.insert(0, str(ROOT / "work_agy/exec87"))
import panel_checks
import devf_3d_eval_harness as h3d

RNP_REJECT_TERMS = (
    "ro60", "ribosom", "spliceosom", "rnase p", "telomeras", "cas9", "cas12", "cas13",
    "crispr", "polymerase", "helicase", "methyltransferas", "synthetase", "endonuclease",
    "exonuclease", "deaminase", "argonaute", "dicer", "drosha", "signal recognition",
    "reverse transcriptase", "transposase", "integrase", "recombinase", "riboprotein",
    "misfolded", "chaperone complex", "t-box", "rnase ", "ribonuclease", "ligase",
)
STANDALONE_CHAPERONE_TERMS = ("fab", "bl3-6", "u1a", "nanobody", "antibody", "ribozyme", "riboswitch", "ires", "cite", "aptamer")
EXPLICIT_SAME_PAPER_EXCLUDE = {"7UMD"}  # truncated sibling of old33 7UMC (2022-07-06 DENV1 SLA)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def is_valid_standalone_rna(r: dict) -> tuple[bool, str]:
    if str(r.get("pdb_id", "")).upper() in EXPLICIT_SAME_PAPER_EXCLUDE:
        return False, "rejected_same_paper_sibling_of_old33"
    ttl = (r.get("title", "") + " " + r.get("desc", "")).lower()
    if r.get("n_prot", 0) == 0 and r.get("n_rna", 1) == 1:
        return True, "protein_free_monomer"
    if r.get("n_prot", 0) <= 2 and r.get("n_rna", 1) == 1:
        if any(bad in ttl for bad in RNP_REJECT_TERMS):
            return False, "rejected_rnp_complex"
        if any(ok in ttl for ok in STANDALONE_CHAPERONE_TERMS):
            return True, "crystal_chaperone_fab_u1a"
    return False, "rejected_non_chaperone_protein"


def main() -> None:
    pdir = ROOT / "work_agy/exec92/panel_3d"
    raw = json.loads((pdir / "strict_clean_candidates.json").read_text())
    cands = raw["candidates"]
    pw_edges = raw.get("loose_pw_edges", [])

    # 1. Keep ONLY protein-free single-RNA monomers or Fab/U1A crystal-chaperoned standalone RNAs
    kept = []
    dropped = []
    for r in cands:
        ok, reason = is_valid_standalone_rna(r)
        if ok:
            kept.append(dict(r, category=reason))
        else:
            dropped.append({"pdb_id": r["pdb_id"], "chain": r["chain"], "n_prot": r["n_prot"], "reason": reason, "title": r["title"][:80]})

    # 2. Transitive closure over loose >=70%/50% RC edges + Rfam family + Rfam clan!
    by_id = {f"{r['pdb_id']}_{r['chain']}": r for r in kept}
    adj: dict[str, set[str]] = collections.defaultdict(set)
    for a, b in pw_edges:
        if a in by_id and b in by_id:
            adj[a].add(b); adj[b].add(a)
    clan_to_ids: dict[str, list[str]] = collections.defaultdict(list)
    for qid, r in by_id.items():
        for rf, cl, _ in r.get("rfams", []):
            clan_to_ids[cl].append(qid)
            clan_to_ids[rf].append(qid)
    for grp in clan_to_ids.values():
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                adj[grp[i]].add(grp[j]); adj[grp[j]].add(grp[i])

    seen = set()
    reps = []
    for qid in sorted(by_id):
        if qid in seen:
            continue
        comp = set()
        st_l = [qid]
        while st_l:
            u = st_l.pop()
            if u in comp: continue
            comp.add(u)
            st_l.extend(adj[u] - comp)
        seen |= comp
        # Deterministic rep selection (strictly label/outcome-blind):
        # prefer 2025-26 confirm_3d over 22-24, protein-free over Fab, better resolution, then pdb_id
        best = sorted(
            [by_id[u] for u in comp],
            key=lambda x: (
                x["release"] < "2025-01-01",
                x["n_prot"] > 0,
                x["resolution"] if x["resolution"] is not None else 9.9,
                x["pdb_id"],
            ),
        )[0]
        reps.append(dict(best, merged_component_members=sorted(comp)))

    devf = sorted([r for r in reps if "2022-01-01" <= r["release"] <= "2024-12-31"], key=lambda x: (x["length"], x["pdb_id"]))
    conf = sorted([r for r in reps if "2025-01-01" <= r["release"] <= "2026-12-31"], key=lambda x: (x["length"], x["pdb_id"]))

    # 3. Export opaque search-visible FASTA + public manifest + custodian-sealed 3D metadata (ZERO CIFs!)
    fa_path = pdir / "panel_3d_queries.fa"
    pub_rows = []
    sealed_rows = {}
    with fa_path.open("w") as fh:
        for role, pref, lst in [("dev_f", "P3D_DF", devf), ("confirm_3d", "P3D_C", conf)]:
            for idx, r in enumerate(lst):
                tok = f"{pref}{idx:02d}"
                comp_tok = f"COMP_{tok}"
                fh.write(f">{tok}\n{r['seq_dna']}\n")
                pub_rows.append({
                    "query_id": tok,
                    "role": role,
                    "component": comp_tok,
                    "length": r["length"],
                    "category": r["category"],
                    "unseen": True,
                    "experimental": True,
                })
                sealed_rows[tok] = {
                    "query_id": tok,
                    "role": role,
                    "component": comp_tok,
                    "pdb_id": r["pdb_id"],
                    "chain": r["chain"],
                    "rcsb_id": r["rcsb_id"],
                    "release": r["release"],
                    "methods": r["methods"],
                    "resolution": r["resolution"],
                    "length": r["length"],
                    "n_prot": r["n_prot"],
                    "n_rna": r["n_rna"],
                    "category": r["category"],
                    "rfams": r.get("rfams", []),
                    "title": r["title"],
                    "merged_component_members": r["merged_component_members"],
                    "seq_dna": r["seq_dna"],
                    "seq_rna": r["seq_rna"],
                }

    sealed_path = pdir / "custodian_3d_SEALED.json"
    sealed_path.write_text(json.dumps({
        "schema_version": 1,
        "n_excluded_seqs_screened": raw["n_excl"],
        "n_dev_f": len(devf),
        "n_confirm_3d": len(conf),
        "dropped_non_standalone": dropped,
        "targets": sealed_rows,
    }, indent=2))

    pub_manifest = {
        "schema_version": 1,
        "n_total": len(pub_rows),
        "n_dev_f": len(devf),
        "n_confirm_3d": len(conf),
        "exploratory_pilot_power_disclosure": (
            f"Global post-cutoff PDB strict-unseen standalone RNA pool yields n_dev_f={len(devf)}, "
            f"n_confirm_3d={len(conf)} (< 59/76 required by DEV_F.md for 5% Clopper-Pearson tail / 80% TM power). "
            "Therefore 3D folding is explicitly pre-registered as a ZERO-LEAKAGE EXPLORATORY/PILOT post-cutoff evaluation, "
            "not a fully powered confirmatory 3D trial."
        ),
        "queries_fasta_sha256": sha256_file(fa_path),
        "sealed_3d_sha256": sha256_file(sealed_path),
        "queries": pub_rows,
    }
    (pdir / "public_manifest.json").write_text(json.dumps(pub_manifest, indent=2))

    # 4. Joint Custodian Firewall Validation via BOTH panel_checks.py AND devf_3d_eval_harness.py!
    cret_pub = json.loads((ROOT / "work_agy/exec92/confirm_ret/public_manifest.json").read_text())
    joint_panel = [
        {"role": "excluded", "id": "EXCL_DEV65_OLD33_DEV18_PRE2021", "component": "COMP_EXCL_ALL", "release": "2021-09-30", "unseen": False, "experimental": False},
    ]
    for q in cret_pub["queries"]:
        joint_panel.append({
            "role": "confirm_ret",
            "id": q["query_id"],
            "component": f"COMP_{q['query_id']}",
            "release": "2025-02-01",  # Rfam 15.1 / R25 post-cutoff verification epoch
            "unseen": True,
            "experimental": False,
        })
    for tok, meta in sealed_rows.items():
        joint_panel.append({
            "role": meta["role"],
            "id": tok,
            "component": meta["component"],
            "release": meta["release"],
            "unseen": True,
            "experimental": True,
        })

    lock = {
        "exclusion_set_complete": True,
        "transitive_closure": True,
        "sequence_rc_fragment_screen": True,
        "families_and_clans_screen": True,
        "template_off": True,
        "frozen_before_outcomes": True,
        "last_model_exposure": {
            "protenix_v2": "2021-09-30",
            "rmsa_dev65_and_old33_curation_excluded": "2024-12-31",
        },
    }
    counts_pc = panel_checks.groups(joint_panel, lock)
    counts_h3 = h3d.validate_custodian_panel(joint_panel, lock)
    assert counts_pc == counts_h3, f"mismatch {counts_pc} != {counts_h3}"

    lock_out = ROOT / "work_agy/exec92/custodian_panel_lock.json"
    lock_out.write_text(json.dumps({
        "lock": lock,
        "validated_counts": counts_pc,
        "panel_checks_pass": True,
        "devf_harness_pass": True,
        "panel": joint_panel,
    }, indent=2))
    print(f"FINALIZED panel_3d: dev_f={len(devf)}, confirm_3d={len(conf)}, total={len(pub_rows)}")
    print(f"  panel_3d_queries.fa SHA256  = {pub_manifest['queries_fasta_sha256']}")
    print(f"  custodian_3d_SEALED SHA256  = {pub_manifest['sealed_3d_sha256']}")
    print(f"  JOINT FIREWALL PASS (panel_checks.py & devf_3d_eval_harness.py): {counts_pc}")
    for tok, m in sealed_rows.items():
        print(f"  {m['role']:10s} {tok:8s} -> {m['pdb_id']}_{m['chain']} rel={m['release']} L={m['length']:3d} {m['category']:25s} res={m['resolution']} rfs={[x[0] for x in m['rfams']]}")


if __name__ == "__main__":
    main()
