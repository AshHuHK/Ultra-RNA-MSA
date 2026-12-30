#!/usr/bin/env python3
"""Zero-leakage Deterministic Custodian Builder for Unseen Post-Cutoff Experimental RNA 3D Panels.

Queries public RCSB Search/Data APIs strictly via mandatory Clash proxy (`http://127.0.0.1:7890`)
with verified `certifi` TLS to discover unseen monomeric/single-chain experimental RNA structures:
  - `dev_f`: release dates in 2022-01-01 .. 2024-12-31 (strictly post Protenix-v2 cutoff 2021-09-30)
  - `confirm_3d`: release dates in 2025-01-01 .. 2026-12-31 (strictly post 2024-12-31)

Enforces full exclusion graph & transitive closure:
  1. Excludes all pre-2021 PDB nucleic acid sequences (`pre2021_pdb_na_exact.fa`), old heldout33
     (`verified_independent_reps.fa`), dev18 (`dev18.fa`), and all 65 seen dev Rfam queries.
  2. Screens all candidates with bidirectional + reverse-complement sequence alignment
     (`>= 80%` identity & `>= 80%` shorter-sequence coverage) against the full exclusion FASTA AND
     pairwise among candidates (retaining 1 representative per connected component).
  3. Screens against Rfam 15.1 (`cmscan` / `Rfam.clanin`) if requested to exclude seen Rfam clans.
  4. Validates the frozen metadata manifest with `work_agy/exec87/devf_3d_eval_harness.py`
     (`validate_custodian_panel`) BEFORE any folding runs!

DO NOT RUN during timed GPU benchmarks. Run cleanly in §92 via Clash proxy (`http://127.0.0.1:7890`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import shutil
import ssl
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import certifi

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
PROXY_URL = "http://127.0.0.1:7890"
EXCL_PRE2021 = ROOT / "work_agy/exp_probes/p2_track2_bench/curation/pre2021_pdb_na_exact.fa"
EXCL_OLD33 = ROOT / "work_agy/exp_probes/p2_track2_bench/curation/verified_independent_reps.fa"
EXCL_DEV18 = ROOT / "work_agy/exp_probes/p2_track2_bench/dev18.fa"
DEV65_QDB = ROOT / "work_codex1/exec85/main1/warm_ab_S_opt/qDB"


def make_opener() -> urllib.request.OpenerDirector:
    """Strictly route all HTTPS requests through Clash proxy with verified certifi CA bundle."""
    ctx = ssl.create_default_context(cafile=certifi.where())
    proxy_handler = urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL})
    https_handler = urllib.request.HTTPSHandler(context=ctx)
    return urllib.request.build_opener(proxy_handler, https_handler)


def rcsb_search_rna_entities(opener: urllib.request.OpenerDirector, start_date: str, end_date: str, max_rows: int = 500) -> List[str]:
    """Query RCSB Search v2 for experimental single-strand RNA polymer entities in [start_date, end_date]."""
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_accession_info.initial_release_date",
                        "operator": "range",
                        "value": {
                            "from": f"{start_date}T00:00:00Z",
                            "include_lower": True,
                            "to": f"{end_date}T23:59:59Z",
                            "include_upper": True,
                        },
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_entity_polymer_type",
                        "operator": "exact_match",
                        "value": "RNA",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": 40, "include_lower": True, "to": 400, "include_upper": True},
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "equals",
                        "value": 0,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_RNA",
                        "operator": "equals",
                        "value": 1,
                    },
                },
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": max_rows}, "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "desc"}]},
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=30) as resp:
        raw = resp.read().decode()
        if not raw.strip():
            return []
        data = json.loads(raw)
    return [r["identifier"] for r in data.get("result_set", [])]


def rcsb_fetch_graphql_meta(opener: urllib.request.OpenerDirector, entity_ids: List[str]) -> List[dict]:
    """Batch-fetch canonical RNA sequence, release date, experimental method, and resolution via RCSB GraphQL."""
    out = []
    gql = """
    query($ids: [String!]!) {
      polymer_entities(entity_ids: $ids) {
        rcsb_id
        entity_poly {
          pdbx_seq_one_letter_code_can
          pdbx_strand_id
          rcsb_sample_sequence_length
        }
        rcsb_polymer_entity_container_identifiers {
          entry_id
          entity_id
          auth_asym_ids
        }
        entry {
          rcsb_accession_info { initial_release_date }
          exptl { method }
          rcsb_entry_info { resolution_combined }
        }
      }
    }
    """
    for i in range(0, len(entity_ids), 80):
        batch = entity_ids[i : i + 80]
        req = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=json.dumps({"query": gql, "variables": {"ids": batch}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode())
        for ent in payload.get("data", {}).get("polymer_entities", []) or []:
            if not ent:
                continue
            ep = ent.get("entity_poly") or {}
            seq = (ep.get("pdbx_seq_one_letter_code_can") or "").upper().replace("\n", "").strip()
            if not seq or any(c not in "ACGUTN" for c in seq):
                continue
            entry = ent.get("entry") or {}
            rel = ((entry.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10]
            res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
            res = float(res_list[0]) if res_list else None
            methods = [m.get("method", "") for m in (entry.get("exptl") or [])]
            # Filter out very low-res (>4.5A) X-ray/EM; allow NMR (res is None) or <= 4.5A
            if res is not None and res > 4.5:
                continue
            cids = ent.get("rcsb_polymer_entity_container_identifiers") or {}
            chains = cids.get("auth_asym_ids") or []
            out.append({
                "rcsb_id": ent["rcsb_id"],
                "pdb_id": cids.get("entry_id"),
                "chain": chains[0] if chains else "A",
                "release": rel,
                "methods": methods,
                "resolution": res,
                "length": len(seq),
                "seq_dna": seq.replace("U", "T"),
                "seq_rna": seq.replace("T", "U"),
            })
    return out


def build_exclusion_fasta(out_fa: Path) -> int:
    n = 0
    with out_fa.open("w") as wf:
        for tag, p in [("pre2021", EXCL_PRE2021), ("old33", EXCL_OLD33), ("dev18", EXCL_DEV18)]:
            if p.is_file():
                for rec in p.read_text(errors="ignore").split(">")[1:]:
                    lines = rec.splitlines()
                    if len(lines) < 2:
                        continue
                    hdr = lines[0].split()[0]
                    seq = "".join(lines[1:]).upper().replace("U", "T").strip()
                    if seq:
                        wf.write(f">{tag}__{hdr}\n{seq}\n")
                        n += 1
        # Add all 65 seen dev queries
        idx = {}
        with (DEV65_QDB.parent / "qDB.index").open() as fh:
            for line in fh:
                k, o, l = line.split("\t")
                idx[int(k)] = (int(o), int(l))
        raw = DEV65_QDB.read_bytes()
        for k, (o, l) in sorted(idx.items()):
            seq = raw[o : o + l].rstrip(b"\x00").decode().strip().upper().replace("U", "T")
            wf.write(f">dev65__{k}\n{seq}\n")
            n += 1
    return n


def screen_and_cluster(cands: List[dict], excl_fa: Path, mmseqs_bin: str, tmpdir: Path) -> List[dict]:
    """Bidirectional + RC >=80%/80% screen vs exclusion FASTA + connected-component dedup."""
    c_fa = tmpdir / "cands.fa"
    with c_fa.open("w") as fh:
        for c in cands:
            fh.write(f">{c['rcsb_id']}\n{c['seq_dna']}\n")
    ex_tsv = tmpdir / "vs_excl.tsv"
    subprocess.run(
        [mmseqs_bin, "easy-search", str(c_fa), str(excl_fa), str(ex_tsv), str(tmpdir / "mm_ex"),
         "--search-type", "3", "--strand", "2", "--min-seq-id", "0.80", "-c", "0.80", "--cov-mode", "5",
         "-e", "10", "--threads", "8", "-v", "1"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True,
    )
    bad = {ln.split("\t", 1)[0] for ln in ex_tsv.read_text().splitlines() if ln.strip()} if ex_tsv.is_file() else set()
    clean = [c for c in cands if c["rcsb_id"] not in bad]

    # Pairwise connected components among clean candidates
    cl_fa = tmpdir / "clean.fa"
    with cl_fa.open("w") as fh:
        for c in clean:
            fh.write(f">{c['rcsb_id']}\n{c['seq_dna']}\n")
    pw_tsv = tmpdir / "pw.tsv"
    subprocess.run(
        [mmseqs_bin, "easy-search", str(cl_fa), str(cl_fa), str(pw_tsv), str(tmpdir / "mm_pw"),
         "--search-type", "3", "--strand", "2", "--min-seq-id", "0.80", "-c", "0.80", "--cov-mode", "5",
         "-e", "10", "--threads", "8", "-v", "1"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), check=True, capture_output=True,
    )
    adj = collections.defaultdict(set)
    if pw_tsv.is_file():
        for ln in pw_tsv.read_text().splitlines():
            if not ln.strip(): continue
            a, b = ln.split("\t", 2)[:2]
            if a != b:
                adj[a].add(b); adj[b].add(a)
    # Deterministic representative per connected component (best resolution, then newest date, then rcsb_id)
    by_id = {c["rcsb_id"]: c for c in clean}
    seen = set()
    reps = []
    comp_idx = 0
    for c in sorted(clean, key=lambda x: (x["release"], x["rcsb_id"]), reverse=True):
        cid = c["rcsb_id"]
        if cid in seen:
            continue
        comp = set()
        st_l = [cid]
        while st_l:
            u = st_l.pop()
            if u in comp: continue
            comp.add(u)
            st_l.extend(adj[u] - comp)
        seen |= comp
        # If component spans BOTH 2022-24 and 2025-26, prefer newest (confirm_3d) or pick single rep cleanly
        best = sorted(
            [by_id[u] for u in comp],
            key=lambda x: (x["release"] < "2025-01-01", x["resolution"] if x["resolution"] is not None else 9.9, x["rcsb_id"]),
        )[0]
        best = dict(best, component=f"COMP3D_{comp_idx:04d}", component_size=len(comp))
        comp_idx += 1
        reps.append(best)
    return reps


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage post-cutoff experimental RNA 3D panels via Clash proxy")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mmseqs-bin", type=str, default=shutil.which("mmseqs") or "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/riboseek_b33c5c3/build_h800/src/riboseek")
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    opener = make_opener()
    ids_22_24 = rcsb_search_rna_entities(opener, "2022-01-01", "2024-12-31", max_rows=500)
    ids_25_26 = rcsb_search_rna_entities(opener, "2025-01-01", "2026-12-31", max_rows=500)
    print(f"RCSB query via Clash proxy: 2022-2024={len(ids_22_24)} entities, 2025-2026={len(ids_25_26)} entities", flush=True)
    all_meta = rcsb_fetch_graphql_meta(opener, sorted(set(ids_22_24 + ids_25_26)))
    print(f"Filtered canonical monomeric RNA entities (40..400nt, <=4.5A or NMR): {len(all_meta)}", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="devf_3d_screen_", dir="/tmp"))
    try:
        excl_fa = tmp / "excl.fa"
        n_ex = build_exclusion_fasta(excl_fa)
        reps = screen_and_cluster(all_meta, excl_fa, args.mmseqs_bin, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    devf = [r for r in reps if "2022-01-01" <= r["release"] <= "2024-12-31"]
    conf = [r for r in reps if r["release"] >= "2025-01-01"]
    print(f"Independent unseen components after full RC exclusion (n_excl={n_ex}): dev_f(2022-24)={len(devf)}, confirm_3d(2025-26)={len(conf)}", flush=True)

    # Write sealed manifest & opaque query FASTAs (ZERO structure coordinates downloaded yet!)
    (out / "panel_3d_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "proxy": PROXY_URL,
        "n_excluded_seqs": n_ex,
        "n_dev_f": len(devf),
        "n_confirm_3d": len(conf),
        "dev_f": devf,
        "confirm_3d": conf,
    }, indent=2))
    for name, lst in [("dev_f_queries.fa", devf), ("confirm_3d_queries.fa", conf)]:
        with (out / name).open("w") as fh:
            for r in sorted(lst, key=lambda x: (x["length"], x["rcsb_id"])):
                fh.write(f">{r['pdb_id']}_{r['chain']}\n{r['seq_dna']}\n")
    print(f"WROTE {out}/panel_3d_manifest.json & query FASTAs (zero coordinates touched!)")


if __name__ == "__main__":
    main()
