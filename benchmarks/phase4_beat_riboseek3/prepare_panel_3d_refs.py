#!/usr/bin/env python3
"""Download experimental mmCIF structures for the frozen 12-target panel_3d via Clash proxy,
extract exact full_entity_seq + obs_mask + float64 ref_c1.npy + residue_map.json, and build
the exact manifest JSON for frozen `bench_protenix_3d_msa.py` (S_opt vs W2, plus optional query_only).
"""

from __future__ import annotations

import hashlib
import json
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi
import numpy as np

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
sys.path.insert(0, str(ROOT / "work_agy/exp_probes/p2_track2_bench"))
from build_s46_audit_bundle import extract_entity_residue_map

PROXY_URL = "http://127.0.0.1:7890"
SEALED_3D = ROOT / "work_agy/exec92/panel_3d/custodian_3d_SEALED.json"
PUB_3D = ROOT / "work_agy/exec92/panel_3d/public_manifest.json"
EXEC93_P3D_S = ROOT / "work_codex1/exec93/run1/panel_3d/ab_S_opt/msas"
EXEC93_P3D_W = ROOT / "work_codex1/exec93/run1/panel_3d/ab_W2/msas"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def make_opener() -> urllib.request.OpenerDirector:
    ctx = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL}),
        urllib.request.HTTPSHandler(context=ctx),
    )


def download_cif(opener: urllib.request.OpenerDirector, pdb_id: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 0:
        return
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif"
    req = urllib.request.Request(url, headers={"User-Agent": "Ultra-RNA-MSA/exec94-3d-refs"})
    with opener.open(req, timeout=60) as resp:
        data = resp.read()
    assert len(data) > 500, f"Empty/small CIF for {pdb_id}"
    tmp = dst.with_suffix(".cif.tmp")
    tmp.write_bytes(data)
    tmp.rename(dst)


def main() -> None:
    out_dir = ROOT / "work_agy/exec94/panel_3d_refs"
    cif_dir = out_dir / "cifs"
    rmap_dir = out_dir / "residue_maps"
    c1_dir = out_dir / "ref_c1"
    for d in (out_dir, cif_dir, rmap_dir, c1_dir):
        d.mkdir(parents=True, exist_ok=True)

    pub = json.loads(PUB_3D.read_text())
    assert sha256_file(SEALED_3D) == pub["sealed_3d_sha256"], "SEALED 3D SHA mismatch!"
    sealed = json.loads(SEALED_3D.read_text())
    targets = sealed["targets"]

    opener = make_opener()
    manifest_items = []
    audit_rows = []
    for q in pub["queries"]:
        tok = q["query_id"]
        meta = targets[tok]
        pdb_id = meta["pdb_id"].upper()
        ent_num = meta["rcsb_id"].split("_", 1)[1]
        pref_ch = meta["chain"]
        cif_p = cif_dir / f"{pdb_id}.cif"
        download_cif(opener, pdb_id, cif_p)

        rmap = extract_entity_residue_map(cif_p, target_entity_id=ent_num, preferred_auth_chains=[pref_ch])
        assert rmap is not None, f"Failed extract_entity_residue_map for {tok} ({pdb_id}_{ent_num})"

        expected_rna = meta["seq_rna"].upper().replace("T", "U")
        extracted_rna = rmap["full_entity_seq"].upper().replace("T", "U")
        assert extracted_rna == expected_rna, (
            f"Sequence mismatch on {tok} ({pdb_id}): extracted len={len(extracted_rna)} vs expected len={len(expected_rna)}\n"
            f"  ext={extracted_rna}\n  exp={expected_rna}"
        )

        # Save canonical full-entity C1' coords and residue_map.json
        coords_all = np.asarray(rmap["coords_all"], dtype=np.float64)
        obs_mask = [bool(x) for x in rmap["obs_mask"]]
        assert len(obs_mask) == len(expected_rna) and sum(obs_mask) == len(coords_all), f"mask/coord mismatch on {tok}"
        assert len(coords_all) >= 30 and np.all(np.isfinite(coords_all)), f"bad coords on {tok}"

        c1_path = c1_dir / f"{tok}_ref_c1.npy"
        np.save(c1_path, coords_all, allow_pickle=False)

        rmap_path = rmap_dir / f"{tok}_residue_map.json"
        rmap_clean = {
            "token": tok,
            "pdb_id": pdb_id,
            "rcsb_id": meta["rcsb_id"],
            "role": meta["role"],
            "release_date": meta["release"],
            "category": meta["category"],
            "label_asym_id": rmap["label_asym_id"],
            "auth_asym_id": rmap["auth_asym_id"],
            "full_entity_seq": expected_rna,
            "obs_mask": obs_mask,
            "n_full": len(expected_rna),
            "n_obs": int(sum(obs_mask)),
            "obs_frac": round(sum(obs_mask) / len(expected_rna), 4),
            "cif_sha256": sha256_file(cif_p),
            "ref_c1_sha256": sha256_file(c1_path),
            "n_mod_residues": len(rmap.get("mod_res_map", [])),
        }
        rmap_path.write_text(json.dumps(rmap_clean, indent=2) + "\n")

        s_a3m = EXEC93_P3D_S / f"{tok}.a3m"
        w_a3m = EXEC93_P3D_W / f"{tok}.a3m"
        assert s_a3m.is_file() and w_a3m.is_file(), f"missing exec93 A3M for {tok}"
        s_sha = sha256_file(s_a3m)
        w_sha = sha256_file(w_a3m)

        manifest_items.append({
            "pdb": tok,
            "pdb_id_true": pdb_id,
            "role": meta["role"],
            "category": meta["category"],
            "release_date": meta["release"],
            "seq": expected_rna,
            "residue_map_path": str(rmap_path.resolve()),
            "c1_npy": str(c1_path.resolve()),
            "msa_inputs_identical": (s_sha == w_sha),
            "arms": {
                "S_opt": str(s_a3m.resolve()),
                "W2": str(w_a3m.resolve()),
                "query_only": None,
            },
        })
        audit_rows.append({
            "token": tok,
            "pdb_id": pdb_id,
            "chain": rmap["auth_asym_id"],
            "role": meta["role"],
            "release": meta["release"],
            "category": meta["category"],
            "n_full": len(expected_rna),
            "n_obs": int(sum(obs_mask)),
            "obs_frac": rmap_clean["obs_frac"],
            "msa_inputs_identical": (s_sha == w_sha),
            "s_a3m_sha256": s_sha,
            "w_a3m_sha256": w_sha,
            "ref_c1_sha256": rmap_clean["ref_c1_sha256"],
            "cif_sha256": rmap_clean["cif_sha256"],
        })
        print(
            f"  OK {tok:8s} ({pdb_id}_{rmap['auth_asym_id']} {meta['role']:10s} rel={meta['release']}): "
            f"obs={sum(obs_mask):3d}/{len(expected_rna):3d} ({100*sum(obs_mask)/len(expected_rna):5.1f}%) "
            f"msa_same={str(s_sha==w_sha):5s} [{meta['category']}]",
            flush=True,
        )

    man_path = out_dir / "protenix_panel_3d_manifest.json"
    man_path.write_text(json.dumps(manifest_items, indent=2) + "\n")
    (out_dir / "panel_3d_refs_audit.json").write_text(json.dumps({
        "n_targets": len(audit_rows),
        "n_identical_msa_pairs": sum(1 for r in audit_rows if r["msa_inputs_identical"]),
        "n_different_msa_pairs": sum(1 for r in audit_rows if not r["msa_inputs_identical"]),
        "manifest_sha256": sha256_file(man_path),
        "targets": audit_rows,
    }, indent=2) + "\n")
    print(f"PREPARED ALL {len(manifest_items)} 3D REFS -> {man_path} (SHA256={sha256_file(man_path)})")


if __name__ == "__main__":
    main()
