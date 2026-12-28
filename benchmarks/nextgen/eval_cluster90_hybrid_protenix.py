#!/usr/bin/env python3
"""Evaluate 90%-clustered (cov 0.8 bidir) Riboseek GPU -> qcmsearch hybrid vs opt7 & unclustered N1."""
import gzip, json, os, re, subprocess, sys, tempfile, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

os.environ["PROTENIX_ROOT_DIR"] = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/gx/data/protenix"
sys.path.insert(0, "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix")
from protenix.data.inference.json_to_feature import SampleDictToFeatures
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer

RMSA = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
BIN = RMSA / "work_agy/rmsa-opt/bin"
W = Path("/tmp/cluster90_eval")
QUERIES = ("r_le300_01", "r_b301_450_01", "r_gt450_01")

OPT7_S = {"r_le300_01": 38.81, "r_b301_450_01": 230.27, "r_gt450_01": 911.92}
A1_S = {"r_le300_01": 1129.13, "r_b301_450_01": 1059.01, "r_gt450_01": 6936.37}
UNCLU_N1_S = {"r_le300_01": 5.252, "r_b301_450_01": 6.744, "r_gt450_01": 9.177}

def norm_acc(h: str) -> str:
    return re.sub(r"_\d+_\d+_[fr]$", "", h.split()[0].split("/")[0])

def parse_fasta(path: Path):
    recs, hdr, buf = [], None, []
    for ln in path.read_text(errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(buf)))
            hdr, buf = ln[1:], []
        else:
            buf.append(ln)
    if hdr is not None:
        recs.append((hdr, "".join(buf)))
    return recs

def a3m_to_afa_text(recs):
    out = []
    for h, s in recs:
        aln = "".join(c for c in s if not c.islower()).upper().replace("T", "U")
        out.append(f">{h}\n{aln}\n")
    return "".join(out)

def afa_to_a3m_text(recs):
    q_aln = recs[0][1]
    out = []
    for h, s in recs:
        chars = []
        for a, b in zip(q_aln, s):
            if a != "-":
                chars.append(b.upper().replace("T", "U"))
            elif b != "-":
                chars.append(b.lower().replace("t", "u"))
        out.append(f">{h}\n{''.join(chars)}\n")
    return "".join(out)

def calc_nf(afa_text: str) -> float:
    with tempfile.NamedTemporaryFile("w", suffix=".afa", delete=False) as f:
        f.write(afa_text)
        p = f.name
    try:
        r = subprocess.run([str(BIN / "fastNf"), p], capture_output=True, text=True, check=True)
        return float(r.stdout.strip().split()[-1])
    finally:
        os.unlink(p)

def protenix_msa_feat(q_seq: str, a3m_path: Path):
    sd = {"name": "probe", "sequences": [{"rnaSequence": {"sequence": q_seq, "count": 1, "unpairedMsaPath": str(a3m_path)}}]}
    _, atom_array, _ = SampleDictToFeatures(sd).get_feature_dict()
    return InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=sd["sequences"], atom_array=atom_array, use_rna_msa=True
    )

def prof_sim(fa, fb):
    pa, pb = fa["profile"].astype(np.float64), fb["profile"].astype(np.float64)
    l1 = float(np.mean(np.sum(np.abs(pa - pb), axis=-1)))
    cos = float(np.mean(np.sum(pa * pb, axis=-1) / (np.linalg.norm(pa, axis=-1) * np.linalg.norm(pb, axis=-1) + 1e-12)))
    return {"mean_L1_per_pos": round(l1, 4), "mean_cosine": round(cos, 4)}

def find_a3m_by_seq(a3m_dir: Path, q_seq: str):
    q_norm = q_seq.upper().replace("T", "U")
    for p in sorted(a3m_dir.glob("*.a3m")):
        recs = parse_fasta(p)
        if recs:
            s0 = "".join(c for c in recs[0][1] if not c.islower()).replace("-", "").upper().replace("T", "U")
            if s0 == q_norm:
                return p, recs
    return None, []

def load_hits_for_q(tsv_path: Path, q: str):
    hits = []
    seen = set()
    if not tsv_path.exists():
        return hits
    for ln in tsv_path.read_text().splitlines():
        toks = ln.split("\t")
        if len(toks) >= 2 and toks[0] == q:
            acc = norm_acc(toks[1])
            if acc not in seen:
                seen.add(acc)
                hits.append(acc)
    return hits

print("=== 1. Load 90% cluster map & rep FASTA ===", flush=True)
t0 = time.monotonic()
mem2rep = {}
rep_sizes = defaultdict(int)
with (W / "dev500_c90_cluster.tsv").open() as f:
    for ln in f:
        rep, mem = ln.rstrip("\n").split("\t")[:2]
        rn, mn = norm_acc(rep), norm_acc(mem)
        mem2rep[mn] = rn
        rep_sizes[rn] += 1

rep_seqs = {}
for h, s in parse_fasta(W / "dev500_c90_rep_seq.fasta"):
    rep_seqs[norm_acc(h)] = (h, s)
print(f"Loaded {len(mem2rep)} members -> {len(rep_sizes)} clusters, {len(rep_seqs)} rep seqs in {time.monotonic()-t0:.2f}s", flush=True)

# Load GPU timings
gpu_timings = {}
for ln in (W / "gpu_timings.jsonl").read_text().splitlines():
    if ln.strip():
        d = json.loads(ln)
        gpu_timings[d["tag"]] = d

def run_hybrid_qcmsearch(q: str, q_seq: str, hit_accs: list, tag: str):
    cm_path = RMSA / f"runs/pilot_r_dev_opt7_{q}/query.cm"
    qfa_path = W / f"{q}.fa"
    cand_fa = W / f"cands_{tag}_{q}.fa"
    a2m_path = W / f"cm_{tag}_{q}.a2m"
    afa_path = W / f"cm_{tag}_{q}.afa"
    a3m_path = W / f"cm_{tag}_{q}.a3m"

    te0 = time.monotonic()
    n_written = 0
    with cand_fa.open("w") as out:
        for acc in hit_accs:
            if acc in rep_seqs:
                h, s = rep_seqs[acc]
                out.write(f">{h}\n{s}\n")
                n_written += 1
    extract_s = time.monotonic() - te0

    if n_written == 0:
        afa_path.write_text(f">{q}\n{q_seq}\n")
        a3m_path.write_text(f">{q}\n{q_seq}\n")
        return {
            "cands_n": 0, "extract_s": round(extract_s, 3), "qcmsearch_s": 0.0,
            "cm_hit_rows": 0, "cm_unique_accs": set(), "afa_rows": 1,
            "fastNf": round(calc_nf(f">{q}\n{q_seq}\n"), 3), "a3m_path": a3m_path,
        }

    tc0 = time.monotonic()
    subprocess.run(
        [str(BIN / "qcmsearch"), "--noali", "-A", str(a2m_path), "--cpu", "24", str(cm_path), str(cand_fa)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    qcm_s = time.monotonic() - tc0

    # Convert exactly like rMSA addQuery2a2m
    hit_recs = parse_fasta(a2m_path) if a2m_path.exists() and a2m_path.stat().st_size > 0 else []
    if not hit_recs:
        afa_path.write_text(f">{q}\n{q_seq}\n")
        a3m_path.write_text(f">{q}\n{q_seq}\n")
        return {
            "cands_n": n_written, "extract_s": round(extract_s, 3), "qcmsearch_s": round(qcm_s, 3),
            "cm_hit_rows": 0, "cm_unique_accs": set(), "afa_rows": 1,
            "fastNf": round(calc_nf(f">{q}\n{q_seq}\n"), 3), "a3m_path": a3m_path,
        }

    # Pipe through a3m2msa | fastaNA | fixAlnX (exact rMSA pipeline)
    tmp_afa = W / f"cm_{tag}_{q}.tmp.afa"
    cmd_conv = (
        f"{BIN}/a3m2msa {a2m_path} | grep -ohP '^\\S+' | {BIN}/fastaNA - > {tmp_afa}"
    )
    subprocess.run(["bash", "-c", cmd_conv], check=True)
    tmp_recs = parse_fasta(tmp_afa)
    L_tpl = len(tmp_recs[0][1]) if tmp_recs else 0
    if L_tpl == len(q_seq):
        subprocess.run(
            ["bash", "-c", f"cat {qfa_path} {tmp_afa} | {BIN}/fastaOneLine - | {BIN}/fixAlnX - N {afa_path}"],
            check=True,
        )
    else:
        subprocess.run(
            ["bash", "-c", f"{BIN}/clustalo --p1={qfa_path} --p2={tmp_afa} --is-profile --threads=24 | {BIN}/RemoveNonQueryPosition - | {BIN}/fixAlnX - N {afa_path}"],
            check=True,
        )
    afa_recs = parse_fasta(afa_path)
    cm_accs = {norm_acc(h) for h, _ in afa_recs[1:]}
    nf_val = calc_nf(afa_path.read_text())
    a3m_path.write_text(afa_to_a3m_text(afa_recs))
    return {
        "cands_n": n_written, "extract_s": round(extract_s, 3), "qcmsearch_s": round(qcm_s, 3),
        "cm_hit_rows": len(afa_recs) - 1, "cm_unique_accs": cm_accs, "afa_rows": len(afa_recs),
        "fastNf": round(nf_val, 3), "a3m_path": a3m_path,
    }

def recall_metrics(found_accs: set, opt7_accs: set):
    opt7_reps = {mem2rep.get(a, a) for a in opt7_accs}
    direct_ov = len(found_accs & opt7_accs)
    # Member-weighted cluster recall: fraction of opt7 seqs whose 90%-cluster rep was found
    mem_clu_ov = sum(1 for a in opt7_accs if mem2rep.get(a, a) in found_accs)
    # Distinct-cluster recall: fraction of distinct 90%-clusters represented in opt7 that were found
    dist_clu_ov = len(found_accs & opt7_reps)
    return {
        "direct_seq_overlap": f"{direct_ov}/{len(opt7_accs)}",
        "direct_seq_recall": round(direct_ov / max(1, len(opt7_accs)), 4),
        "cluster_member_overlap": f"{mem_clu_ov}/{len(opt7_accs)}",
        "cluster_member_recall": round(mem_clu_ov / max(1, len(opt7_accs)), 4),
        "distinct_cluster_overlap": f"{dist_clu_ov}/{len(opt7_reps)}",
        "distinct_cluster_recall": round(dist_clu_ov / max(1, len(opt7_reps)), 4),
    }

results = {
    "clustering": {
        "tool": "riboseek easy-linclust",
        "params": "--min-seq-id 0.9 -c 0.8 --cov-mode 0 --dbtype 2 --threads 24",
        "raw_seqs": len(mem2rep),
        "rep_seqs": len(rep_sizes),
        "compression_seq_pct": round(len(rep_sizes) / len(mem2rep) * 100, 2),
        "linclust_s": 96.038,
        "gpu_index_build_s": 9.203,
    },
    "gpu_timings": gpu_timings,
    "per_query": {},
}

def _worker_protenix_feat(args):
    key, q_seq, a3m_str = args
    t0 = time.monotonic()
    f = protenix_msa_feat(q_seq, Path(a3m_str))
    return key, {
        "rna_unpair": int(f["rna_unpair_num_alignments"]),
        "del_mean_sum": round(float(f["deletion_mean"].sum()), 3),
        "profile": f["profile"].astype(np.float64),
        "feat_s": round(time.monotonic() - t0, 2),
    }

def prof_sim_arr(pa, pb):
    l1 = float(np.mean(np.sum(np.abs(pa - pb), axis=-1)))
    cos = float(np.mean(np.sum(pa * pb, axis=-1) / (np.linalg.norm(pa, axis=-1) * np.linalg.norm(pb, axis=-1) + 1e-12)))
    return {"mean_L1_per_pos": round(l1, 4), "mean_cosine": round(cos, 4)}

# Stage A: Run all uncontended qcmsearch (24t), fastNf, and recall metrics first
protenix_jobs = []
for q in QUERIES:
    print(f"\n================ {q} (Stage A: qcmsearch + recall + fastNf) ================", flush=True)
    opt7_dir = RMSA / f"runs/pilot_r_dev_opt7_{q}"
    opt7_recs = parse_fasta(opt7_dir / "query.afa")
    q_seq = opt7_recs[0][1].replace("-", "").upper().replace("T", "U")
    opt7_accs = {norm_acc(h) for h, _ in opt7_recs[1:]}
    opt7_reps = {mem2rep.get(a, a) for a in opt7_accs}
    opt7_db_accs = {
        norm_acc(ln[1:])
        for ln in gzip.decompress((opt7_dir / "query.db.gz").read_bytes()).decode().splitlines()
        if ln.startswith(">")
    }
    opt7_db_reps = {mem2rep.get(a, a) for a in opt7_db_accs}

    opt7_a3m_p = W / f"opt7_{q}.a3m"
    opt7_a3m_p.write_text(afa_to_a3m_text(opt7_recs))
    opt7_nf = calc_nf(opt7_dir.joinpath("query.afa").read_text())
    protenix_jobs.append(((q, "opt7", "opt7"), q_seq, str(opt7_a3m_p)))
    print(f"  opt7: afa_rows={len(opt7_recs)} unique_accs={len(opt7_accs)} -> {len(opt7_reps)} distinct 90%-clusters | "
          f"query.db={len(opt7_db_accs)} -> {len(opt7_db_reps)} clusters | fastNf={opt7_nf:.3f}", flush=True)

    q_entry = {
        "L": len(q_seq),
        "opt7_baseline": {
            "wall_s": OPT7_S[q],
            "a1_wall_s": A1_S[q],
            "afa_rows": len(opt7_recs),
            "unique_accs": len(opt7_accs),
            "distinct_90pct_clusters_in_afa": len(opt7_reps),
            "query_db_unique_accs": len(opt7_db_accs),
            "distinct_90pct_clusters_in_db": len(opt7_db_reps),
            "fastNf": round(opt7_nf, 3),
        },
        "modes": {},
    }

    for mode_name, res_dir_name, gpu_tag in [
        ("c90_default_5000_e1e3", f"res_single_{q}", f"single_{q}"),
        ("c90_loose_10000_e10", "res_batch3_loose", "batch3_loose"),
    ]:
        rdir = W / res_dir_name
        hits = load_hits_for_q(rdir / "hits.tsv", q)
        hit_set = set(hits)
        ribo_s = gpu_timings[gpu_tag]["total_s"]

        _, a3m_recs = find_a3m_by_seq(rdir / "a3m", q_seq)
        direct_a3m_p = W / f"direct_{mode_name}_{q}.a3m"
        if a3m_recs:
            direct_a3m_p.write_text("".join(f">{h}\n{s.replace('T','U').replace('t','u')}\n" for h, s in a3m_recs))
            direct_nf = calc_nf(a3m_to_afa_text(a3m_recs))
        else:
            direct_a3m_p.write_text(f">{q}\n{q_seq}\n")
            direct_nf = calc_nf(f">{q}\n{q_seq}\n")
        protenix_jobs.append(((q, mode_name, "direct"), q_seq, str(direct_a3m_p)))

        hyb = run_hybrid_qcmsearch(q, q_seq, hits, mode_name)
        protenix_jobs.append(((q, mode_name, "hybrid"), q_seq, str(hyb["a3m_path"])))
        hyb_total_s = round(ribo_s + hyb["extract_s"] + hyb["qcmsearch_s"], 3)

        m_entry = {
            "riboseek90_direct": {
                "gpu_s": ribo_s,
                "hits_unique_reps": len(hit_set),
                "a3m_rows": len(a3m_recs),
                "fastNf": round(direct_nf, 3),
                "recall_vs_opt7": recall_metrics(hit_set, opt7_accs),
            },
            "hybrid_riboseek90_to_qcmsearch": {
                "riboseek_s": ribo_s,
                "extract_s": hyb["extract_s"],
                "qcmsearch_s": hyb["qcmsearch_s"],
                "total_s": hyb_total_s,
                "speedup_vs_opt7": round(OPT7_S[q] / hyb_total_s, 2),
                "speedup_vs_a1": round(A1_S[q] / hyb_total_s, 2),
                "cands_in": hyb["cands_n"],
                "afa_rows": hyb["afa_rows"],
                "cm_unique_reps": len(hyb["cm_unique_accs"]),
                "fastNf": hyb["fastNf"],
                "nf_ratio_vs_opt7": round(hyb["fastNf"] / max(1e-6, opt7_nf), 4),
                "recall_vs_opt7": recall_metrics(hyb["cm_unique_accs"], opt7_accs),
            },
        }
        q_entry["modes"][mode_name] = m_entry
        print(f"  [{mode_name}]", flush=True)
        print(f"    Riboseek90 direct: {ribo_s:.2f}s | hits={len(hit_set)} | fastNf={direct_nf:.3f} | "
              f"direct_rec={m_entry['riboseek90_direct']['recall_vs_opt7']['direct_seq_recall']:.3f} | "
              f"clu_mem_rec={m_entry['riboseek90_direct']['recall_vs_opt7']['cluster_member_recall']:.3f} | "
              f"dist_clu_rec={m_entry['riboseek90_direct']['recall_vs_opt7']['distinct_cluster_recall']:.3f}", flush=True)
        print(f"    Hybrid (+qcm):     {hyb_total_s:.2f}s ({m_entry['hybrid_riboseek90_to_qcmsearch']['speedup_vs_opt7']}x vs opt7, "
              f"{m_entry['hybrid_riboseek90_to_qcmsearch']['speedup_vs_a1']}x vs A1) | "
              f"qcm={hyb['qcmsearch_s']:.2f}s | cm_reps={len(hyb['cm_unique_accs'])} | fastNf={hyb['fastNf']:.3f} "
              f"({m_entry['hybrid_riboseek90_to_qcmsearch']['nf_ratio_vs_opt7']*100:.1f}% of opt7) | "
              f"direct_rec={m_entry['hybrid_riboseek90_to_qcmsearch']['recall_vs_opt7']['direct_seq_recall']:.3f} | "
              f"clu_mem_rec={m_entry['hybrid_riboseek90_to_qcmsearch']['recall_vs_opt7']['cluster_member_recall']:.3f} | "
              f"dist_clu_rec={m_entry['hybrid_riboseek90_to_qcmsearch']['recall_vs_opt7']['distinct_cluster_recall']:.3f}", flush=True)

    results["per_query"][q] = q_entry

print(f"\n=== Stage B: Parallel Protenix RNA MSA Featurization ({len(protenix_jobs)} MSAs across 6 workers) ===", flush=True)
tp0 = time.monotonic()
feats = {}
with ProcessPoolExecutor(max_workers=6) as ex:
    for key, val in ex.map(_worker_protenix_feat, protenix_jobs):
        feats[key] = val
        print(f"  Protenix feat done: {key} -> n={val['rna_unpair']} del={val['del_mean_sum']} ({val['feat_s']}s)", flush=True)
print(f"All Protenix features done in {time.monotonic()-tp0:.1f}s", flush=True)

for q in QUERIES:
    f0 = feats[(q, "opt7", "opt7")]
    results["per_query"][q]["opt7_baseline"]["protenix_rna_unpair"] = f0["rna_unpair"]
    results["per_query"][q]["opt7_baseline"]["protenix_del_mean_sum"] = f0["del_mean_sum"]
    for mode_name, m_entry in results["per_query"][q]["modes"].items():
        fd = feats[(q, mode_name, "direct")]
        fh = feats[(q, mode_name, "hybrid")]
        m_entry["riboseek90_direct"]["protenix_rna_unpair"] = fd["rna_unpair"]
        m_entry["riboseek90_direct"]["protenix_del_mean_sum"] = fd["del_mean_sum"]
        m_entry["riboseek90_direct"]["protenix_profile_vs_opt7"] = prof_sim_arr(fd["profile"], f0["profile"])
        m_entry["hybrid_riboseek90_to_qcmsearch"]["protenix_rna_unpair"] = fh["rna_unpair"]
        m_entry["hybrid_riboseek90_to_qcmsearch"]["protenix_del_mean_sum"] = fh["del_mean_sum"]
        m_entry["hybrid_riboseek90_to_qcmsearch"]["protenix_profile_vs_opt7"] = prof_sim_arr(fh["profile"], f0["profile"])

out_p = RMSA / "work_agy/cluster90_hybrid_eval.json"
out_p.write_text(json.dumps(results, indent=2) + "\n")
print(f"\nSaved durable report to {out_p}", flush=True)
