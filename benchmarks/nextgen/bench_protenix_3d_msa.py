#!/usr/bin/env python3
"""Zero-leakage Post-2021 RNA 3D Folding Benchmark using official Protenix-v2 (cutoff 2021-09-30).

Compares downstream 3D folding accuracy (C1' lDDT30, RNA TM-score, Kabsch RMSD, pLDDT) across:
  - query_only: No MSA (single sequence)
  - unclustered_28m: Unclustered full-scale Riboseek GPU (28.92M seqs across rfam+nt+rnacentral)
  - ultra_c90_direct: ultra-rmsa --mode fast --refine none on Full-Scale AF3 Linclust-90 GPU DB
  - ultra_c90_cmalign: ultra-rmsa --mode fast --refine cmalign (ZERO cmcalibrate!) on Full-Scale AF3 Linclust-90 GPU DB
  - (optional) strict_dev500: ultra-rmsa --mode strict (0-bit opt7) on 500MB DEV DB
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
torch.set_num_threads(4)
torch.set_num_interop_threads(2)

os.environ.setdefault("PROTENIX_ROOT_DIR", "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/gx/data/protenix")
os.environ.setdefault("LAYERNORM_TYPE", "torch")
PROTENIX_ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix")
sys.path.insert(0, str(PROTENIX_ROOT))

from configs.configs_base import configs as configs_base
from configs.configs_data import data_configs
from configs.configs_inference import inference_configs
from configs.configs_model_type import model_configs
from protenix.config.config import parse_configs
from protenix.data.inference.infer_dataloader import get_inference_dataloader
from protenix.model.protenix import Protenix
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import to_device


def kabsch_fit(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.ones(len(x), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    ws = max(1e-12, float(w.sum()))
    cx = (x * w[:, None]).sum(axis=0) / ws
    cy = (y * w[:, None]).sum(axis=0) / ws
    xc, yc = x - cx, y - cy
    U, _, Vt = np.linalg.svd((xc * w[:, None]).T @ yc)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1.0
        R = Vt.T @ U.T
    return (xc @ R.T) + cy


def kabsch_rmsd(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or len(x) != len(y):
        return float("nan")
    xf = kabsch_fit(x, y)
    return float(np.sqrt(np.mean(np.sum((xf - y) ** 2, axis=1))))


def rna_d0(n: int) -> float:
    if n <= 11:
        return 0.3
    if n <= 15:
        return 0.4
    if n <= 19:
        return 0.5
    if n <= 23:
        return 0.6
    if n <= 29:
        return 0.7
    return max(0.7, 0.6 * math.sqrt(n - 0.5) - 2.5)


def rna_tm_score(x: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    if n < 3 or len(x) != n:
        return 0.0
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    scale = rna_d0(n)
    best = 0.0
    widths = sorted({n, max(3, n // 2), max(3, n // 4), min(8, n)}, reverse=True)
    for width in widths:
        starts = np.unique(np.linspace(0, n - width, min(6, 1 + n - width), dtype=int))
        for start in starts:
            w = np.zeros(n, dtype=np.float64)
            w[start : start + width] = 1.0
            prev = -1.0
            for _ in range(20):
                dd = np.sum((kabsch_fit(xf, yf, w) - yf) ** 2, axis=1)
                v = 1.0 / (1.0 + dd / (scale * scale))
                sc = float(v.sum() / n)
                if sc > best:
                    best = sc
                if abs(sc - prev) < 1e-7:
                    break
                prev = sc
                w = v * v
    return best


def rna_c1_lddt30(pred_c1: np.ndarray, ref_c1: np.ndarray, radius: float = 30.0) -> float:
    if pred_c1.shape != ref_c1.shape or len(ref_c1) < 3:
        return 0.0
    dp = np.linalg.norm(pred_c1[:, None, :] - pred_c1[None, :, :], axis=-1)
    dr = np.linalg.norm(ref_c1[:, None, :] - ref_c1[None, :, :], axis=-1)
    mask = (dr < radius) & (dr > 1e-4)
    np.fill_diagonal(mask, False)
    if not mask.any():
        return 0.0
    diff = np.abs(dp - dr)[mask]
    return float(0.25 * ((diff < 0.5).mean() + (diff < 1.0).mean() + (diff < 2.0).mean() + (diff < 4.0).mean()))


def build_protenix_model(model_name: str, ckpt_path: Path, device: torch.device, dtype: str = "bf16"):
    base = {**configs_base, **{"data": data_configs}, **inference_configs}
    merged = copy.deepcopy(base)

    def deep_update(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                deep_update(d[k], v)
            else:
                d[k] = v

    deep_update(merged, model_configs[model_name])
    merged["model_name"] = model_name
    merged["load_checkpoint_dir"] = str(ckpt_path.parent)
    merged["load_strict"] = True
    merged["dtype"] = dtype
    merged["use_msa"] = True
    merged["use_rna_msa"] = True
    merged["use_template"] = False
    merged["model"]["N_cycle"] = 10
    merged["sample_diffusion"]["N_sample"] = 5
    merged["sample_diffusion"]["N_step"] = 200
    merged["need_atom_confidence"] = True
    merged["triangle_attention"] = "torch"
    merged["triangle_multiplicative"] = "torch"

    cfg = parse_configs(configs=merged, fill_required_with_null=True)
    # Skip wasted 464M-param CPU scipy truncnorm.rvs init (overwritten immediately by strict=True ckpt load!)
    import protenix.model.triangular.layers as _pt_layers
    import protenix.model.modules.primitives as _pt_prim
    _orig_l, _orig_p = _pt_layers.trunc_normal_init_, _pt_prim.trunc_normal_init_
    _noop = lambda weights, scale=1.0, fan="fan_in": None
    _pt_layers.trunc_normal_init_ = _noop
    _pt_prim.trunc_normal_init_ = _noop
    try:
        model = Protenix(cfg).to(device)
    finally:
        _pt_layers.trunc_normal_init_ = _orig_l
        _pt_prim.trunc_normal_init_ = _orig_p
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model"]
    if next(iter(sd.keys())).startswith("module."):
        sd = {k[len("module.") :]: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, cfg


def predict_and_score(
    model,
    cfg,
    name: str,
    seq: str,
    ref_c1: np.ndarray,
    a3m_path: Optional[Path],
    work_dir: Path,
    n_cycle: int = 10,
    n_sample: int = 5,
    seed: int = 42,
    dtype: str = "bf16",
) -> Dict[str, object]:
    rna_entry: Dict[str, object] = {"sequence": seq, "count": 1}
    if a3m_path is not None and a3m_path.exists():
        rna_entry["unpairedMsaPath"] = str(a3m_path)
        cfg.use_msa = True
        cfg.use_rna_msa = True
    else:
        cfg.use_msa = False
        cfg.use_rna_msa = False

    tmp_json = work_dir / f"_in_{name}_{os.getpid()}.json"
    tmp_json.write_text(json.dumps([{"name": name, "sequences": [{"rnaSequence": rna_entry}]}]))
    cfg.input_json_path = str(tmp_json)
    cfg.model.N_cycle = int(n_cycle)
    cfg.sample_diffusion.N_sample = int(n_sample)
    cfg.dtype = dtype
    model.configs = cfg

    t_feat0 = time.perf_counter()
    dl = get_inference_dataloader(configs=cfg)
    data, atom_array, err = next(iter(dl))[0]
    tmp_json.unlink(missing_ok=True)
    if err:
        raise RuntimeError(f"Protenix dataloader error for {name}: {err}")
    feat_s = time.perf_counter() - t_feat0

    device = next(model.parameters()).device
    data = to_device(data, device)
    seed_everything(seed, deterministic=False)

    amp_enabled = dtype == "bf16"
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        pred, _, _ = model(
            input_feature_dict=data["input_feature_dict"],
            label_full_dict=None,
            label_dict=None,
            mode="inference",
            mc_dropout_apply_rate=0.0,
        )
    torch.cuda.synchronize(device)
    infer_s = time.perf_counter() - t0

    coords = pred["coordinate"].detach().float().cpu().numpy()  # [N_sample, N_atom, 3]
    c1_mask = np.array([str(a).strip() == "C1'" for a in atom_array.atom_name])
    assert int(c1_mask.sum()) == len(ref_c1), f"{name}: C1' count {c1_mask.sum()} != ref {len(ref_c1)}"

    # Extract per-sample confidence ranking score if available
    plddt_vals = None
    if "summary_confidence" in pred and isinstance(pred["summary_confidence"], list):
        plddt_vals = [float(sc.get("plddt", sc.get("ranking_score", 0.0))) for sc in pred["summary_confidence"]]
    elif "plddt" in pred:
        p_arr = pred["plddt"].detach().float().cpu().numpy()
        plddt_vals = [float(p_arr[i].mean()) for i in range(coords.shape[0])]

    sample_metrics = []
    for si in range(coords.shape[0]):
        pc1 = coords[si, c1_mask, :]
        tm = rna_tm_score(pc1, ref_c1)
        ld = rna_c1_lddt30(pc1, ref_c1)
        rm = kabsch_rmsd(pc1, ref_c1)
        sc = plddt_vals[si] if plddt_vals is not None else 0.0
        sample_metrics.append({"tm": round(tm, 4), "lddt30": round(ld, 4), "rmsd": round(rm, 3), "plddt": round(sc, 4)})

    best_by_tm = max(sample_metrics, key=lambda m: m["tm"])
    top1_by_conf = max(sample_metrics, key=lambda m: m["plddt"]) if plddt_vals is not None else sample_metrics[0]

    msa_depth = 1
    if "msa" in data["input_feature_dict"]:
        msa_t = data["input_feature_dict"]["msa"]
        msa_depth = int(msa_t.shape[-2]) if msa_t.ndim >= 2 else int(msa_t.shape[0])

    return {
        "msa_depth_fed": msa_depth,
        "feat_s": round(feat_s, 2),
        "infer_s": round(infer_s, 2),
        "top1_by_plddt": top1_by_conf,
        "best_of_5": best_by_tm,
        "mean_tm": round(float(np.mean([m["tm"] for m in sample_metrics])), 4),
        "mean_lddt30": round(float(np.mean([m["lddt30"] for m in sample_metrics])), 4),
        "mean_rmsd": round(float(np.mean([m["rmsd"] for m in sample_metrics])), 3),
        "samples": sample_metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True, help="JSON list of {pdb, L, seq, c1_npy, arms: {arm_name: a3m_path_or_null}}")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--model-name", default="protenix-v2")
    ap.add_argument("--ckpt", type=Path, default=PROTENIX_ROOT / "checkpoint/protenix-v2.pt")
    ap.add_argument("--n-cycle", type=int, default=10)
    ap.add_argument("--n-sample", type=int, default=5)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    t_ld = time.perf_counter()
    model, cfg = build_protenix_model(args.model_name, args.ckpt, device=device, dtype=args.dtype)
    print(f"Loaded {args.model_name} ({args.dtype}) on {torch.cuda.get_device_name(0)} in {time.perf_counter()-t_ld:.2f}s", flush=True)

    items = json.loads(args.manifest.read_text())
    work_dir = args.out_json.parent
    work_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "model_name": args.model_name,
        "ckpt": str(args.ckpt),
        "n_cycle": args.n_cycle,
        "n_sample": args.n_sample,
        "dtype": args.dtype,
        "seed": args.seed,
        "targets": {},
    }

    arm_agg: Dict[str, Dict[str, List[float]]] = {}
    for item in items:
        pid = item["pdb"]
        seq = item["seq"].upper().replace("T", "U")
        ref_c1 = np.load(item["c1_npy"])
        print(f"\n=== Target {pid} (L={len(seq)}, date={item.get('release_date', '?')}) ===", flush=True)
        t_res = {"L": len(seq), "release_date": item.get("release_date", ""), "arms": {}}
        for arm_name, a3m_str in item["arms"].items():
            a3m_p = Path(a3m_str) if a3m_str else None
            m = predict_and_score(
                model, cfg, f"{pid}_{arm_name}", seq, ref_c1, a3m_p, work_dir,
                n_cycle=args.n_cycle, n_sample=args.n_sample, seed=args.seed, dtype=args.dtype,
            )
            t_res["arms"][arm_name] = m
            arm_agg.setdefault(arm_name, {"top1_tm": [], "best_tm": [], "top1_lddt": [], "best_lddt": [], "top1_rmsd": [], "best_rmsd": []})
            arm_agg[arm_name]["top1_tm"].append(m["top1_by_plddt"]["tm"])
            arm_agg[arm_name]["best_tm"].append(m["best_of_5"]["tm"])
            arm_agg[arm_name]["top1_lddt"].append(m["top1_by_plddt"]["lddt30"])
            arm_agg[arm_name]["best_lddt"].append(m["best_of_5"]["lddt30"])
            arm_agg[arm_name]["top1_rmsd"].append(m["top1_by_plddt"]["rmsd"])
            arm_agg[arm_name]["best_rmsd"].append(m["best_of_5"]["rmsd"])
            print(
                f"  {arm_name:22s}: msa={m['msa_depth_fed']:5d} | "
                f"top1 TM={m['top1_by_plddt']['tm']:.4f} lDDT={m['top1_by_plddt']['lddt30']:.4f} RMSD={m['top1_by_plddt']['rmsd']:5.2f} | "
                f"best5 TM={m['best_of_5']['tm']:.4f} lDDT={m['best_of_5']['lddt30']:.4f} RMSD={m['best_of_5']['rmsd']:5.2f} | "
                f"infer={m['infer_s']:.1f}s",
                flush=True,
            )
        results["targets"][pid] = t_res

    summary = {}
    for arm, vals in arm_agg.items():
        summary[arm] = {k: round(float(np.mean(v)), 4) for k, v in vals.items()}
    results["summary_mean"] = summary
    print("\n=== SUMMARY MEAN ACROSS TARGETS ===")
    print(json.dumps(summary, indent=2), flush=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
