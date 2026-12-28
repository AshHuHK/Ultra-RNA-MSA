"""Secondary-structure prior generation: RNAfold MFE and RibonanzaNet2 SHAPE-guided folding."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from .config import ToolPaths


def predict_rnafold_mfe(seq: str, tools: ToolPaths) -> Tuple[str, float]:
    """Run standard ViennaRNA RNAfold --noPS (matches rMSA default)."""
    rnafold = tools.tool("RNAfold")
    t0 = time.monotonic()
    r = subprocess.run(
        [rnafold, "--noPS"],
        input=f">query\n{seq}\n",
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise RuntimeError(f"Unexpected RNAfold output: {r.stdout!r}")
    dbn = lines[2].split()[0]
    return dbn, time.monotonic() - t0


def predict_ribonanza_reactivity(
    seq: str,
    tools: ToolPaths,
    device: str = "cpu",
    channel: str = "ch0",
) -> Tuple[list, float]:
    """Predict per-nucleotide chemical reactivity with local RibonanzaNet2.

    RibonanzaNet2 outputs shape [L, 10] across chemical probing conditions.
    Channel 0 (2A3 SHAPE) probes all 4 nucleotides (A/C/G/U) and matches ViennaRNA's
    Deigan SHAPE pseudo-energy parameterization; averaging all 10 channels dilutes
    G/U reactivity with A/C-specific DMS channels.
    """
    rnet_dir = Path(tools.ribonanza_dir)
    if not rnet_dir.exists():
        raise FileNotFoundError(f"RibonanzaNet2 directory not found: {rnet_dir}")

    if str(rnet_dir) not in sys.path:
        sys.path.insert(0, str(rnet_dir))

    import numpy as np
    import torch
    from extract import load_model, predict  # type: ignore

    t0 = time.monotonic()
    if device == "cpu":
        torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    model = load_model(device)
    react = predict(model, seq.upper().replace("T", "U"), device).astype(np.float32)  # [L, 10]
    if channel == "mean":
        vals = np.clip(react.mean(axis=1), 0.0, 2.5)
    elif channel == "even_2a3":
        vals = np.clip(react[:, 0::2].mean(axis=1), 0.0, 2.5)
    else:
        vals = np.clip(react[:, 0], 0.0, 2.5)
    return vals.tolist(), time.monotonic() - t0


def predict_ribonanza_guided_ss(
    seq: str,
    tools: ToolPaths,
    device: str = "cpu",
    shape_method: str = "D",
    channel: str = "ch0",
) -> Tuple[str, Dict[str, object]]:
    """Predict RNA secondary structure via RibonanzaNet2 reactivity -> RNAfold --shape.

    Uses ViennaRNA's native Deigan et al. (2009) pseudo-free-energy soft constraints
    (--shapeMethod=D, m=1.8, b=-0.6) so thermodynamic stability and neural probing
    priors jointly guide cmbuild secondary-structure seeding.
    """
    react, t_nn = predict_ribonanza_reactivity(seq, tools, device=device, channel=channel)
    rnafold = tools.tool("RNAfold")
    t1 = time.monotonic()
    with tempfile.NamedTemporaryFile("w", suffix=".shape", delete=False) as sf:
        for i, val in enumerate(react, start=1):
            sf.write(f"{i}\t{max(0.0, float(val)):.4f}\n")
        shape_path = Path(sf.name)
    try:
        r = subprocess.run(
            [rnafold, "--noPS", f"--shape={shape_path}", f"--shapeMethod={shape_method}"],
            input=f">query\n{seq}\n",
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        shape_path.unlink(missing_ok=True)
    t_fold = time.monotonic() - t1

    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise RuntimeError(f"Unexpected RNAfold --shape output: {r.stdout!r}")
    dbn = lines[2].split()[0]
    paired_frac = (dbn.count("(") + dbn.count(")")) / max(1, len(dbn))
    meta: Dict[str, object] = {
        "method": "ribonanza_shape_rnafold",
        "device": device,
        "shape_method": shape_method,
        "channel": channel,
        "nn_s": round(t_nn, 3),
        "rnafold_s": round(t_fold, 3),
        "paired_frac": round(paired_frac, 4),
    }
    return dbn, meta


def compute_ss(
    seq: str,
    tools: ToolPaths,
    prior: str = "rnafold",
    device: str = "cpu",
    shape_method: str = "D",
) -> Tuple[str, Dict[str, object]]:
    if prior == "ribonanza":
        return predict_ribonanza_guided_ss(seq, tools, device=device, shape_method=shape_method)
    dbn, dt = predict_rnafold_mfe(seq, tools)
    return dbn, {"method": "rnafold_mfe", "rnafold_s": round(dt, 3)}
