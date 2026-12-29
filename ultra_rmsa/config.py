"""Typed configuration dataclasses with environment-aware auto-discovery."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _first_existing(candidates: List[str], fallback: str = "") -> str:
    for c in candidates:
        if c and Path(c).exists():
            return str(Path(c).resolve())
    return fallback


@dataclass
class ToolPaths:
    """Paths to compiled C/C++/CUDA binaries and helper scripts."""

    rmsa_opt_root: str = field(
        default_factory=lambda: os.environ.get(
            "ULTRA_RMSA_OPT_ROOT",
            "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/rmsa-opt",
        )
    )
    riboseek_bin: str = field(
        default_factory=lambda: os.environ.get(
            "ULTRA_RMSA_RIBOSEEK",
            _first_existing(
                [
                    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/riboseek_b33c5c3/build_h800/src/riboseek",
                    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/visiting/data/tools/riboseek/bin/riboseek",
                    shutil.which("riboseek") or "",
                ]
            ),
        )
    )
    fast_resdb2a3m_bin: str = field(
        default_factory=lambda: os.environ.get(
            "ULTRA_RMSA_FAST_RESDB2A3M",
            _first_existing(
                [
                    str(Path(__file__).resolve().parent.parent / "rmsa-opt/fast_resdb2a3m/fast_resdb2a3m"),
                    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/exp_probes/fast_resdb2a3m",
                    shutil.which("fast_resdb2a3m") or "",
                ]
            ),
        )
    )
    cmalign_bin: str = field(default="")
    esl_sfetch_bin: str = field(default="")
    infernal_gpu_calibrate: str = field(
        default_factory=lambda: os.environ.get(
            "ULTRA_RMSA_IGPU_CALIB",
            _first_existing(
                [
                    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_agy/infernal-gpu-opt/infernal_gpu/bin/infernal-gpu-calibrate-scan",
                ]
            ),
        )
    )
    ribonanza_dir: str = field(
        default_factory=lambda: os.environ.get(
            "ULTRA_RMSA_RIBONANZA_DIR",
            _first_existing(
                [
                    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/ash_proj/xiangwenkai_zh/RFMcoFold_deployment_20261202/ribonanza",
                ]
            ),
        )
    )
    rfam_index_dir: str = field(
        default_factory=lambda: os.environ.get(
            "RMSA_RFAM_INDEX",
            _first_existing(
                [
                    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/work_codex1/s15_index",
                ]
            ),
        )
    )

    def __post_init__(self) -> None:
        if not self.cmalign_bin:
            self.cmalign_bin = _first_existing(
                [
                    f"{self.rmsa_opt_root}/bin/cmalign",
                    f"{self.rmsa_opt_root}/qcmsearch-src/src/cmalign",
                    shutil.which("cmalign") or "",
                ]
            )
        if not self.esl_sfetch_bin:
            self.esl_sfetch_bin = _first_existing(
                [
                    f"{self.rmsa_opt_root}/bin/esl-sfetch",
                    f"{self.rmsa_opt_root}/qcmsearch-src/easel/miniapps/esl-sfetch",
                    shutil.which("esl-sfetch") or "",
                ]
            )

    @property
    def bin_dir(self) -> Path:
        return Path(self.rmsa_opt_root) / "bin"

    @property
    def data_dir(self) -> Path:
        return Path(self.rmsa_opt_root) / "data"

    def tool(self, name: str) -> str:
        p = self.bin_dir / name
        if p.exists():
            return str(p)
        found = shutil.which(name)
        if found:
            return found
        return str(p)


@dataclass
class DatabaseConfig:
    """Database paths for strict BLAST/CM search and fast GPU clustered search."""

    # Strict rMSA databases
    db0: str = ""
    db1: List[str] = field(default_factory=list)
    db2: List[str] = field(default_factory=list)
    db0to1: str = ""
    db0to2: str = ""

    # Fast clustered Riboseek GPU database + representative FASTA (+ .ssi index)
    gpu_target_db: str = ""
    gpu_target_split_db: str = ""  # Optional pre-split padded GPU DB for patched riboseek b33c5c3 --target-split-db
    rep_fasta: str = ""


@dataclass
class StrictConfig:
    """Exact parameters matching rMSA opt7 strict 0-bit equivalence mode."""

    cpu: int = 24
    fast: int = 1
    timeout: str = ""
    ssfile: str = ""
    ss_prior: str = "rnafold"  # "rnafold" or "ribonanza"
    ss_device: str = "cpu"
    shape_method: str = "D"
    max_rfam_num: int = 100
    max_split_seqs: int = 5000
    max_target_seqs: int = 50000
    max_aln_seqs: int = 200000
    max_hhfilter_seqs: int = 5000
    min_hhfilter_seqs: int = 10
    target_nf: float = 128.0
    disable_rfam_index: bool = False
    disable_qcm_cache: bool = False
    disable_calib_cache: bool = False
    serial_retrieve: bool = False
    serial_plmc: bool = False
    trace_timing: bool = False
    keep_tmpdir: bool = False
    allow_resume: bool = False


@dataclass
class FastConfig:
    """Parameters for Linclust-90 + Riboseek GPU -> CM hybrid engine."""

    cpu: int = 24
    use_gpu: bool = True
    gpu_server: bool = False
    gpu_server_namespace: str = ""
    gpu_server_max_seqs: Optional[int] = None  # Optional assertion against live server K; live /proc check ALWAYS runs unless allow_unverified_gpu_server=True
    allow_unverified_gpu_server: bool = False  # Test-only escape hatch; production MUST keep False
    gpu_sw: bool = False
    use_fast_exporter: bool = True  # Use O(1) binidx fast_resdb2a3m when targetDB.binidx exists
    require_fast_exporter: bool = False  # Fail closed if fast_resdb2a3m or .binidx is missing
    export_mode: str = "dedup"  # "dedup" (best hit per target) or "all" (result2msa multi-interval parity)
    max_seqs: int = 5000
    evalue: str = "1e-3"
    sensitivity: str = "default"  # "default" (5000, 1e-3) or "loose" (10000, 10)
    refine: str = "none"  # "none" (fastest, insertion-preserving for AF3/Protenix), "cmalign" (zero-cmcalibrate), or "qcmsearch"
    cm_path: str = ""  # optional pre-calibrated CM for refine="qcmsearch"
    cmalign_min_bits: float = 15.0  # bitscore filter when using cmalign on loose hits
    pad_flank: int = 20  # nucleotide flank around Riboseek target hit coords for cmalign
    ss_prior: str = "rnafold"  # "rnafold" or "ribonanza"
    ss_device: str = "cpu"
    shape_method: str = "D"
    keep_tmpdir: bool = False

    def __post_init__(self) -> None:
        if self.sensitivity == "loose" and self.max_seqs == 5000 and self.evalue == "1e-3":
            self.max_seqs = 10000
            self.evalue = "10"


@dataclass
class AutoConfig:
    """Adaptive two-tier router: fast GPU probe with automatic strict CM fallback."""

    nf_threshold: float = 16.0
    fast_cfg: FastConfig = field(default_factory=FastConfig)
    strict_cfg: StrictConfig = field(default_factory=StrictConfig)
    retry_loose_before_strict: bool = True
    fallback_on_empty_strict_db: bool = False
    allow_overwrite: bool = False
    versioned_publish: bool = False
