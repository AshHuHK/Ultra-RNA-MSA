"""Shared FASTA/A3M/AFA/Stockholm utilities, fastNf, and command timing helpers."""

from __future__ import annotations

import gzip
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def norm_acc(header: str) -> str:
    """Strip rMSA trimBlastN _start_end_[fr] coordinate suffixes and /start-end ranges."""
    tok = header.strip().split()[0].split("/")[0]
    return re.sub(r"_\d+_\d+_[fr]$", "", tok)


def parse_fasta(path: Path) -> List[Tuple[str, str]]:
    """Parse FASTA/A3M/AFA into list of (header_without_gt, sequence)."""
    recs: List[Tuple[str, str]] = []
    hdr: Optional[str] = None
    buf: List[str] = []
    text = path.read_text(errors="replace")
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(buf)))
            hdr = ln[1:].strip()
            buf = []
        else:
            buf.append(ln)
    if hdr is not None:
        recs.append((hdr, "".join(buf)))
    return recs


def write_fasta(path: Path, recs: Sequence[Tuple[str, str]]) -> None:
    with path.open("w") as f:
        for h, s in recs:
            f.write(f">{h}\n{s}\n")


def a3m_to_afa_records(recs: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Strip lowercase insertions from A3M to produce fixed-width query-column AFA."""
    out: List[Tuple[str, str]] = []
    for h, s in recs:
        aln = "".join(c for c in s if not c.islower()).upper().replace("T", "U")
        out.append((h, aln))
    return out


def afa_to_a3m_records(recs: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Convert fixed-width AFA (row 0 = query) to A3M (query gaps become lowercase insertions)."""
    if not recs:
        return []
    q_aln = recs[0][1]
    out: List[Tuple[str, str]] = []
    for h, s in recs:
        chars: List[str] = []
        for a, b in zip(q_aln, s):
            if a != "-":
                chars.append(b.upper().replace("T", "U"))
            elif b != "-":
                chars.append(b.lower().replace("t", "u"))
        out.append((h, "".join(chars)))
    return out


def count_fasta_seqs(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    cnt = 0
    with path.open("rb") as f:
        for ln in f:
            if ln.startswith(b">"):
                cnt += 1
    return cnt


def count_gz_lines(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    cnt = 0
    with gzip.open(path, "rb") as f:
        for _ in f:
            cnt += 1
    return cnt


def format_perl_float(val: float) -> str:
    """Match Perl NV default stringification (%.15g, canonical zero)."""
    return f"{0.0 if val == 0.0 else val:.15g}"


def gz_to_plain(src: Path, dst: Path, overwrite: bool = True) -> None:
    if not overwrite and dst.exists() and dst.stat().st_size > 0:
        return
    if str(src).endswith(".gz") and not str(dst).endswith(".gz"):
        with gzip.open(src, "rb") as fin, dst.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)
    else:
        shutil.copy2(src, dst)


def plain_to_gz(src: Path, dst: Path, overwrite: bool = True) -> None:
    if not overwrite and dst.exists() and dst.stat().st_size > 0:
        return
    if not str(src).endswith(".gz") and str(dst).endswith(".gz"):
        tmp_gz = Path(f"{src}.gz")
        with src.open("rb") as fin, gzip.open(tmp_gz, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)
        shutil.copy2(tmp_gz, dst)
    else:
        shutil.copy2(src, dst)


def run_fast_nf(fastnf_bin: str, afa_path: Path, extra_args: Sequence[str] = ()) -> float:
    r = subprocess.run(
        [fastnf_bin, str(afa_path), *extra_args],
        capture_output=True,
        text=True,
        check=True,
    )
    toks = r.stdout.strip().split()
    return float(toks[-1]) if toks else 0.0


def run_fast_nf_text(fastnf_bin: str, afa_text: str) -> float:
    with tempfile.NamedTemporaryFile("w", suffix=".afa", delete=False) as tf:
        tf.write(afa_text)
        p = Path(tf.name)
    try:
        return run_fast_nf(fastnf_bin, p)
    finally:
        p.unlink(missing_ok=True)


@dataclass
class StageTracer:
    """Lightweight monotonic stage timer matching rMSA trace_cmd telemetry."""

    t0: float = field(default_factory=time.monotonic)
    events: List[Dict[str, object]] = field(default_factory=list)
    tsv_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.tsv_path is not None:
            self.tsv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.tsv_path.open("w") as f:
                f.write("t_rel_s\tdt_s\ttag\trc\tcmd\n")

    def record(self, tag: str, t_start: float, t_end: float, rc: int, cmd: str) -> None:
        ev = {
            "t_rel_s": round(t_start - self.t0, 6),
            "dt_s": round(t_end - t_start, 6),
            "tag": tag,
            "rc": rc,
            "cmd": re.sub(r"[\t\r\n]+", " ", cmd),
        }
        self.events.append(ev)
        if self.tsv_path is not None:
            with self.tsv_path.open("a") as f:
                f.write(f"{ev['t_rel_s']:.6f}\t{ev['dt_s']:.6f}\t{tag}\t{rc}\t{ev['cmd']}\n")

    def run_shell(
        self,
        cmd: str,
        tag: str = "System",
        env: Optional[Dict[str, str]] = None,
        check: bool = False,
        verbose: bool = True,
    ) -> int:
        if verbose:
            print(cmd, flush=True)
        t_start = time.monotonic()
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        proc = subprocess.run(["bash", "-c", cmd], env=run_env)
        t_end = time.monotonic()
        self.record(tag, t_start, t_end, proc.returncode, cmd)
        if check and proc.returncode != 0:
            raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}")
        return proc.returncode


def validate_dot_bracket(dbn: str, expected_len: int) -> str:
    ss = "".join(ln.strip().split()[0] for ln in dbn.splitlines() if ln.strip() and not ln.startswith(">"))
    if len(ss) != expected_len:
        raise ValueError(f"Secondary structure length mismatch: {len(ss)} != {expected_len}")
    if ss.count("(") != ss.count(")"):
        raise ValueError(f"Unbalanced parentheses in SS: '('={ss.count('(')} vs ')'={ss.count(')')}")
    return ss
