"""Pure-Python 0-bit-equivalent replacement for rMSA.pl (Track A strict opt7)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import DatabaseConfig, StrictConfig, ToolPaths
from .ss_prior import compute_ss
from .utils import (
    StageTracer,
    count_fasta_seqs,
    count_gz_lines,
    format_perl_float,
    gz_to_plain,
    plain_to_gz,
    run_fast_nf,
    validate_dot_bracket,
)


def _list_to_pattern(families: List[str]) -> str:
    return "|".join(f"({f})" for f in families)


class StrictRMSAEngine:
    """Exact Python translation of rMSA.pl (opt7) with optional RibonanzaNet2 SS prior."""

    def __init__(
        self,
        query_fasta: Path,
        dbs: DatabaseConfig,
        cfg: StrictConfig,
        tools: ToolPaths,
        output_prefix: Optional[Path] = None,
        tmpdir: Optional[Path] = None,
    ) -> None:
        self.query_fasta = query_fasta.resolve()
        self.dbs = dbs
        self.cfg = cfg
        self.tools = tools
        self.bindir = str(tools.bin_dir)
        self.rootdir = str(tools.rmsa_opt_root)

        if output_prefix is not None:
            self.prefix = output_prefix.resolve()
        else:
            base = self.query_fasta.name.split(".")[0]
            self.prefix = self.query_fasta.parent / base

        self.tmpdir_owned = tmpdir is None
        if tmpdir is None:
            self.tmpdir = Path(tempfile.mkdtemp(prefix=f"ultra_rmsa_strict_{os.getpid()}_")).resolve()
        else:
            self.tmpdir = tmpdir.resolve()
            self.tmpdir.mkdir(parents=True, exist_ok=True)
            self.tmpdir_owned = not cfg.keep_tmpdir

        if self.tmpdir == self.query_fasta.parent:
            raise ValueError("Query fasta cannot be placed inside tmpdir")

        tsv = Path(f"{self.prefix}.stage_timings.tsv") if (cfg.trace_timing or os.environ.get("RMSA_TRACE_TIMING")) else None
        self.tracer = StageTracer(tsv_path=tsv)

        self.sequence = ""
        self.Lch = 0
        self.cpu = cfg.cpu
        self.task = "blastn"
        self.cmsearch_heuristics = ""
        self.timeout_prefix = f"timeout {cfg.timeout} " if (cfg.timeout and cfg.timeout != "0") else ""
        self.ssfile = Path(cfg.ssfile) if cfg.ssfile else Path(f"{self.prefix}.dbn")
        self.ss_meta: Dict[str, object] = {}

    def _strict_env(self, env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        run_env = os.environ.copy()
        run_env.pop("RMSA_DEV_CDHIT_FAST", None)
        run_env["RMSA_NO_CDHIT_FAST"] = "1"
        if env:
            run_env.update(env)
        return run_env

    def _sys(
        self,
        cmd: str,
        tag: str = "System",
        env: Optional[Dict[str, str]] = None,
        check: bool = True,
        pipefail: bool = True,
    ) -> int:
        run_env = self._strict_env(env)
        exec_cmd = f"set -o pipefail; {cmd}" if pipefail else cmd
        return self.tracer.run_shell(exec_cmd, tag=tag, env=run_env, check=check, verbose=True)

    def _run_checked_no_aln(
        self,
        cmd: str,
        tag: str = "System",
        env: Optional[Dict[str, str]] = None,
    ) -> None:
        """Run qnhmmer/qcmsearch checking exit code == 0, echoing only 'no alignment saved' lines."""
        print(f"{cmd}|grep 'no alignment saved'", flush=True)
        t_start = time.monotonic()
        proc = subprocess.run(
            ["bash", "-c", cmd],
            env=self._strict_env(env),
            capture_output=True,
            text=True,
        )
        t_end = time.monotonic()
        self.tracer.record(tag, t_start, t_end, proc.returncode, cmd)
        for ln in proc.stdout.splitlines():
            if "no alignment saved" in ln:
                print(ln, flush=True)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout)[-800:]
            raise RuntimeError(f"Strict command failed (rc={proc.returncode}): {cmd}\n{err}")

    def _validate_inputs(self) -> None:
        if os.environ.get("RMSA_DEV_CDHIT_FAST") == "1":
            raise ValueError(
                "Strict mode forbids RMSA_DEV_CDHIT_FAST=1 (non-equivalent tie-breaks on repeated sequences)."
            )
        if not self.cfg.allow_resume:
            stale_candidates = [
                Path(f"{self.prefix}{suf}")
                for suf in (
                    ".afa",
                    ".cm",
                    ".db.gz",
                    ".db0.gz",
                    ".db1.gz",
                    ".db2.gz",
                    ".cmsearch.afa.gz",
                    ".cmsearch.1.afa.gz",
                    ".cmsearch.2.afa.gz",
                    ".a.afa.gz",
                    ".b.afa.gz",
                    ".contact.txt",
                )
            ]
            if not self.cfg.ssfile:
                stale_candidates.append(Path(f"{self.prefix}.dbn"))
            if self.prefix.parent.exists():
                for pat in (f"{self.prefix.name}.b*.cm", f"{self.prefix.name}.cmsearch.b*.afa.gz"):
                    stale_candidates.extend(sorted(self.prefix.parent.glob(pat)))
            stale = sorted({p for p in stale_candidates if p.exists() and p.stat().st_size > 0})
            if stale:
                raise FileExistsError(
                    "Strict mode refuses to reuse stale output artifacts "
                    f"(set allow_resume=True to resume): {[str(p) for p in stale]}"
                )
        all_dbs = list(self.dbs.db1) + list(self.dbs.db2)
        if not self.query_fasta.exists() or self.query_fasta.stat().st_size == 0:
            raise FileNotFoundError(f"Query FASTA not found or empty: {self.query_fasta}")
        if not all_dbs:
            raise ValueError("At least one of db1 or db2 must be provided for strict mode")
        for db in all_dbs:
            p = Path(db)
            if not p.exists() or p.stat().st_size == 0:
                raise FileNotFoundError(f"Database not found: {db}")
            if not (Path(f"{db}.nal").exists() or Path(f"{db}.ndb").exists()):
                raise FileNotFoundError(f"{db} is not BLAST formatted (.nal/.ndb missing)")
        if self.dbs.db0:
            if not Path(self.dbs.db0).exists():
                raise FileNotFoundError(f"db0 not found: {self.dbs.db0}")
            if not Path(f"{self.dbs.db0}.i1m").exists():
                raise FileNotFoundError(f"db0 not pressed by cmpress: {self.dbs.db0}")
            if not (self.dbs.db0to1 or self.dbs.db0to2):
                raise ValueError("db0 requires db0to1 and/or db0to2")

    def _prepare_query_and_ss(self) -> None:
        if count_fasta_seqs(self.query_fasta) >= 2:
            raise ValueError(f"More than one sequence in {self.query_fasta}")
        r = subprocess.run(
            ["bash", "-c", f"{self.bindir}/fastaNA '{self.query_fasta}' | {self.bindir}/fastaOneLine - | tail -1"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.sequence = r.stdout.strip()
        self.Lch = len(self.sequence)
        if self.Lch == 0:
            raise ValueError("Query sequence length is 0")
        print(f">{self.query_fasta}\tlength={self.Lch}\n{self.sequence}", flush=True)
        (self.tmpdir / "seq.fasta").write_text(f">query\n{self.sequence}\n")

        self.task = "blastn-short" if self.Lch < 30 else "blastn"
        if self.cfg.fast:
            if self.Lch > 450 or self.cfg.fast >= 2:
                self.cmsearch_heuristics = "--hmmonly"
            elif self.Lch > 300:
                self.cmsearch_heuristics = "--rfam"
        if self.cpu == 0:
            self.cpu = max(1, min(5, self.Lch // 150))
        print(f"using {self.cpu} cpu", flush=True)

        # Secondary structure preparation
        if self.cfg.ssfile:
            src_ss = Path(self.cfg.ssfile)
            if not src_ss.exists() or src_ss.stat().st_size == 0:
                raise FileNotFoundError(f"No such ssfile: {src_ss}")
            shutil.copy2(src_ss, self.tmpdir / "input.dbn")
            ss = validate_dot_bracket(src_ss.read_text(), self.Lch)
            (self.tmpdir / "RNAfold.dbn").write_text(f"{ss}\n")
        elif self.ssfile.exists() and self.ssfile.stat().st_size > 0:
            shutil.copy2(self.ssfile, self.tmpdir / "RNAfold.dbn")

    def _retrieve_seq(self, tabfile: Path, db: str, tag: str) -> None:
        rt0 = time.monotonic()
        # Unique IDs sorted in C/locale order matching `cut -f1 tabfile | sort | uniq`
        list_path = self.tmpdir / f"{tag}.list"
        self._sys(f"cut -f1 {tabfile}|sort|uniq > {list_path}")
        self._sys(f"split -l {self.cfg.max_split_seqs} {list_path} {self.tmpdir}/{tag}.list.split.")

        prefix_str = f"{tag}.list.split."
        suffixes = sorted(
            p.name[len(prefix_str) :]
            for p in self.tmpdir.iterdir()
            if p.name.startswith(prefix_str) and len(p.name) > len(prefix_str)
        )
        out_db = self.tmpdir / f"{tag}.db"
        if not suffixes:
            out_db.write_text("")
            self.tracer.record(f"retrieveSeq:{tag}", rt0, time.monotonic(), 0, "empty")
            return

        top_tab = self.tmpdir / f"{tag}.top.tab"
        # Avoid SIGPIPE (rc 141) from `sort | head` under pipefail by sorting to temp then slicing
        sorted_tab = self.tmpdir / f"{tag}.sorted.tab"
        self._sys(f"sort -k4g {tabfile} > {sorted_tab}")
        with sorted_tab.open("rb") as fin, top_tab.open("wb") as fout:
            for idx, ln in enumerate(fin):
                if idx >= self.cfg.max_aln_seqs:
                    break
                fout.write(ln)
        sorted_tab.unlink(missing_ok=True)

        serial = self.cfg.serial_retrieve or bool(os.environ.get("RMSA_SERIAL_RETRIEVE"))
        nworkers = 1 if (self.cpu <= 1 or serial) else min(self.cpu, len(suffixes))

        def _run_blastdbcmd(lst_part: Path, db_part: Path) -> None:
            proc = subprocess.run(
                [f"{self.bindir}/blastdbcmd", "-db", db, "-entry_batch", str(lst_part), "-out", str(db_part)],
                env=self._strict_env(),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
                missing_only = bool(err_lines) and all(
                    ("Entry not found" in ln or "Skipped" in ln) for ln in err_lines
                )
                if not missing_only:
                    raise RuntimeError(
                        f"blastdbcmd failed (rc={proc.returncode}) on {db}: {proc.stderr[-800:]}"
                    )

        def _worker(suffix: str) -> int:
            db_part = self.tmpdir / f"{tag}.db.{suffix}"
            lst_part = self.tmpdir / f"{tag}.list.split.{suffix}"
            trim_part = self.tmpdir / f"{tag}.trim.split.{suffix}"
            _run_blastdbcmd(lst_part, db_part)
            r2 = subprocess.run(
                [f"{self.bindir}/trimBlastN", str(db_part), str(top_tab), str(self.Lch), str(trim_part)],
                env=self._strict_env(),
                check=False,
            )
            db_part.unlink(missing_ok=True)
            lst_part.unlink(missing_ok=True)
            return r2.returncode

        if nworkers <= 1:
            for suf in suffixes:
                _run_blastdbcmd(self.tmpdir / f"{tag}.list.split.{suf}", self.tmpdir / f"{tag}.db.{suf}")
                self._sys(f"{self.bindir}/trimBlastN {self.tmpdir}/{tag}.db.{suf} {top_tab} {self.Lch} {self.tmpdir}/{tag}.trim.split.{suf}")
                (self.tmpdir / f"{tag}.db.{suf}").unlink(missing_ok=True)
                (self.tmpdir / f"{tag}.list.split.{suf}").unlink(missing_ok=True)
        else:
            with ThreadPoolExecutor(max_workers=nworkers) as ex:
                rcs = list(ex.map(_worker, suffixes))
            if any(rc != 0 for rc in rcs):
                raise RuntimeError(f"retrieveSeq parallel worker failed for {tag}: {rcs}")

        top_tab.unlink(missing_ok=True)
        self._sys(
            f"cat {self.tmpdir}/{tag}.trim.split.* | {self.bindir}/fasta2pfam - | sort -u -k2 | {self.bindir}/pfam2fasta - > {out_db}"
        )
        for suf in suffixes:
            (self.tmpdir / f"{tag}.trim.split.{suf}").unlink(missing_ok=True)
        self.tracer.record(f"retrieveSeq:{tag}", rt0, time.monotonic(), 0, f"chunks={len(suffixes)} workers={nworkers}")

    def _rmredundant_rawseq(self, infile: Path, outfile: Path) -> None:
        throw_away = int(0.4 * self.Lch)
        if throw_away < 10:
            throw_away = 9
        c_list = ["1"] if self.cfg.fast == 0 else ["1", "0.99", "0.95", "0.9"]
        cd2d_out = self.tmpdir / "cdhitest2d.db"
        for c in c_list:
            self._sys(
                f"{self.bindir}/cd-hit-est-2d -T {self.cpu} -i {self.tmpdir}/seq.fasta -i2 {infile} "
                f"-c {c} -o {cd2d_out} -l {throw_away} -M 5000"
            )
            self._sys(
                f"{self.bindir}/cd-hit-est -T {self.cpu} -i {cd2d_out} -c {c} -o {outfile} -l {throw_away} -M 5000"
            )
            if count_fasta_seqs(outfile) < self.cfg.max_aln_seqs:
                break
        cd2d_out.unlink(missing_ok=True)

    def _run_cal_nf(self, infile: Path) -> float:
        target_cov = 60
        out_cov = Path(f"{infile}.{target_cov}")
        t0 = time.monotonic()
        hcmd = f"{self.bindir}/hhfilter -i {infile} -id 99 -cov {target_cov} -o {out_cov} 1>/dev/null"
        rc = subprocess.run(["bash", "-c", hcmd], env=self._strict_env()).returncode
        self.tracer.record("calNf:hhfilter", t0, time.monotonic(), rc, hcmd)
        if rc != 0:
            raise RuntimeError(f"calNf hhfilter failed (rc={rc}): {hcmd}")

        target_tmp = int(self.cfg.target_nf) + 1
        t1 = time.monotonic()
        nf = run_fast_nf(f"{self.bindir}/fastNf", out_cov, ("0.8", "0", str(target_tmp)))
        self.tracer.record("calNf:fastNf", t1, time.monotonic(), 0, f"{self.bindir}/fastNf {out_cov} 0.8 0 {target_tmp}")
        return nf

    def _run_hhfilter(self, max_seqs: int, min_seqs: int, infile: Path, outfile: Path) -> Path:
        cov = 50
        ident = 99
        self._sys(f"{self.bindir}/hhfilter -i {infile} -id {ident} -cov {cov} -o {outfile}")
        hitnum = count_fasta_seqs(outfile)
        if hitnum > max_seqs:
            print(f"too many sequences: {hitnum} > {max_seqs}.", flush=True)
            nf = self._run_cal_nf(outfile)
            if nf > self.cfg.target_nf:
                for c_try in (60, 70):
                    tmp_out = Path(f"{outfile}.tmp")
                    self._sys(f"{self.bindir}/hhfilter -i {infile} -id {ident} -cov {c_try} -o {tmp_out}")
                    nf = self._run_cal_nf(tmp_out)
                    if nf <= self.cfg.target_nf:
                        break
                    shutil.move(str(tmp_out), str(outfile))
                    cov = c_try
            if hitnum > max_seqs:
                for id_try in (96, 93, 90):
                    self._sys(f"{self.bindir}/hhfilter -i {infile} -id {id_try} -cov {cov} -o {outfile}")
                    hitnum = count_fasta_seqs(outfile)
                    if hitnum <= max_seqs:
                        break
        elif hitnum < min_seqs:
            print(f"too few sequences: {hitnum} < {min_seqs}.", flush=True)
            tmp_out = Path(f"{outfile}.tmp")
            self._sys(
                f"{self.bindir}/fasta2pfam {infile} |cat -n |sort -u -k3|sort -n|grep -ohP '\\S+\\s\\S+$'| "
                f"{self.bindir}/pfam2fasta - > {tmp_out}"
            )
            self._sys(f"{self.bindir}/hhfilter -i {tmp_out} -id 100 -cov 40 -o {outfile}")
        return outfile

    def _add_query_to_a2m(self, infile: Path, outfile: Path) -> int:
        hitnum = count_fasta_seqs(infile)
        if hitnum == 0:
            self._sys(f"{self.bindir}/fastaOneLine {self.tmpdir}/seq.fasta {outfile}")
        else:
            tmp_out = Path(f"{outfile}.tmp")
            self._sys(f"{self.bindir}/a3m2msa {infile} | grep -ohP '^\\S+' | {self.bindir}/fastaNA - > {tmp_out}")
            lines = tmp_out.read_text().splitlines()
            lt = len(lines[1].strip()) if len(lines) >= 2 else 0
            if self.Lch != lt:
                print(f"echo {self.Lch} != {lt}. realign by clustalo", flush=True)
                self._sys(
                    f"{self.bindir}/clustalo --p1={self.tmpdir}/seq.fasta --p2={tmp_out} --is-profile --threads={self.cpu} "
                    f"| {self.bindir}/RemoveNonQueryPosition - | {self.bindir}/fixAlnX - N {outfile}"
                )
            else:
                self._sys(
                    f"cat {self.tmpdir}/seq.fasta {tmp_out} | {self.bindir}/fastaOneLine - | {self.bindir}/fixAlnX - N {outfile}"
                )
            tmp_out.unlink(missing_ok=True)
        return hitnum

    def _add_ss_to_cm(self, infas: Path, outcm: Path) -> None:
        self._sys(
            f"{self.bindir}/fasta2pfam {infas} |grep -ohP '\\S+$' | cat -n | grep -ohP '\\d+\\s+\\S+'|"
            f"sed 's/^/>/g'|sed 's/\\t/\\n/g' > {self.tmpdir}/nhmmer.fas"
        )
        self._sys(f"{self.bindir}/reformat.pl fas sto {self.tmpdir}/nhmmer.fas {self.tmpdir}/nhmmer.sto")

        rnafold_dbn = self.tmpdir / "RNAfold.dbn"
        if not rnafold_dbn.exists() or rnafold_dbn.stat().st_size == 0:
            if self.cfg.ss_prior == "ribonanza":
                dbn, self.ss_meta = compute_ss(
                    self.sequence,
                    self.tools,
                    prior="ribonanza",
                    device=self.cfg.ss_device,
                    shape_method=self.cfg.shape_method,
                )
                rnafold_dbn.write_text(f"{dbn}\n")
            else:
                self._sys(f"{self.bindir}/RNAfold --noPS {self.tmpdir}/seq.fasta | awk '{{print $1}}' | tail -n +3 > {rnafold_dbn}")
                self.ss_meta = {"method": "rnafold_mfe"}
        if not self.ssfile.exists() or self.ssfile.stat().st_size == 0:
            shutil.copy2(rnafold_dbn, self.ssfile)

        gap_dbn = self.tmpdir / "RNAfold.gap.dbn"
        shutil.copy2(rnafold_dbn, gap_dbn)

        # Match rMSA.pl: insert '-' into RNAfold.gap.dbn at gap positions of query line 5 of nhmmer.sto
        sto_lines = (self.tmpdir / "nhmmer.sto").read_text().splitlines()
        if len(sto_lines) >= 5:
            q_toks = sto_lines[4].split()
            q_sto_seq = q_toks[1] if len(q_toks) >= 2 else ""
            if "-" in q_sto_seq:
                cur = list(gap_dbn.read_text().strip())
                for idx, ch in enumerate(q_sto_seq):
                    if ch == "-":
                        cur.insert(idx, "-")
                gap_dbn.write_text("".join(cur) + "\n")

        out_lines = []
        for ln in sto_lines[:-1]:
            if ln.startswith("#=GF DE"):
                ln = ln + "E=0.0"
            out_lines.append(ln)
        out_lines.append("#=GC SS_cons                     " + gap_dbn.read_text().strip())
        out_lines.append("//")
        (self.tmpdir / "RNAfold.gap.sto").write_text("\n".join(out_lines) + "\n")

        self._sys(f"{self.bindir}/cmbuild --hand -F {outcm} {self.tmpdir}/RNAfold.gap.sto")
        disable_cache = self.cfg.disable_calib_cache or bool(os.environ.get("RMSA_DISABLE_CALIB_CACHE"))
        if disable_cache:
            self._sys(f"{self.bindir}/cmcalibrate --cpu {self.cpu} {outcm}")
        else:
            cache_dir = self.tmpdir / "cmcalib_cache"
            self._sys(f'CMCALIB_CACHE_DIR="{cache_dir}" {self.bindir}/cmcalibrate --cpu {self.cpu} {outcm}')

    def _rfam_prescreen(self) -> None:
        print("==== rfam pre-screening ====", flush=True)
        db_gz = Path(f"{self.prefix}.db.gz")
        db0_gz = Path(f"{self.prefix}.db0.gz")
        if not self.dbs.db0 or count_gz_lines(db_gz) > 0 or count_gz_lines(db0_gz) > 0:
            return

        self._sys(f"{self.bindir}/cmscan --tblout {self.tmpdir}/cmscan.tblout -o {self.tmpdir}/cmscan.out --noali {self.dbs.db0} {self.tmpdir}/seq.fasta")
        family_list: List[str] = []
        tbl = self.tmpdir / "cmscan.tblout"
        if tbl.exists():
            for ln in tbl.read_text().splitlines():
                if ln.startswith("#"):
                    continue
                toks = ln.split()
                if len(toks) >= 2:
                    fam = toks[1]
                    if fam not in family_list:
                        family_list.append(fam)
                        print(fam, flush=True)
                        if len(family_list) > self.cfg.max_rfam_num:
                            break

        dd = 1
        while dd <= 2:
            if not family_list:
                break
            db0tod = self.dbs.db0to1 if dd == 1 else self.dbs.db0to2
            if not db0tod or not Path(db0tod).exists() or Path(db0tod).stat().st_size == 0:
                dd += 1
                continue

            tabfile = self.tmpdir / f"rfam{dd}.tab"
            rfam_idx = self.tools.rfam_index_dir
            rank_script = Path(self.rootdir) / "rfam_rank_lookup.py"
            use_idx = (
                dd == 1
                and not self.cfg.disable_rfam_index
                and not os.environ.get("RMSA_DISABLE_RFAM_INDEX")
                and bool(rfam_idx)
                and (Path(rfam_idx) / "ready").exists()
                and rank_script.exists()
            )
            if use_idx:
                fam_csv = ",".join(family_list)
                dual_flag = "--dual-audit" if os.environ.get("RMSA_RFAM_DUAL_AUDIT") else ""
                t0 = time.monotonic()
                cmd = (
                    f"/usr/bin/python3 -I -B {rank_script} --src '{db0tod}' --mode 1 --index '{rfam_idx}' "
                    f"--families '{fam_csv}' --limit {self.cfg.max_aln_seqs} --tmpdir '{self.tmpdir}' "
                    f"--tab-out '{tabfile}' --fam-out '{self.tmpdir}/rfam{dd}.fams' "
                    f"--meta-out '{self.tmpdir}/rfam{dd}.meta.json' {dual_flag}"
                )
                rc = self._sys(cmd, tag=f"rfam_map_index_dd{dd}")
                self.tracer.record(f"rfam_map_index_dd{dd}", t0, time.monotonic(), rc, cmd)
                if rc != 0:
                    raise RuntimeError(f"rfam_rank_lookup.py failed with rc={rc}")
                fams_p = self.tmpdir / f"rfam{dd}.fams"
                family_list = [ln.strip() for ln in fams_p.read_text().splitlines() if ln.strip()] if fams_p.exists() else []
            else:
                cat_cmd = "zcat" if db0tod.endswith(".gz") else "cat"
                db_copy = self.tmpdir / f"db0to{dd}"
                shutil.copy2(db0tod, db_copy)
                pat = _list_to_pattern(family_list)
                k = 4 if dd == 1 else 6
                r = subprocess.run(
                    [
                        "bash",
                        "-c",
                        f'set -o pipefail; {cat_cmd} {db_copy} | (grep -P "{pat}" || {{ rc=$?; [ "$rc" -eq 1 ] && exit 0 || exit "$rc"; }}) | sort -gk{k},{k}',
                    ],
                    env=self._strict_env(),
                    capture_output=True,
                    text=True,
                )
                if r.returncode != 0:
                    raise RuntimeError(f"Rfam fallback lookup failed (rc={r.returncode}): {r.stderr[-500:]}")
                rows = []
                for ln in r.stdout.splitlines():
                    toks = ln.split()
                    if dd == 1 and len(toks) >= 6:
                        rows.append(f"{toks[0]}\t{int(toks[4]) + 1}\t{int(toks[5]) + 1}\n")
                    elif dd == 2 and len(toks) >= 4:
                        rows.append(f"{toks[1]}\t{toks[2]}\t{toks[3]}\n")
                tabfile.write_text("".join(rows))
                if len(rows) > self.cfg.max_aln_seqs:
                    if len(family_list) >= 2:
                        removed = family_list.pop()
                        print(f"db{dd}. cmscan hit number {len(rows)}>{self.cfg.max_aln_seqs}.", flush=True)
                        print(f"remove the last family {removed}.", flush=True)
                        db_copy.unlink(missing_ok=True)
                        continue
                    else:
                        tabfile.write_text("".join(rows[: self.cfg.max_aln_seqs]))
                db_copy.unlink(missing_ok=True)

            target_list = self.dbs.db1 if dd == 1 else self.dbs.db2
            for d, db_path in enumerate(target_list):
                self._retrieve_seq(tabfile, db_path, f"rfam{dd}.{d}")
            if target_list:
                self._sys(f"cat {self.tmpdir}/rfam{dd}.*.db > {self.tmpdir}/rfam{dd}.db")
            dd += 1

        r1 = self.tmpdir / "rfam1.db"
        r2 = self.tmpdir / "rfam2.db"
        if (r1.exists() and r1.stat().st_size > 0) or (r2.exists() and r2.stat().st_size > 0):
            parts = [str(p) for p in (r1, r2) if p.exists()]
            self._sys(f"cat {' '.join(parts)} > {self.tmpdir}/db0")
            plain_to_gz(self.tmpdir / "db0", db0_gz)

    def _blastn_prescreen(self) -> None:
        print(f"==== {self.task} pre-screening ====", flush=True)
        db_gz = Path(f"{self.prefix}.db.gz")
        db0_gz = Path(f"{self.prefix}.db0.gz")
        if count_gz_lines(db_gz) > 0:
            gz_to_plain(db_gz, self.tmpdir / "db")
        else:
            all_dbs = list(self.dbs.db1) + list(self.dbs.db2)
            db2_set = set(self.dbs.db2)
            for d, db in enumerate(all_dbs):
                strand = "both" if db in db2_set else "plus"
                tabfile = self.tmpdir / f"blastn{d}.tab"
                self._sys(
                    f"{self.bindir}/blastn -num_threads {self.cpu} -query {self.tmpdir}/seq.fasta -strand {strand} "
                    f"-db {db} -out {tabfile} -task {self.task} -max_target_seqs {self.cfg.max_target_seqs} "
                    f"-outfmt '6 saccver sstart send evalue bitscore nident staxids'"
                )
                self._retrieve_seq(tabfile, db, f"blastn{d}")

            if self.dbs.db0 and db0_gz.exists() and db0_gz.stat().st_size > 0:
                gz_to_plain(db0_gz, self.tmpdir / "db0")

            parts = []
            if (self.tmpdir / "db0").exists():
                parts.append(str(self.tmpdir / "db0"))
            parts.extend(str(self.tmpdir / f"blastn{d}.db") for d in range(len(all_dbs)))
            self._sys(f"cat {' '.join(parts)} > {self.tmpdir}/trim.db")
            self._rmredundant_rawseq(self.tmpdir / "trim.db", self.tmpdir / "db")
            plain_to_gz(self.tmpdir / "db", db_gz)

        if db0_gz.exists() and count_gz_lines(db_gz) > 0:
            db0_gz.unlink(missing_ok=True)

    def _finalize(self, src_afa: Path, reason: str, nf: float) -> Dict[str, object]:
        out_afa = Path(f"{self.prefix}.afa")
        shutil.copy2(src_afa, out_afa)
        elapsed = round(time.monotonic() - self.tracer.t0, 3)
        final_nf = round(run_fast_nf(f"{self.bindir}/fastNf", out_afa), 3)
        rows = count_fasta_seqs(out_afa)
        if self.tmpdir_owned and not self.cfg.keep_tmpdir:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
        return {
            "mode": "strict",
            "query": str(self.query_fasta),
            "length": self.Lch,
            "afa_path": str(out_afa),
            "cm_path": str(Path(f"{self.prefix}.cm")),
            "dbn_path": str(self.ssfile),
            "afa_rows": rows,
            "fastNf": final_nf,
            "exit_reason": reason,
            "ss_meta": self.ss_meta,
            "wall_s": elapsed,
        }

    def run(self) -> Dict[str, object]:
        self._validate_inputs()
        self._prepare_query_and_ss()
        self._rfam_prescreen()
        self._blastn_prescreen()

        # Stage 1: nhmmer + cmbuild + cmcalibrate
        hitnum = count_fasta_seqs(self.tmpdir / "db")
        print(f"==== making covariance model from local alignment of {hitnum} sequences by nhmmer ====", flush=True)
        prefix_cm = Path(f"{self.prefix}.cm")
        if prefix_cm.exists() and prefix_cm.stat().st_size > 0:
            shutil.copy2(prefix_cm, self.tmpdir / "infernal.cm")
        else:
            self._run_checked_no_aln(
                f"{self.bindir}/qnhmmer --noali -A {self.tmpdir}/nhmmer.a2m --cpu {self.cpu} --watson "
                f"{self.tmpdir}/seq.fasta {self.tmpdir}/db",
                tag="qnhmmer",
            )
            self._add_query_to_a2m(self.tmpdir / "nhmmer.a2m", self.tmpdir / "nhmmer.unfilter.afa")
            self._run_hhfilter(self.cfg.max_hhfilter_seqs, 0, self.tmpdir / "nhmmer.unfilter.afa", self.tmpdir / "nhmmer.afa")
            self._add_ss_to_cm(self.tmpdir / "nhmmer.afa", self.tmpdir / "infernal.cm")
            shutil.copy2(self.tmpdir / "infernal.cm", prefix_cm)

        # Stage 1 CM search on blastn+rfam candidates
        print("==== cmsearch hits from cmscan and blastn ====", flush=True)
        s1_gz = Path(f"{self.prefix}.cmsearch.afa.gz")
        no_qcache = self.cfg.disable_qcm_cache or bool(os.environ.get("RMSA_NO_QCM_CACHE"))
        if count_gz_lines(s1_gz) > 0:
            gz_to_plain(s1_gz, self.tmpdir / "cmsearch.afa")
        else:
            env = None if no_qcache else {"QCM_CACHE_SAVE": str(self.tmpdir / "s1.qcache")}
            self._run_checked_no_aln(
                f"{self.bindir}/qcmsearch --noali -A {self.tmpdir}/cmsearch.a2m --cpu {self.cpu} "
                f"{self.tmpdir}/infernal.cm {self.tmpdir}/db",
                tag="qcmsearch_s1",
                env=env,
            )
            self._add_query_to_a2m(self.tmpdir / "cmsearch.a2m", self.tmpdir / "cmsearch.unfilter.afa")
            self._run_hhfilter(
                self.cfg.max_hhfilter_seqs,
                self.cfg.min_hhfilter_seqs,
                self.tmpdir / "cmsearch.unfilter.afa",
                self.tmpdir / "cmsearch.afa",
            )
            plain_to_gz(self.tmpdir / "cmsearch.afa", s1_gz)

        nf = self._run_cal_nf(self.tmpdir / "cmsearch.afa")
        hitnum = count_fasta_seqs(self.tmpdir / "cmsearch.afa")
        if nf >= self.cfg.target_nf or (self.cfg.fast >= 2 and hitnum >= self.cfg.max_hhfilter_seqs):
            print(f"output cmsearch.afa (Nf>={nf}) as final MSA", flush=True)
            return self._finalize(self.tmpdir / "cmsearch.afa", f"cmsearch.afa (Nf>={nf})", nf)

        # Stage 2: CM search on full db1 and db2
        print("==== cmsearch hits from cmsearch ====", flush=True)
        for dd in (1, 2):
            db_dd_gz = Path(f"{self.prefix}.db{dd}.gz")
            cm_dd_gz = Path(f"{self.prefix}.cmsearch.{dd}.afa.gz")
            if db_dd_gz.exists() and db_dd_gz.stat().st_size > 0 and (
                count_gz_lines(db_dd_gz) > 0 or count_gz_lines(cm_dd_gz) > 0
            ):
                gz_to_plain(db_dd_gz, self.tmpdir / f"db{dd}")
            else:
                target_list = self.dbs.db1 if dd == 1 else self.dbs.db2
                strand = "--toponly" if dd == 1 else ""
                for d, db in enumerate(target_list):
                    out_p = self.tmpdir / f"cmsearch{d}.{dd}.out"
                    self._sys(
                        f"{self.timeout_prefix}{self.bindir}/qcmsearch {self.cmsearch_heuristics} {strand} --noali "
                        f"-o {out_p} --cpu {self.cpu} --incE 10.0 {self.tmpdir}/infernal.cm {db}"
                    )
                    tabfile = self.tmpdir / f"cmsearch{d}.{dd}.tab"
                    rows = []
                    pat = re.compile(r"^\s*\(\d+\)\s+!\s+\S+\s+\S+\s+\S+\s+(\S+)\s+(\d+)\s+(\d+)")
                    for ln in out_p.read_text(errors="replace").splitlines():
                        m = pat.match(ln)
                        if m:
                            rows.append(f"{m.group(1)}\t{m.group(2)}\t{m.group(3)}\n")
                    tabfile.write_text("".join(rows))
                    self._retrieve_seq(tabfile, db, f"cmsearch{d}.{dd}")
                if target_list:
                    self._sys(f"cat {self.tmpdir}/cmsearch*.{dd}.db > {self.tmpdir}/trim.{dd}.db")
                else:
                    (self.tmpdir / f"trim.{dd}.db").write_text("")
                self._rmredundant_rawseq(self.tmpdir / f"trim.{dd}.db", self.tmpdir / f"db{dd}")
                plain_to_gz(self.tmpdir / f"db{dd}", db_dd_gz)

            if (self.tmpdir / f"db{dd}").stat().st_size == 0 and not (cm_dd_gz.exists() and cm_dd_gz.stat().st_size > 0):
                prev_gz = Path(f"{self.prefix}.cmsearch.afa.gz") if dd == 1 else Path(f"{self.prefix}.cmsearch.1.afa.gz")
                shutil.copy2(prev_gz, cm_dd_gz)

            if count_gz_lines(cm_dd_gz) > 0:
                gz_to_plain(cm_dd_gz, self.tmpdir / f"cmsearch.{dd}.afa")
            else:
                if dd == 1:
                    self._sys(f"cat {self.tmpdir}/db {self.tmpdir}/db1 > {self.tmpdir}/trimall.db")
                    inc_e = ""
                else:
                    self._sys(f"cat {self.tmpdir}/db {self.tmpdir}/db1 {self.tmpdir}/db2 > {self.tmpdir}/trimall.db")
                    inc_e = "--incE 10.0"
                self._rmredundant_rawseq(self.tmpdir / "trimall.db", self.tmpdir / "dball")

                qenv: Dict[str, str] = {}
                if not no_qcache:
                    s1c = self.tmpdir / "s1.qcache"
                    s2c = self.tmpdir / "s2.qcache"
                    if dd == 1:
                        if s1c.exists() and s1c.stat().st_size > 0:
                            qenv["QCM_CACHE_LOAD"] = str(s1c)
                        qenv["QCM_CACHE_SAVE"] = str(s2c)
                    else:
                        if s2c.exists() and s2c.stat().st_size > 0:
                            qenv["QCM_CACHE_LOAD"] = str(s2c)
                        elif s1c.exists() and s1c.stat().st_size > 0:
                            qenv["QCM_CACHE_LOAD"] = str(s1c)

                self._run_checked_no_aln(
                    f"{self.bindir}/qcmsearch --noali -A {self.tmpdir}/cmsearch.{dd}.a2m --cpu {self.cpu} {inc_e} "
                    f"{self.tmpdir}/infernal.cm {self.tmpdir}/dball",
                    tag=f"qcmsearch_s2_dd{dd}",
                    env=qenv or None,
                )
                self._add_query_to_a2m(self.tmpdir / f"cmsearch.{dd}.a2m", self.tmpdir / f"cmsearch.{dd}.unfilter.afa")
                self._run_hhfilter(
                    self.cfg.max_hhfilter_seqs,
                    self.cfg.min_hhfilter_seqs,
                    self.tmpdir / f"cmsearch.{dd}.unfilter.afa",
                    self.tmpdir / f"cmsearch.{dd}.afa",
                )
                plain_to_gz(self.tmpdir / f"cmsearch.{dd}.afa", cm_dd_gz)

            nf = self._run_cal_nf(self.tmpdir / f"cmsearch.{dd}.afa")
            hitnum = count_fasta_seqs(self.tmpdir / f"cmsearch.{dd}.afa")
            if nf >= self.cfg.target_nf or (self.cfg.fast and hitnum >= self.cfg.max_hhfilter_seqs):
                print(f"output cmsearch.{dd}.afa (Nf>={nf}) as final MSA", flush=True)
                return self._finalize(self.tmpdir / f"cmsearch.{dd}.afa", f"cmsearch.{dd}.afa (Nf>={nf})", nf)

        # Select MSA A with highest unfiltered fastNf
        max_nf = 0.0
        max_hitnum = 0
        final_msa = "cmsearch.2.afa"
        for msa in ("cmsearch.afa", "cmsearch.1.afa", "cmsearch.2.afa"):
            nf = run_fast_nf(f"{self.bindir}/fastNf", self.tmpdir / msa)
            hitnum = count_fasta_seqs(self.tmpdir / msa)
            if nf >= max_nf:
                max_nf = nf
                max_hitnum = hitnum
                final_msa = msa
        if nf >= self.cfg.target_nf or (self.cfg.fast and hitnum >= self.cfg.max_hhfilter_seqs):
            print(f"output {final_msa} (Nf={max_nf}) as final MSA", flush=True)
            return self._finalize(self.tmpdir / final_msa, f"{final_msa} (Nf={max_nf})", max_nf)

        print(f"output {final_msa} (Nf={max_nf}) as final MSA A", flush=True)
        plain_to_gz(self.tmpdir / final_msa, Path(f"{self.prefix}.a.afa.gz"))

        # Stage 3: RNAcmap-style alternative CM without nhmmer (MSA B)
        print("==== alternative covariance model without nhmmer ====", flush=True)
        all_dbs = list(self.dbs.db1) + list(self.dbs.db2)
        db2_set = set(self.dbs.db2)
        max_nf = 0.0
        final_msa = "cmsearch.b0.afa"
        if not (self.tmpdir / "dball").exists() or (self.tmpdir / "dball").stat().st_size == 0:
            self._sys(f"cat {self.tmpdir}/db {self.tmpdir}/db1 {self.tmpdir}/db2 > {self.tmpdir}/trimall.db")
            self._rmredundant_rawseq(self.tmpdir / "trimall.db", self.tmpdir / "dball")

        for d, db in enumerate(all_dbs):
            bd_cm = Path(f"{self.prefix}.b{d}.cm")
            if bd_cm.exists() and bd_cm.stat().st_size > 0:
                shutil.copy2(bd_cm, self.tmpdir / "blastn.cm")
            else:
                strand = "both" if db in db2_set else "plus"
                self._sys(
                    f"{self.bindir}/blastn -db {db} -query {self.tmpdir}/seq.fasta -out {self.tmpdir}/seq.blastn.out "
                    f"-evalue 0.001 -num_descriptions 1 -num_threads {self.cpu} -line_length 1000 "
                    f"-num_alignments 50000 -strand {strand} -task {self.task}"
                )
                self._sys(f"{self.bindir}/parse_blastn_local.pl {self.tmpdir}/seq.blastn.out {self.tmpdir}/seq.fasta {self.tmpdir}/seq.blastn.N.afa")
                self._sys(f"{self.bindir}/fixAlnX {self.tmpdir}/seq.blastn.N.afa N {self.tmpdir}/seq.blastn.afa")
                self._add_ss_to_cm(self.tmpdir / "seq.blastn.afa", self.tmpdir / "blastn.cm")
                shutil.copy2(self.tmpdir / "blastn.cm", bd_cm)

            bd_gz = Path(f"{self.prefix}.cmsearch.b{d}.afa.gz")
            if count_gz_lines(bd_gz) > 0:
                gz_to_plain(bd_gz, self.tmpdir / f"cmsearch.b{d}.afa")
            else:
                strand = "" if db in db2_set else "--toponly"
                self._run_checked_no_aln(
                    f"{self.bindir}/qcmsearch {strand} --noali -A {self.tmpdir}/cmsearch.b{d}.a2m --cpu {self.cpu} "
                    f"--incE 10.0 {self.tmpdir}/blastn.cm {self.tmpdir}/dball",
                    tag=f"qcmsearch_b{d}",
                )
                self._add_query_to_a2m(self.tmpdir / f"cmsearch.b{d}.a2m", self.tmpdir / f"cmsearch.b{d}.unfilter.afa")
                self._sys(
                    f"{self.bindir}/fasta2pfam {self.tmpdir}/cmsearch.b{d}.unfilter.afa |cat -n |sort -u -k3|sort -n|"
                    f"grep -ohP '\\S+\\s\\S+$'| {self.bindir}/pfam2fasta - > {self.tmpdir}/cmsearch.b{d}.uniq.afa"
                )
                hitnum = count_fasta_seqs(self.tmpdir / f"cmsearch.b{d}.uniq.afa")
                shutil.copy2(self.tmpdir / f"cmsearch.b{d}.uniq.afa", self.tmpdir / f"cmsearch.b{d}.afa")
                if hitnum >= self.cfg.max_hhfilter_seqs:
                    self._run_hhfilter(
                        self.cfg.max_hhfilter_seqs,
                        self.cfg.min_hhfilter_seqs,
                        self.tmpdir / f"cmsearch.b{d}.uniq.afa",
                        self.tmpdir / f"cmsearch.b{d}.afa",
                    )
                (self.tmpdir / f"cmsearch.b{d}.uniq.afa").unlink(missing_ok=True)
                plain_to_gz(self.tmpdir / f"cmsearch.b{d}.afa", bd_gz)

            hitnum = count_fasta_seqs(self.tmpdir / f"cmsearch.b{d}.afa")
            nf = self._run_cal_nf(self.tmpdir / f"cmsearch.b{d}.afa")
            if nf > max_nf or hitnum >= self.cfg.max_hhfilter_seqs:
                max_nf = nf
                final_msa = f"cmsearch.b{d}.afa"
            if nf >= self.cfg.target_nf:
                break

        print(f"output {final_msa} (Nf={max_nf}) as final MSA B", flush=True)
        plain_to_gz(self.tmpdir / final_msa, Path(f"{self.prefix}.b.afa.gz"))

        # Stage 4: Select MSA A vs B by parallel plmc contact score
        contact_txt = Path(f"{self.prefix}.contact.txt")
        sorted_contact = self.tmpdir / "sorted.contact.txt"
        if contact_txt.exists() and contact_txt.stat().st_size > 0:
            shutil.copy2(contact_txt, sorted_contact)
        else:
            dot_p = self.tmpdir / "seq.dbn.dot"
            dot_p.write_text((self.tmpdir / "seq.fasta").read_text() + (self.tmpdir / "RNAfold.dbn").read_text())
            self._sys(
                f"{self.bindir}/dot2ct {dot_p} {self.tmpdir}/seq.dbn.ct",
                env={"DATAPATH": str(self.tools.data_dir)},
            )
            pair_set = set()
            min_sep = 4
            ct_pat = re.compile(r"^\s*(\d+)\s+\w+\s+\d+\s+\d+\s+(\d+)")
            for ln in (self.tmpdir / "seq.dbn.ct").read_text().splitlines():
                m = ct_pat.match(ln)
                if m:
                    i, j = int(m.group(1)), int(m.group(2))
                    if j - i >= min_sep:
                        pair_set.add((i, j))

            plmc_msas = [Path(f"{self.prefix}.a.afa.gz"), Path(f"{self.prefix}.b.afa.gz")]
            serial_plmc = self.cfg.serial_plmc or bool(os.environ.get("RMSA_SERIAL_PLMC"))
            parallel = self.cpu > 1 and not serial_plmc

            if parallel:
                for mi, msa_p in enumerate(plmc_msas):
                    gz_to_plain(msa_p, self.tmpdir / f"seq.{mi}.afa")

                def _run_plmc(mi: int) -> int:
                    seq_afa = self.tmpdir / f"seq.{mi}.afa"
                    return subprocess.run(
                        [
                            f"{self.bindir}/plmc",
                            "-c",
                            f"{seq_afa}.dca_plmc",
                            "-a",
                            "-ACGT",
                            "-le",
                            "20",
                            "-lh",
                            "0.01",
                            "-m",
                            "50",
                            str(seq_afa),
                        ]
                    ).returncode

                with ThreadPoolExecutor(max_workers=2) as ex:
                    rcs = list(ex.map(_run_plmc, range(len(plmc_msas))))
                if any(rc != 0 for rc in rcs):
                    raise RuntimeError(f"parallel plmc failed: {rcs}")

            valid_wc = {"AT", "TA", "CG", "GC", "GT", "TG"}
            dca_pat = re.compile(r"^(\d+)\s+-\s+(\d+)\s+-\s+0\s+([-.eE\d]+)$")
            scored_lines = []
            for mi, msa_p in enumerate(plmc_msas):
                seq_afa = self.tmpdir / (f"seq.{mi}.afa" if parallel else "seq.afa")
                if not parallel:
                    gz_to_plain(msa_p, seq_afa)
                nf_val = run_fast_nf(f"{self.bindir}/fastNf", seq_afa)
                if not parallel:
                    self._sys(f"{self.bindir}/plmc -c {seq_afa}.dca_plmc -a -ACGT -le 20 -lh 0.01 -m 50 {seq_afa}")

                r = subprocess.run(["sort", "-k6gr", f"{seq_afa}.dca_plmc"], capture_output=True, text=True, check=True)
                total_score = 0.0
                tp = fp = 0
                for ln in r.stdout.splitlines():
                    m = dca_pat.match(ln)
                    if not m:
                        continue
                    i, j, cscore = int(m.group(1)), int(m.group(2)), float(m.group(3))
                    if j - i < min_sep:
                        continue
                    nt = self.sequence[i - 1] + self.sequence[j - 1]
                    if nt not in valid_wc:
                        continue
                    if (i, j) in pair_set:
                        total_score += cscore
                        tp += 1
                    else:
                        total_score -= cscore
                        fp += 1
                    if tp + fp >= len(pair_set):
                        break
                # Format matching Perl NV default stringification (%.15g)
                line = f"{msa_p}\t{format_perl_float(nf_val)}\t{tp}\t{format_perl_float(total_score)}\n"
                print(line, end="", flush=True)
                scored_lines.append((total_score, line))
                seq_afa.unlink(missing_ok=True)

            unsorted_p = self.tmpdir / "unsorted.contact.txt"
            unsorted_p.write_text("".join(ln for _, ln in scored_lines))
            self._sys(f"sort -k4gr {unsorted_p} > {sorted_contact}")
            shutil.copy2(sorted_contact, contact_txt)

        if not sorted_contact.exists() or not sorted_contact.read_text().strip():
            raise RuntimeError(f"PLMC contact ranking failed: {sorted_contact} is missing or empty")
        winner_line = sorted_contact.read_text().splitlines()[0]
        winner_path = Path(winner_line.split()[0])
        print(f"output {winner_path} as final MSA", flush=True)
        final_plain = self.tmpdir / "final_winner.afa"
        gz_to_plain(winner_path, final_plain)
        return self._finalize(final_plain, f"plmc:{winner_path.name}", 0.0)


def run_strict(
    query_fasta: Path,
    dbs: DatabaseConfig,
    cfg: Optional[StrictConfig] = None,
    tools: Optional[ToolPaths] = None,
    output_prefix: Optional[Path] = None,
    tmpdir: Optional[Path] = None,
) -> Dict[str, object]:
    engine = StrictRMSAEngine(
        query_fasta=query_fasta,
        dbs=dbs,
        cfg=cfg or StrictConfig(),
        tools=tools or ToolPaths(),
        output_prefix=output_prefix,
        tmpdir=tmpdir,
    )
    return engine.run()
