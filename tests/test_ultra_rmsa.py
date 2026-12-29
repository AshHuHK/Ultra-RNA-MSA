#!/usr/bin/env python3
"""Unit and smoke tests for ultra_rmsa unified orchestrator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ultra_rmsa.cli import build_parser
from ultra_rmsa.config import DatabaseConfig, FastConfig, StrictConfig, ToolPaths
from ultra_rmsa.fast_engine import _parse_cmalign_pfam_to_afa_a3m
from ultra_rmsa.strict_engine import StrictRMSAEngine
from ultra_rmsa.utils import (
    a3m_to_afa_records,
    afa_to_a3m_records,
    format_perl_float,
    gz_to_plain,
    norm_acc,
    parse_fasta,
    plain_to_gz,
    run_fast_nf,
    validate_dot_bracket,
    write_fasta,
)


class TestUltraRMSAUtils(unittest.TestCase):
    def test_norm_acc(self):
        self.assertEqual(norm_acc("URS0000123456_9606_12_98_f extra"), "URS0000123456_9606")
        self.assertEqual(norm_acc("AB123456.1/10-200"), "AB123456.1")
        self.assertEqual(norm_acc("URS0000123456_1_500_r"), "URS0000123456")

    def test_a3m_afa_roundtrip(self):
        a3m = [("q", "ACGUA"), ("h1", "ACguGU-")]
        afa = a3m_to_afa_records(a3m)
        self.assertEqual(afa, [("q", "ACGUA"), ("h1", "ACGU-")])
        back = afa_to_a3m_records([("q", "AC--GUA"), ("h1", "ACggGU-")])
        self.assertEqual(back, [("q", "ACGUA"), ("h1", "ACggGU-")])

    def test_validate_dot_bracket(self):
        self.assertEqual(validate_dot_bracket("((..))\n", 6), "((..))")
        with self.assertRaises(ValueError):
            validate_dot_bracket("((..)", 5)
        with self.assertRaises(ValueError):
            validate_dot_bracket("((..))", 7)

    def test_parse_cmalign_pfam_filter(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            sto = d / "a.sto"
            sf = d / "s.txt"
            sto.write_text(
                "# STOCKHOLM 1.0\n"
                "hit_good   ACuGU\n"
                "hit_bad    AC-AA\n"
                "#=GC RF    xx.xx\n"
                "//\n"
            )
            sf.write_text(
                "# idx name len from to trunc bit_sc pp\n"
                "1 hit_good 5 1 4 no 24.5 0.99\n"
                "2 hit_bad  4 1 4 no  8.2 0.50\n"
            )
            afa, a3m, kept = _parse_cmalign_pfam_to_afa_a3m(sto, sf, "q", "ACGU", min_bits=15.0)
            self.assertEqual(kept, 1)
            self.assertEqual(len(afa), 2)
            self.assertEqual(afa[1], ("hit_good", "ACGU"))
            self.assertEqual(a3m[1], ("hit_good", "ACuGU"))

    def test_cli_parser_modes(self):
        p = build_parser()
        a1 = p.parse_args(["run", "q.fa", "--mode", "auto", "--refine", "cmalign", "--nf-threshold", "16"])
        self.assertEqual(a1.mode, "auto")
        self.assertEqual(a1.refine, "cmalign")
        self.assertEqual(a1.nf_threshold, 16.0)
        a2 = p.parse_args(["build-db", "a.fa.gz", "b.fa.gz", "-o", "out_dir", "--max-cluster-len", "10000"])
        self.assertEqual(a2.max_cluster_len, 10000)
        fc = FastConfig(sensitivity="loose")
        self.assertEqual(fc.max_seqs, 10000)
        self.assertEqual(fc.evalue, "10")

    def test_fastnf_binary_if_present(self):
        tools = ToolPaths()
        fn = Path(tools.tool("fastNf"))
        if fn.exists():
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "t.afa"
                write_fasta(p, [("q", "ACGUACGUACGU"), ("h1", "ACGUACGUACGU")])
                nf = run_fast_nf(str(fn), p)
                self.assertGreater(nf, 0.0)

    def test_perl_float_and_near_tie_contact_sort(self):
        import subprocess

        # Codex §33 near-tie counterexample: 1.234561 vs 1.234562 and real b301 -1.324274
        for val in (0.0, -0.0, 1.234561, 1.234562, -0.930971, -1.324274, 1e-5, 0.475665, 1.52906):
            got = format_perl_float(val)
            perl_got = subprocess.check_output(
                ["/usr/bin/perl", "-e", 'my $x = 0 + $ARGV[0]; print "$x";', "--", repr(val)],
                text=True,
            )
            self.assertEqual(got, perl_got, f"mismatch for {val}")

        lines = (
            f"query.a.afa.gz\t{format_perl_float(2.0)}\t1\t{format_perl_float(1.234561)}\n"
            f"query.b.afa.gz\t{format_perl_float(2.0)}\t1\t{format_perl_float(1.234562)}\n"
        )
        winner = subprocess.check_output(
            ["/usr/bin/sort", "-k4gr"], input=lines, text=True, env={"LC_ALL": "C"}
        ).splitlines()[0].split()[0]
        self.assertEqual(winner, "query.b.afa.gz")

    def test_strict_rejects_fast_cdhit_and_stale_prefix(self):
        import os

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            q = d / "q.fa"
            q.write_text(">q\nACGUACGUACGU\n")
            stale_afa = d / "out.afa"
            stale_afa.write_text(">stale\nACGUACGUACGU\n")
            dbs = DatabaseConfig(db1=[str(d / "fake_db")])
            eng = StrictRMSAEngine(q, dbs, cfg=StrictConfig(), tools=ToolPaths(), output_prefix=d / "out")

            old = os.environ.get("RMSA_DEV_CDHIT_FAST")
            try:
                os.environ["RMSA_DEV_CDHIT_FAST"] = "1"
                with self.assertRaises(ValueError):
                    eng._validate_inputs()
            finally:
                if old is None:
                    os.environ.pop("RMSA_DEV_CDHIT_FAST", None)
                else:
                    os.environ["RMSA_DEV_CDHIT_FAST"] = old

            with self.assertRaises(FileExistsError):
                eng._validate_inputs()

            with self.assertRaises(RuntimeError):
                eng._sys("exit 7", tag="fail_check")

    def test_gz_plain_overwrites_stale_dst(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "src.txt"
            gz = d / "out.txt.gz"
            dst = d / "dst.txt"
            src.write_text("v1\n")
            plain_to_gz(src, gz)
            gz_to_plain(gz, dst)
            self.assertEqual(dst.read_text(), "v1\n")
            src.write_text("v2_updated\n")
            plain_to_gz(src, gz)
            gz_to_plain(gz, dst)
            self.assertEqual(dst.read_text(), "v2_updated\n")

    def test_s35_strict_pipefail_stale_and_auto_isolation(self):
        import gzip
        from unittest.mock import patch
        from ultra_rmsa import auto_engine as ae

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            q = d / "q.fa"
            q.write_text(">q\nACGUACGUACGU\n")
            fake = d / "db"
            fake.write_text("validation-only")
            (d / "db.nal").touch()
            dbs = DatabaseConfig(db1=[str(fake)])
            tools = ToolPaths()

            # 1. Pipeline upstream failure must raise under pipefail
            eng = StrictRMSAEngine(q, dbs, cfg=StrictConfig(), tools=tools, output_prefix=d / "pf", tmpdir=d / "pf_tmp")
            with self.assertRaises(RuntimeError):
                eng._sys("(exit 7) | cat", tag="pipefail_test")

            # 2. Implicit .dbn and .cmsearch.b0.afa.gz must be rejected as stale
            (d / "st_dbn.dbn").write_text("(((......)))\n")
            eng_dbn = StrictRMSAEngine(q, dbs, cfg=StrictConfig(), tools=tools, output_prefix=d / "st_dbn", tmpdir=d / "st_dbn_tmp")
            with self.assertRaises(FileExistsError):
                eng_dbn._validate_inputs()

            (d / "st_b0.cmsearch.b0.afa.gz").write_bytes(gzip.compress(q.read_bytes()))
            eng_b0 = StrictRMSAEngine(q, dbs, cfg=StrictConfig(), tools=tools, output_prefix=d / "st_b0", tmpdir=d / "st_b0_tmp")
            with self.assertRaises(FileExistsError):
                eng_b0._validate_inputs()

            # 3. auto_engine isolates per-arm staging so strict fallback is not blocked by fast probe,
            #    and fallback_on_empty_strict_db publishes the winning arm's actual file!
            def stub_fast(query_fasta, dbs_arg, cfg, tools, output_prefix):
                arm = cfg.sensitivity
                out = Path(f"{output_prefix}.afa")
                out.write_text(f">{arm}\nACGUACGUACGU\n")
                return {"marker": arm, "fastNf": 3.0 if arm == "default" else 1.0, "afa_path": str(out)}

            def stub_strict(query_fasta, dbs_arg, cfg, tools, output_prefix):
                e = StrictRMSAEngine(query_fasta, dbs_arg, cfg, tools, output_prefix=output_prefix, tmpdir=Path(f"{output_prefix}_tmp"))
                e._validate_inputs()
                out = Path(f"{output_prefix}.afa")
                out.write_text(">strict\nACGUACGUACGU\n")
                return {"marker": "strict", "fastNf": 20.0, "afa_path": str(out)}

            with patch.object(ae, "run_fast", stub_fast), patch.object(ae, "run_strict", stub_strict):
                r_fb = ae.run_auto(q, dbs, tools=tools, output_prefix=d / "auto_ok")
                self.assertEqual(r_fb["route"], "STRICT_CM_FALLBACK")
                self.assertEqual(Path(r_fb["afa_path"]).read_text().splitlines()[0], ">strict")
                self.assertEqual(Path(f"{d / 'auto_ok'}.afa").read_text().splitlines()[0], ">strict")

                r_nodbs = ae.run_auto(
                    q, DatabaseConfig(),
                    cfg=ae.AutoConfig(fallback_on_empty_strict_db=True),
                    tools=tools, output_prefix=d / "auto_nodbs",
                )
                self.assertEqual(r_nodbs["route"], "FAST_ONLY_NO_STRICT_DB")
                self.assertEqual(r_nodbs["marker"], "default")
                self.assertEqual(Path(r_nodbs["afa_path"]).read_text().splitlines()[0], ">default")

    def test_blastdbcmd_missing_id_whitelist(self):
        import subprocess
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            q = d / "q.fa"
            q.write_text(">q\nACGUACGUACGU\n")
            fake = d / "db"
            fake.write_text("x")
            (d / "db.nal").touch()
            tab = d / "hits.tab"
            tab.write_text("MISSING_1\t1\t10\t1e-5\n")
            eng = StrictRMSAEngine(
                q, DatabaseConfig(db1=[str(fake)]),
                cfg=StrictConfig(cpu=1, serial_retrieve=True),
                tools=ToolPaths(), output_prefix=d / "bc", tmpdir=d / "bc_tmp",
            )
            eng.Lch = 12
            # Corrupt/fatal blastdbcmd error must raise RuntimeError (not be swallowed)
            def fake_run_fatal(cmd, *a, **kw):
                if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("blastdbcmd"):
                    return subprocess.CompletedProcess(cmd, 1, "", "BLAST Database error: No alias or index file found\n")
                return subprocess.run(cmd, *a, **kw)

            with patch("ultra_rmsa.strict_engine.subprocess.run", side_effect=fake_run_fatal):
                with self.assertRaises(RuntimeError):
                    eng._retrieve_seq(tab, str(fake), "t_fatal")

    def test_s37_relative_orientation_all_four_strands_iupac_and_single_point(self):
        from ultra_rmsa.fast_engine import HitRecord, _extract_subseqs_sfetch, _parse_hits_tsv
        from ultra_rmsa.utils import resolve_relative_strand, revcomp_iupac

        # 1. All 4 (q, t) strand combinations: (qs>qe) XOR (ts>te)
        self.assertFalse(resolve_relative_strand(1, 20, 10, 30))   # (+, +) -> +
        self.assertTrue(resolve_relative_strand(1, 20, 30, 10))    # (+, -) -> -
        self.assertTrue(resolve_relative_strand(20, 1, 10, 30))    # (-, +) -> -
        self.assertFalse(resolve_relative_strand(20, 1, 30, 10))   # (-, -) -> +

        # 2. Single-point endpoints must NEVER silently default to '+'
        with self.assertRaises(ValueError):
            resolve_relative_strand(10, 10, 20, 40)
        with self.assertRaises(ValueError):
            resolve_relative_strand(10, 30, 25, 25)
        self.assertFalse(resolve_relative_strand(10, 10, 20, 40, explicit_strand="+"))
        self.assertTrue(resolve_relative_strand(10, 10, 20, 40, explicit_strand="-"))

        # 3. Full IUPAC reverse complement (upper + lower + gaps)
        self.assertEqual(revcomp_iupac("ACGTU-RYSWKMBDHVn."), ".nBDHVKMWSRY-AACGT")

        # 4. End-to-end _parse_hits_tsv + _extract_subseqs_sfetch across all 4 orientations,
        #    head/tail boundary clamping, flanks, IUPAC letters, and multi-interval same target!
        tools = ToolPaths()
        if not tools.esl_sfetch_bin or not Path(tools.esl_sfetch_bin).exists():
            self.skipTest("esl-sfetch binary not present")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Construct a non-palindromic target with IUPAC & flanks
            # 1-based positions: 1..5 flankL="GGGGG", 6..25 core="ACGTRYSWKMBDHVAAACCC", 26..30 flankR="TTTTT"
            target_seq = "GGGGGACGTRYSWKMBDHVAAACCCTTTTT"
            rep_fa = d / "rep.fa"
            rep_fa.write_text(f">T1\n{target_seq}\n>T2\nAAAACCCGGGUUUACGTRYSWK\n")

            tsv = d / "hits.tsv"
            # Columns: query, target, fident, alnlen, evalue, bits, qstart, qend, tstart, tend
            tsv.write_text(
                "Q1\tT1\t0.95\t20\t1e-10\t50.0\t1\t20\t6\t25\n"      # (+, +) -> +
                "Q1\tT1\t0.95\t20\t1e-9\t48.0\t20\t1\t6\t25\n"       # (-, +) -> - (must RC!)
                "Q1\tT1\t0.95\t20\t1e-8\t46.0\t1\t20\t25\t6\n"       # (+, -) -> - (must RC!)
                "Q1\tT1\t0.95\t20\t1e-7\t44.0\t20\t1\t25\t6\n"       # (-, -) -> +
                "Q1\tT2\t0.90\t12\t1e-6\t40.0\t12\t1\t1\t12\n"       # head-clamped (-, +) -> -
            )
            hits_multi = _parse_hits_tsv(tsv, "Q1", dedup_target=False)
            self.assertEqual(len(hits_multi), 5)
            out_fa = d / "extracted.fa"
            n = _extract_subseqs_sfetch(hits_multi, rep_fa, tools.esl_sfetch_bin, out_fa, pad_flank=3, crop_to_hit=True)
            self.assertEqual(n, 5)
            recs = parse_fasta(out_fa)
            # Slice 1-based [3..28] of T1 = target_seq[2:28]
            expected_fwd = target_seq[2:28]
            expected_rev = revcomp_iupac(expected_fwd, rna=False)
            self.assertEqual(recs[0][1], expected_fwd)   # (+, +)
            self.assertEqual(recs[1][1], expected_rev)   # (-, +) -> fixed!
            self.assertEqual(recs[2][1], expected_rev)   # (+, -)
            self.assertEqual(recs[3][1], expected_fwd)   # (-, -)
            # Head-clamped T2 [1..15] reversed with IUPAC
            self.assertEqual(recs[4][1], revcomp_iupac("AAAACCCGGGUUUACGTRYSWK"[0:15], rna=False))

    def test_s37_fastnf_tu_isomorphism_and_no_rounding(self):
        from ultra_rmsa.utils import NF_NORM_VERSION, run_fast_nf_normalized

        tools = ToolPaths()
        fn_bin = tools.tool("fastNf")
        if not Path(fn_bin).exists():
            self.skipTest("fastNf binary not present")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            afa_dna = d / "dna.afa"
            afa_rna = d / "rna.afa"
            afa_dna.write_text(">q\nAAAAAATTTT\n>h1\nAAAAAA----\n")
            afa_rna.write_text(">q\nAAAAAAUUUU\n>h1\nAAAAAA----\n")
            dna_val, dna_leg, meta_d = run_fast_nf_normalized(fn_bin, afa_dna)
            rna_val, rna_leg, meta_r = run_fast_nf_normalized(fn_bin, afa_rna)
            # Legacy RNA drops from 0.632456 to 0.316228 because U collides with gap code 0!
            self.assertGreater(dna_leg, rna_leg + 0.2)
            # Normalized Track B scoring restores exact T/U isomorphism!
            self.assertAlmostEqual(dna_val, rna_val, places=6)
            self.assertEqual(meta_r["norm_version"], NF_NORM_VERSION)
            self.assertIsNotNone(meta_r["fastnf_bin_sha256"])
            # Ensure RNA output file itself was NOT mutated
            self.assertIn("UUUU", afa_rna.read_text())

    def test_s37_auto_cross_run_atomic_publish_and_path_rewrite(self):
        import json
        from unittest.mock import patch
        from ultra_rmsa import auto_engine as ae

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            q = d / "q.fa"
            q.write_text(">q\nACGUACGUACGU\n")
            fake = d / "db"
            fake.write_text("x")
            (d / "db.nal").touch()
            dbs = DatabaseConfig(db1=[str(fake)])
            tools = ToolPaths()

            # 1. Non-existent nested parent dir must be created automatically
            nested_prefix = d / "new_parent" / "sub" / "out"

            def stub_fast_hit(query_fasta, dbs_arg, cfg, tools, output_prefix):
                Path(f"{output_prefix}.afa").write_text(">fast_win\nACGUACGUACGU\n")
                Path(f"{output_prefix}.a3m").write_text(">fast_win\nACGUACGUACGU\n")
                return {
                    "fastNf": 25.0,
                    "afa_path": f"{output_prefix}.afa",
                    "a3m_path": f"{output_prefix}.a3m",
                }

            with patch.object(ae, "run_fast", stub_fast_hit):
                r1 = ae.run_auto(q, dbs, tools=tools, output_prefix=nested_prefix)
                self.assertEqual(r1["route"], "FAST_DEFAULT_HIT")
                self.assertTrue(Path(f"{nested_prefix}.a3m").exists())
                self.assertTrue(Path(f"{nested_prefix}.auto_manifest.json").exists())

                # 2. Dirty prefix must be REJECTED by default (allow_overwrite=False)
                with self.assertRaises(FileExistsError):
                    ae.run_auto(q, dbs, tools=tools, output_prefix=nested_prefix)

            # 3. Cross-run switch fast -> strict with allow_overwrite=True:
            #    stale .a3m must be REMOVED, and .contact.txt must rewrite staging paths to final_prefix!
            def stub_fast_low(query_fasta, dbs_arg, cfg, tools, output_prefix):
                Path(f"{output_prefix}.afa").write_text(">fast_low\nACGUACGUACGU\n")
                Path(f"{output_prefix}.a3m").write_text(">fast_low\nACGUACGUACGU\n")
                return {"fastNf": 2.0, "afa_path": f"{output_prefix}.afa", "a3m_path": f"{output_prefix}.a3m"}

            def stub_strict_win(query_fasta, dbs_arg, cfg, tools, output_prefix):
                Path(f"{output_prefix}.afa").write_text(">strict_win\nACGUACGUACGU\n")
                Path(f"{output_prefix}.a.afa.gz").write_bytes(b"fake_gz_a")
                Path(f"{output_prefix}.b.afa.gz").write_bytes(b"fake_gz_b")
                Path(f"{output_prefix}.cm").write_text("CM\n")
                Path(f"{output_prefix}.contact.txt").write_text(
                    f"{output_prefix}.b.afa.gz\t1.5\t10\t2.5\n"
                    f"{output_prefix}.a.afa.gz\t1.2\t8\t1.1\n"
                )
                return {
                    "fastNf": 1.5,
                    "afa_path": f"{output_prefix}.afa",
                    "cm_path": f"{output_prefix}.cm",
                }

            with patch.object(ae, "run_fast", stub_fast_low), patch.object(ae, "run_strict", stub_strict_win):
                r2 = ae.run_auto(
                    q, dbs,
                    cfg=ae.AutoConfig(allow_overwrite=True),
                    tools=tools, output_prefix=nested_prefix,
                )
                self.assertEqual(r2["route"], "STRICT_CM_FALLBACK")
                v2 = ae.load_verified_release(nested_prefix)
                self.assertEqual(v2["route"], "STRICT_CM_FALLBACK")
                self.assertIn(".afa", v2["files_by_suffix"])
                self.assertNotIn(".a3m", v2["files_by_suffix"])
                self.assertEqual(Path(v2["files_by_suffix"][".afa"]).read_text().splitlines()[0], ">strict_win")
                # Contact paths MUST point inside immutable release dir (existing files), NEVER staging dir!
                ct_txt = Path(v2["files_by_suffix"][".contact.txt"]).read_text()
                self.assertNotIn("_auto_", ct_txt)
                self.assertIn(v2["files_by_suffix"][".b.afa.gz"], ct_txt)
                self.assertTrue(Path(v2["files_by_suffix"][".b.afa.gz"]).exists())

            # 4. Mid-publish failure (missing primary .afa OR injected os.replace error) MUST leave
            #    prior committed release 100% intact and SHA-256 verified!
            def stub_broken_fast(query_fasta, dbs_arg, cfg, tools, output_prefix):
                Path(f"{output_prefix}.a3m").write_text(">broken_only_a3m\nACGUACGUACGU\n")
                return {"fastNf": 99.0, "afa_path": f"{output_prefix}.afa", "a3m_path": f"{output_prefix}.a3m"}

            with patch.object(ae, "run_fast", stub_broken_fast):
                with self.assertRaises(RuntimeError):
                    ae.run_auto(
                        q, dbs,
                        cfg=ae.AutoConfig(allow_overwrite=True),
                        tools=tools, output_prefix=nested_prefix,
                    )
                v_after_broken = ae.load_verified_release(nested_prefix)
                self.assertEqual(v_after_broken["release_id"], v2["release_id"])
                self.assertEqual(v_after_broken["route"], "STRICT_CM_FALLBACK")

            # Inject os.replace failure right at the single pointer commit point (Codex §39 s39_auto.py gate!)
            with patch.object(ae, "run_fast", stub_fast_hit), patch("ultra_rmsa.auto_engine.os.replace", side_effect=OSError("injected disk error")):
                with self.assertRaises(OSError):
                    ae.run_auto(
                        q, dbs,
                        cfg=ae.AutoConfig(allow_overwrite=True),
                        tools=tools, output_prefix=nested_prefix,
                    )
                v_after_fault = ae.load_verified_release(nested_prefix)
                self.assertEqual(v_after_fault["release_id"], v2["release_id"])
                self.assertEqual(v_after_fault["route"], "STRICT_CM_FALLBACK")
                self.assertEqual(Path(v_after_fault["files_by_suffix"][".afa"]).read_text().splitlines()[0], ">strict_win")

            # 5. Reverse switch strict -> fast commits new immutable release; prior release dir stays
            #    intact for slow concurrent readers while pointer serves ONLY new fast files!
            with patch.object(ae, "run_fast", stub_fast_hit):
                r3 = ae.run_auto(
                    q, dbs,
                    cfg=ae.AutoConfig(allow_overwrite=True),
                    tools=tools, output_prefix=nested_prefix,
                )
                self.assertEqual(r3["route"], "FAST_DEFAULT_HIT")
                v3 = ae.load_verified_release(nested_prefix)
                self.assertEqual(v3["route"], "FAST_DEFAULT_HIT")
                self.assertIn(".a3m", v3["files_by_suffix"])
                self.assertNotIn(".cm", v3["files_by_suffix"])
                self.assertNotIn(".contact.txt", v3["files_by_suffix"])
                # Slow reader bound to v2 can STILL read its immutable snapshot safely!
                self.assertTrue(Path(v2["files_by_suffix"][".afa"]).exists())
                self.assertTrue(Path(v2["manifest_path"]).exists())

            # 6. Two consecutive generations (V0 -> V1 -> V2): slow reader holding V0 survives both commits!
            v_gen_prefix = d / "gen_test" / "out"
            with patch.object(ae, "run_fast", stub_fast_hit):
                ae.run_auto(q, dbs, cfg=ae.AutoConfig(versioned_publish=True), tools=tools, output_prefix=v_gen_prefix)
                v0 = ae.load_verified_release(v_gen_prefix)
                ae.run_auto(q, dbs, cfg=ae.AutoConfig(versioned_publish=True), tools=tools, output_prefix=v_gen_prefix)
                ae.run_auto(q, dbs, cfg=ae.AutoConfig(versioned_publish=True), tools=tools, output_prefix=v_gen_prefix)
                v2_gen = ae.load_verified_release(v_gen_prefix)
                self.assertNotEqual(v0["release_id"], v2_gen["release_id"])
                # Slow reader bound to V0 still sees intact V0 files!
                self.assertTrue(Path(v0["files_by_suffix"][".afa"]).exists())
                self.assertEqual(Path(v0["files_by_suffix"][".afa"]).read_text().splitlines()[0], ">fast_win")

            # 7. Post-replace parent-dir fsync failure: MUST NOT delete newly committed release!
            real_fsync_dir = ae._fsync_dir
            fsync_calls = {"n": 0}
            def fail_last_fsync(p):
                fsync_calls["n"] += 1
                if p == v_gen_prefix.parent:
                    raise OSError("post-replace parent fsync error")
                return real_fsync_dir(p)

            with patch.object(ae, "run_fast", stub_fast_hit), patch.object(ae, "_fsync_dir", side_effect=fail_last_fsync):
                with self.assertRaises(RuntimeError) as ctx:
                    ae.run_auto(q, dbs, cfg=ae.AutoConfig(versioned_publish=True), tools=tools, output_prefix=v_gen_prefix)
                self.assertIn("Do NOT assume rollback", str(ctx.exception))
                # Pointer points to new committed release AND its directory was NOT deleted!
                v_post = ae.load_verified_release(v_gen_prefix)
                self.assertNotEqual(v_post["release_id"], v2_gen["release_id"])

            # 8. Tampered cross-generation release_id in manifest rejected by load_verified_release!
            man_p = Path(v_post["manifest_path"])
            tampered = json.loads(man_p.read_text())
            tampered["release_id"] = "r_forged_wrong_gen"
            man_p.write_text(json.dumps(tampered))
            with self.assertRaises(ValueError):
                ae.load_verified_release(v_gen_prefix)

    def test_p2_fast_resdb2a3m_parity_and_guards(self):
        import os, struct, subprocess

        tools = ToolPaths()
        if not tools.fast_resdb2a3m_bin or not Path(tools.fast_resdb2a3m_bin).exists():
            self.skipTest("fast_resdb2a3m binary not present")
        if not tools.riboseek_bin or not Path(tools.riboseek_bin).exists():
            self.skipTest("riboseek binary not present")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            qfa = d / "q.fa"
            tfa = d / "t.fa"
            qfa.write_text(">q1\nGCTAGCTAGCATCGATCGATCGTAGCTAGCATCGATCGATCG\n>q_orphan\nCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC\n")
            tfa.write_text(
                ">t_fwd_delq\nTTTTTGCTAGCTAGCATCGAAACCGATCGATCGTAGCTAGCATCGATCGATCGAAAAA\n"
                ">t_fwd_delt\nTTTTTGCTAGCTAGCATCGATCGTAGCTAGCATCGATCGATCGAAAAA\n"
                ">t_rev_both\nAAAAACGATCGATCGATGCTAGCTACGATCGATCGGGTTTTCGATGCTAGCTAGCTTTTT\n"
            )
            subprocess.run([tools.riboseek_bin, "createdb", str(qfa), str(d / "qdb"), "--dbtype", "2"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([tools.riboseek_bin, "createdb", str(tfa), str(d / "tdb"), "--dbtype", "2"], check=True, stdout=subprocess.DEVNULL)
            env = os.environ.copy()
            env["MMSEQS_FORCE_MERGE"] = "1"
            subprocess.run(
                [tools.riboseek_bin, "search", str(d / "qdb"), str(d / "tdb"), str(d / "res"), str(d / "stmp"), "-a", "1", "-e", "10", "--threads", "4"],
                check=True, env=env, stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [tools.riboseek_bin, "result2msa", str(d / "qdb"), str(d / "tdb"), str(d / "res"), str(d / "msa"), "--msa-format-mode", "6", "--threads", "4"],
                check=True, stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [tools.riboseek_bin, "unpackdb", str(d / "msa"), str(d / "msa_dir"), "--unpack-suffix", ".a3m", "--unpack-name-mode", "1"],
                check=True, stdout=subprocess.DEVNULL,
            )
            subprocess.run([tools.fast_resdb2a3m_bin, "build-index", str(d / "tdb")], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "qdb"), str(d / "tdb"), str(d / "res"), str(d / "exp"), "--mode", "all", "--also-dna-afa", "--verify-sha"],
                check=True, stdout=subprocess.DEVNULL,
            )
            nat_q1 = [s for _, s in parse_fasta(d / "msa_dir" / "0.a3m")]
            exp_q1 = [s for _, s in parse_fasta(d / "exp" / "q1.a3m")]
            self.assertEqual(exp_q1, nat_q1)
            self.assertEqual(len(parse_fasta(d / "exp" / "q_orphan.a3m")), 1)

            # Codex §41 asymmetric 4-orientation CIGAR ('1M1I1M2D2M') + ALL 10 malformed CIGAR negative cases!
            q4 = d / "q4.fa"
            t4 = d / "t4.fa"
            q4.write_text(">q4\nACGTACGT\n")
            t4.write_text(">t4\nARYGKT\n")
            subprocess.run([tools.riboseek_bin, "createdb", str(q4), str(d / "q4db"), "--dbtype", "2"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([tools.riboseek_bin, "createdb", str(t4), str(d / "t4db"), "--dbtype", "2"], check=True, stdout=subprocess.DEVNULL)
            subprocess.run([tools.fast_resdb2a3m_bin, "build-index", str(d / "t4db")], check=True, stdout=subprocess.DEVNULL)
            # Expected A3M rows verified by Codex §41 s41_checks.py!
            expected_4 = [
                ((1, 5, 0, 5), "-A-RygKU--"),
                ((1, 5, 5, 0), "-A-McrYU--"),
                ((5, 1, 0, 5), "-AMcrY-U--"),
                ((5, 1, 5, 0), "-ARygK-U--"),
            ]
            res4_lines = []
            for (x, y, u, v), _ in expected_4:
                res4_lines.append(f"0\t20\t0.8\t1e-5\t{x}\t{y}\t8\t{u}\t{v}\t6\t{x}\t{y}\t0\t1\t1M1I1M2D2M\n")
            res4_bytes = ("".join(res4_lines) + "\0").encode()
            (d / "res4").write_bytes(res4_bytes)
            (d / "res4.index").write_text(f"0\t0\t{len(res4_bytes)}\n")
            (d / "res4.dbtype").write_bytes(struct.pack("<I", 5))
            subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "q4db"), str(d / "t4db"), str(d / "res4"), str(d / "exp4"), "--mode", "all"],
                check=True, stdout=subprocess.DEVNULL,
            )
            got_4 = [s for _, s in parse_fasta(d / "exp4" / "q4.a3m")][1:]
            self.assertEqual(got_4, [exp for _, exp in expected_4])

            # All 10 Codex §41 malformed CIGAR strings MUST fail non-zero!
            bad_cigars = ["", "5M", "0M", "5MQ", "-1M", "1M1I1M2D2M1", "1M1I1M2D1M", "1M1I1M2D0M", "5M4294967296D", "1M1D1M2I2M"]
            for idx_b, bc in enumerate(bad_cigars):
                rb = f"0\t20\t0.8\t1e-5\t1\t5\t8\t0\t5\t6\t1\t5\t0\t1\t{bc}\n\0".encode()
                (d / f"rb{idx_b}").write_bytes(rb)
                (d / f"rb{idx_b}.index").write_text(f"0\t0\t{len(rb)}\n")
                (d / f"rb{idx_b}.dbtype").write_bytes(struct.pack("<I", 5))
                pb = subprocess.run(
                    [tools.fast_resdb2a3m_bin, "export", str(d / "q4db"), str(d / "t4db"), str(d / f"rb{idx_b}"), str(d / f"eb{idx_b}"), "--mode", "all"],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(pb.returncode, 0, f"Malformed CIGAR '{bc}' unexpectedly succeeded!")

            # GPU-padded dbtype (0x00480001) MUST be rejected by build-index!
            (d / "t4db.dbtype").write_bytes(struct.pack("<I", 0x00480001))
            p_gpu = subprocess.run([tools.fast_resdb2a3m_bin, "build-index", str(d / "t4db")], capture_output=True, text=True)
            self.assertNotEqual(p_gpu.returncode, 0)
            self.assertIn("GPU-padded", p_gpu.stderr)

            # Stale binidx rejected non-zero
            os.utime(d / "tdb.index", (1700000000, 1700000000))
            p_st = subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "qdb"), str(d / "tdb"), str(d / "res"), str(d / "exp2")],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_st.returncode, 0)
            self.assertIn("Stale binidx", p_st.stderr)

    def test_s44_contract_hardening_exporter_fast_and_cross_prefix(self):
        import json, struct, subprocess
        from unittest.mock import patch
        from ultra_rmsa import auto_engine as ae
        from ultra_rmsa import fast_engine as fe

        tools = ToolPaths()
        if not tools.fast_resdb2a3m_bin or not Path(tools.fast_resdb2a3m_bin).exists():
            self.skipTest("fast_resdb2a3m binary not present")

        def make_mmseqs_db(path: Path, records: list[str], dtype: int = 1) -> None:
            data = b""
            idx_lines = []
            for i, s in enumerate(records):
                rec = (s.encode() + b"\n\0") if s else b"\0"
                idx_lines.append(f"{i}\t{len(data)}\t{len(rec)}\n")
                data += rec
            path.write_bytes(data)
            path.with_suffix(".index").write_text("".join(idx_lines))
            path.with_suffix(".dbtype").write_bytes(struct.pack("<I", dtype))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            long_acc = "LONG_ACC_" + ("X" * 310)
            make_mmseqs_db(d / "q", ["ACGT", "TTTT"], 1)
            make_mmseqs_db(d / "q_h", ["qa", "qb"], 12)
            make_mmseqs_db(d / "t", ["ACGT", "TTTT"], 1)
            make_mmseqs_db(d / "t_h", [long_acc + " desc", "beta"], 12)
            subprocess.run([tools.fast_resdb2a3m_bin, "build-index", str(d / "t")], check=True, stdout=subprocess.DEVNULL)

            rs = [
                "0\t12\t1.000\t0.001\t0\t3\t4\t0\t3\t4\t4M",
                "1\t12\t1.000\t0.001\t0\t3\t4\t0\t3\t4\t4M",
            ]
            # 1. Healthy reference + >256-byte target header token preservation + JSON denominators
            make_mmseqs_db(d / "res", rs, 5)
            p_ok = subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(d / "out_ok"), "--mode", "all", "--verify-sha"],
                capture_output=True, text=True, check=True,
            )
            meta = json.loads(p_ok.stdout)
            self.assertEqual(meta["total_raw_intervals"], 2)
            self.assertEqual(meta["total_unique_targets"], 2)
            self.assertIn(long_acc, (d / "out_ok" / "qa.afa").read_text())

            # 2. Valid empty_NUL record (1-byte NUL for 0-hit query) succeeds with [2, 1]
            make_mmseqs_db(d / "res", [rs[0], ""], 5)
            subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(d / "out_empty"), "--mode", "all"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(len(parse_fasta(d / "out_empty" / "qb.afa")), 1)

            # 3. All 6 Codex §43 malformed contract controls MUST fail non-zero!
            for case in ("missing_last_index", "bad_index_tail", "duplicate_key", "target_length", "missing_NUL", "output_path_occupied"):
                make_mmseqs_db(d / "res", rs, 5)
                idx_p = d / "res.index"
                orig = idx_p.read_text().splitlines(keepends=True)
                out_p = d / f"out_{case}"
                if case == "missing_last_index":
                    idx_p.write_text(orig[0])
                elif case == "bad_index_tail":
                    idx_p.write_text(orig[0] + "1\t")
                elif case == "duplicate_key":
                    idx_p.write_text(orig[0] + "0" + orig[1][1:])
                elif case == "target_length":
                    make_mmseqs_db(d / "res", [rs[0], rs[1].replace("\t4\t4M", "\t5\t4M")], 5)
                elif case == "missing_NUL":
                    (d / "res").write_bytes((d / "res").read_bytes()[:-1] + b"\n")
                elif case == "output_path_occupied":
                    out_p.write_text("occupied")
                pr = subprocess.run(
                    [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(out_p), "--mode", "all"],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(pr.returncode, 0, f"Malformed case {case} unexpectedly returned 0!")

            # 4. auto_engine.load_verified_release MUST reject cross-prefix pointer swap & wrong query SHA
            for name in ("alpha", "beta"):
                sd = d / f"src_{name}"
                sd.mkdir()
                sp = sd / name
                for ext in ("afa", "a3m"):
                    sp.with_suffix(f".{ext}").write_text(f">{name}\nACGU\n")
                ae._publish_arm_outputs(sp, d / name, {"query_sha256": f"sha_{name}"}, "FAST_DEFAULT_HIT", versioned=True)
                v = ae.load_verified_release(d / name, expected_query_sha256=f"sha_{name}")
                self.assertEqual(v["prefix"], str((d / name).resolve()))
            with self.assertRaises(ValueError):
                ae.load_verified_release(d / "alpha", expected_query_sha256="sha_wrong")
            (d / "alpha.current.json").write_bytes((d / "beta.current.json").read_bytes())
            with self.assertRaises(ValueError):
                ae.load_verified_release(d / "alpha")

            # 5. fast_engine gpuserver live-instance guard + server-K guard + native dedup member policy parity
            qfa = d / "q_srv.fa"
            qfa.write_text(">q_srv\nACGUACGU\n")
            with patch("ultra_rmsa.fast_engine.subprocess.run") as mock_sub:
                # Manual gpu_server_max_seqs MUST NOT bypass live instance check unless allow_unverified_gpu_server=True!
                with patch("ultra_rmsa.fast_engine._detect_gpuserver_instances", return_value=[]):
                    with self.assertRaises(ValueError):
                        fe.run_fast(
                            qfa,
                            DatabaseConfig(gpu_target_db=str(d / "t")),
                            cfg=FastConfig(gpu_server=True, gpu_server_max_seqs=5000, max_seqs=500),
                            tools=tools,
                            output_prefix=d / "srv_out_nolive",
                        )
                # Live server capacity mismatch must be rejected BEFORE search
                fake_live = [{"pid": 99999, "namespace": "", "max_seqs": 250, "db_arg": str(d / "t"), "cuda_visible_devices": "0", "cmdline": ["riboseek", "gpuserver", str(d / "t")]}]
                with patch("ultra_rmsa.fast_engine._detect_gpuserver_instances", return_value=fake_live):
                    with self.assertRaises(ValueError):
                        fe.run_fast(
                            qfa,
                            DatabaseConfig(gpu_target_db=str(d / "t")),
                            cfg=FastConfig(gpu_server=True, max_seqs=500),
                            tools=tools,
                            output_prefix=d / "srv_out",
                        )
                # Live server DB mismatch must be rejected BEFORE search
                fake_wrong_db = [{"pid": 99999, "namespace": "", "max_seqs": 5000, "db_arg": str(d / "q"), "cuda_visible_devices": "0", "cmdline": ["riboseek", "gpuserver", str(d / "q")]}]
                with patch("ultra_rmsa.fast_engine._detect_gpuserver_instances", return_value=fake_wrong_db):
                    with self.assertRaises(ValueError):
                        fe.run_fast(
                            qfa,
                            DatabaseConfig(gpu_target_db=str(d / "t")),
                            cfg=FastConfig(gpu_server=True, max_seqs=500),
                            tools=tools,
                            output_prefix=d / "srv_out_db",
                        )
                self.assertEqual(mock_sub.call_count, 3)  # All 3 stopped right after createdb, BEFORE search!

            deduped = fe._dedup_native_a3m_records([
                ("q", "ACGU"),
                ("T1\t20\t0.8\t1e-2\t0\t3\t4\t0\t3\t4", "ACGU"),
                ("T1\t50\t0.9\t1e-8\t2\t3\t4\t2\t3\t4", "--GU"),
                ("T1\t50\t0.9\t1e-8\t0\t1\t4\t0\t1\t4", "AC--"),
                ("T2\t30\t0.8\t1e-4\t0\t3\t4\t0\t3\t4", "ACGG"),
            ])
            self.assertEqual([h.split("\t")[0] for h, _ in deduped], ["q", "T1", "T2"])
            self.assertEqual(deduped[1][1], "AC--")  # Matches C++ 4-coordinate tie-break!

            # 6. Codex §45 4 edge cases: duplicate_stem, current_file_busy (0 leftover files), whitespace_record, tie parity
            for extra_case in ("duplicate_stem", "current_file_busy", "whitespace_record"):
                eout = d / f"extra_{extra_case}"
                eout.mkdir()
                make_mmseqs_db(d / "q_h", ["qa first", "qa second"] if extra_case == "duplicate_stem" else ["qa", "qb"], 12)
                make_mmseqs_db(d / "res", [rs[0], "\n"] if extra_case == "whitespace_record" else rs, 5)
                if extra_case == "current_file_busy":
                    (eout / "qb.afa").mkdir()
                pe = subprocess.run(
                    [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(eout), "--mode", "dedup", "--verify-sha"],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(pe.returncode, 0, f"Extra case {extra_case} unexpectedly returned 0!")
                leftover = [p.name for p in eout.iterdir() if p.is_file()]
                self.assertEqual(leftover, [], f"Extra case {extra_case} left partial files: {leftover}")

            # 7. Subnormal/underflow E-value (e.g. 3.660E-315 on 1404-nt RNA) MUST succeed, while overflow (1E400) MUST fail!
            make_mmseqs_db(d / "q_h", ["qa", "qb"], 12)
            rs_sub = [
                "0\t1252\t1.000\t3.660E-315\t0\t3\t4\t0\t3\t4\t4M",
                "1\t1500\t1.000\t1.000E-400\t0\t3\t4\t0\t3\t4\t4M",
            ]
            make_mmseqs_db(d / "res", rs_sub, 5)
            p_sub = subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(d / "out_subnormal"), "--mode", "dedup"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(p_sub.stdout)["total_retained_rows"], 2)
            make_mmseqs_db(d / "res", ["0\t12\t1.000\t1.0E+400\t0\t3\t4\t0\t3\t4\t4M", rs[1]], 5)
            p_ovf = subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(d / "out_ovf"), "--mode", "dedup"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_ovf.returncode, 0)

            # 8. v3 global cross-query coalesced I/O & stage telemetry parity (--no-sort-io vs coalesced)
            make_mmseqs_db(d / "res", rs_sub, 5)
            p_raw = subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(d / "out_v3_raw"),
                 "--mode", "dedup", "--also-dna-afa", "--no-sort-io", "--hdr-gap-kb", "0", "--seq-gap-kb", "0", "--io-threads", "2"],
                capture_output=True, text=True, check=True,
            )
            p_coal = subprocess.run(
                [tools.fast_resdb2a3m_bin, "export", str(d / "q"), str(d / "t"), str(d / "res"), str(d / "out_v3_coal"),
                 "--mode", "dedup", "--also-dna-afa", "--hdr-gap-kb", "64", "--seq-gap-kb", "64", "--io-threads", "4"],
                capture_output=True, text=True, check=True,
            )
            j_coal = json.loads(p_coal.stdout)
            self.assertEqual(j_coal.get("exporter_version"), 3)
            self.assertIn("stage_s", j_coal)
            for k in ("parse", "hdr_io", "dedup", "seq_io_cigar", "write"):
                self.assertIn(k, j_coal["stage_s"])
            self.assertLessEqual(j_coal["hdr_pread_calls"], j_coal["global_unique_tkeys"])
            for fn in ("qa.a3m", "qa.afa", "qa.dna.afa", "qb.a3m", "qb.afa", "qb.dna.afa"):
                self.assertEqual((d / "out_v3_raw" / fn).read_bytes(), (d / "out_v3_coal" / fn).read_bytes())

            # 9. v3.1 extract-subdb for bit-exact result2profile acceleration
            sub_pref = d / "sub_tdb"
            p_subdb = subprocess.run(
                [tools.fast_resdb2a3m_bin, "extract-subdb", str(d / "t"), str(d / "res"), str(sub_pref),
                 "--io-threads", "2", "--gap-kb", "64", "--verify-sha"],
                capture_output=True, text=True, check=True,
            )
            jsub = json.loads(p_subdb.stdout)
            self.assertEqual(jsub["subcmd"], "extract-subdb")
            self.assertEqual(jsub["unique_tkeys"], 2)
            self.assertEqual((d / "sub_tdb.dbtype").read_bytes(), (d / "t.dbtype").read_bytes())
            idx_lines = (d / "sub_tdb.index").read_text().splitlines()
            self.assertEqual([int(ln.split("\t")[0]) for ln in idx_lines], [0, 1])
            sub_raw = sub_pref.read_bytes()
            t_raw = (d / "t").read_bytes()
            t_idx = {int(c[0]): (int(c[1]), int(c[2])) for ln in (d / "t.index").read_text().splitlines() for c in [ln.split("\t")]}
            for ln in idx_lines:
                tk, off, ln_b = map(int, ln.split("\t"))
                to, tl = t_idx[tk]
                self.assertEqual(sub_raw[off : off + ln_b], t_raw[to : to + tl])

    def test_s48_protenix_entry_mask_contract_and_strict_plddt(self):
        import json, subprocess, sys
        import numpy as np

        bench_py = Path(__file__).resolve().parents[1] / "benchmarks" / "nextgen" / "bench_protenix_3d_msa.py"
        if not bench_py.exists():
            self.skipTest("bench_protenix_3d_msa.py not found")
        src = bench_py.read_text()
        # Verify fallback confidence source pred.plddt.mean is completely removed from executable code (Codex §47 gate)
        code_lines = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("pred.plddt.mean", code_lines)
        self.assertIn("summary_confidence.plddt", code_lines)
        self.assertIn("eval_mask=entry[\"eval_mask\"]", code_lines)
        self.assertIn("save_coords_path=entry[\"save_coords_path\"]", code_lines)

        # Dry-run actual CLI entry with missing-residue obs_mask + duplicate collision rejection
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ref = np.zeros((4, 3), dtype=np.float64)
            np.save(d / "ref.npy", ref)
            rmap = {"full_entity_seq": "ACGUAC", "obs_mask": [True, False, True, True, False, True]}
            (d / "rmap.json").write_text(json.dumps(rmap))
            a3m = d / "a.a3m"
            a3m.write_text(">q\nACGUAC\n>h1\nACGUAC\n")
            man_ok = [{"pdb": "t1", "residue_map_path": str(d / "rmap.json"), "c1_npy": str(d / "ref.npy"), "arms": {"query_only": None, "fast": str(a3m)}}]
            (d / "man_ok.json").write_text(json.dumps(man_ok))
            # Use protenix env python if torch or ml_collections is absent in current interpreter
            py_exe = sys.executable
            try:
                import torch  # noqa: F401
                import ml_collections  # noqa: F401
            except ImportError:
                cands = [
                    Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/gx/envs/protenix/bin/python"),
                    Path("/opt/conda/envs/protenix/bin/python"),
                ]
                found = next((str(c) for c in cands if c.exists()), "")
                if not found:
                    self.skipTest("protenix env not available for CLI dry-run")
                py_exe = found
            p_ok = subprocess.run(
                [py_exe, str(bench_py), "--manifest", str(d / "man_ok.json"), "--out-json", str(d / "out.json"), "--seeds", "42,101", "--dry-run"],
                capture_output=True, text=True,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertIn("4 unique (target, arm, seed) jobs, 0 path collisions", p_ok.stdout)

            # Bad mask sum (!= len(ref_c1)) MUST fail non-zero
            (d / "rmap_bad.json").write_text(json.dumps({"full_entity_seq": "ACGUAC", "obs_mask": [True, True, True, False, False, False]}))
            man_bad = [{"pdb": "t1", "residue_map_path": str(d / "rmap_bad.json"), "c1_npy": str(d / "ref.npy"), "arms": {"query_only": None}}]
            (d / "man_bad.json").write_text(json.dumps(man_bad))
            p_bad = subprocess.run(
                [py_exe, str(bench_py), "--manifest", str(d / "man_bad.json"), "--out-json", str(d / "out_bad.json"), "--dry-run"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_bad.returncode, 0)

            # Duplicate target/arm/seed coord path collision MUST fail non-zero
            man_dup = [man_ok[0], man_ok[0]]
            (d / "man_dup.json").write_text(json.dumps(man_dup))
            p_dup = subprocess.run(
                [py_exe, str(bench_py), "--manifest", str(d / "man_dup.json"), "--out-json", str(d / "out_dup.json"), "--dry-run"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_dup.returncode, 0)
            self.assertIn("collision", p_dup.stderr.lower())


if __name__ == "__main__":
    unittest.main()
