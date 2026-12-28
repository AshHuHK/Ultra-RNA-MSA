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


if __name__ == "__main__":
    unittest.main()
