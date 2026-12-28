#!/usr/bin/env python3
"""Unit and smoke tests for ultra_rmsa unified orchestrator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ultra_rmsa.cli import build_parser
from ultra_rmsa.config import FastConfig, ToolPaths
from ultra_rmsa.fast_engine import _parse_cmalign_pfam_to_afa_a3m
from ultra_rmsa.utils import (
    a3m_to_afa_records,
    afa_to_a3m_records,
    norm_acc,
    parse_fasta,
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


if __name__ == "__main__":
    unittest.main()
