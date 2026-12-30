import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "rmsa-opt"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks/phase4_beat_riboseek3"))

import devf_3d_eval_harness as h3d
import panel_checks
import score_confirm_ret_blind as blind_scorer
import sharded_strand_balance as ssb


def _write_mmseqs_db(prefix: Path, items: dict[int, bytes], dbtype: int) -> None:
    dbtype_src = prefix.parent / f"_dt_{dbtype}"
    (prefix.parent / (dbtype_src.name + ".dbtype")).write_bytes(struct.pack("<I", dbtype))
    ssb.write_db_map(prefix, items, dbtype_src)


class TestPhase4Components(unittest.TestCase):
    def test_sharded_strand_balance_parity_and_roundtrip(self):
        # Verify odd/even strand parity preservation and exact roundtrip unshard_and_sort
        with tempfile.TemporaryDirectory(prefix="test_ssb_") as td:
            root = Path(td)
            q_db = root / "q_split"
            q_h = root / "q_split_h"
            p_db = root / "pref"
            # 3 queries -> 6 strands (0..5), uneven row counts & lengths
            q_records = {k: f"SEQ_{k}\n".encode() for k in range(6)}
            h_records = {k: f"{k // 2}\n".encode() for k in range(6)}
            p_records = {
                0: b"10\t90\t0\n11\t85\t0\n12\t80\t0\n13\t75\t0\n14\t70\t0\n15\t65\t0\n",
                1: b"20\t60\t0\n21\t55\t0\n",
                2: b"30\t95\t0\n31\t88\t0\n32\t82\t0\n33\t77\t0\n",
                3: b"",
                4: b"40\t99\t0\n41\t91\t0\n",
                5: b"50\t72\t0\n",
            }
            _write_mmseqs_db(q_db, q_records, dbtype=2)
            _write_mmseqs_db(q_h, h_records, dbtype=12)
            _write_mmseqs_db(p_db, p_records, dbtype=7)
            qlen = {0: 400, 1: 400, 2: 120, 3: 120, 4: 80, 5: 80}

            out_q = root / "sh_q"
            out_p = root / "sh_p"
            mapping = ssb.prepare_sharded_inputs(q_db, p_db, qlen, out_q, out_p, threads=4, batch_target_chunks=48)

            self.assertEqual(set(mapping.keys()), set(p_records.keys()))
            for orig_k, pairs in mapping.items():
                self.assertGreaterEqual(len(pairs), 1)
                for _, slot in pairs:
                    self.assertEqual(orig_k & 1, slot & 1, "strand parity violated!")

            # Simulate alignment output echoing sharded prefilter lines and verify exact unshard_and_sort
            raw_aln = root / "sh_raw"
            sh_p_data = ssb.load_db(out_p)
            aln_records = {}
            for slot, blob in sh_p_data.items():
                rows = []
                for ln in blob.splitlines():
                    tid, score, _ = ln.split(b"\t")
                    rows.append(b"%s\t%s\t0.9\t1e-5\t0\t50\t60\t0\t50\t60\n" % (tid, score))
                aln_records[slot] = b"".join(rows)
            _write_mmseqs_db(raw_aln, aln_records, dbtype=5)

            restored = root / "restored"
            ssb.unshard_and_sort(raw_aln, mapping, restored)
            res_data = ssb.load_db(restored)
            self.assertEqual(set(res_data.keys()), set(p_records.keys()))
            for k in p_records:
                exp_tids = [ln.split(b"\t")[0] for ln in p_records[k].splitlines()]
                got_tids = [ln.split(b"\t")[0] for ln in res_data[k].splitlines()]
                self.assertEqual(got_tids, exp_tids)

    def test_devf_harness_and_panel_checks_selftests(self):
        h3d.run_selftest()
        panel_checks.sanity()
        blind_scorer.selftest()

    def test_published_phase4_custodian_lock_and_metrics_consistency(self):
        data_dir = REPO_ROOT / "reports/data/phase4_s86_s97"
        lock_doc = json.loads((data_dir / "exec92_custodian_panel_lock.json").read_text())
        counts_pc = panel_checks.groups(lock_doc["panel"], lock_doc["lock"])
        counts_h3 = h3d.validate_custodian_panel(lock_doc["panel"], lock_doc["lock"])
        self.assertEqual(counts_pc, counts_h3)
        self.assertEqual(counts_pc, {"excluded": 1, "confirm_ret": 60, "dev_f": 9, "confirm_3d": 3})

        # Verify archived blind confirmation gate consistency (4/5 recall+worst pass, R25C fail)
        sc300 = json.loads((data_dir / "exec94_confirm_ret_score_cap300.json").read_text())
        self.assertTrue(sc300["gates"]["rec_point_ge_2pp"])
        self.assertTrue(sc300["gates"]["rec_lb95_gt_0"])
        self.assertTrue(sc300["gates"]["rec_loo_min_gt_0"])
        self.assertTrue(sc300["gates"]["worst_family_ge_m5pp"])
        self.assertFalse(sc300["gates"]["r25c_delta_lb95_ge_m1pp"])
        self.assertFalse(sc300["all_confirm_retrieval_gates_pass"])

        # Verify DEV-F dual implementation agreement
        dv = json.loads((data_dir / "exec95_devf_variance.json").read_text())
        self.assertTrue(dv["both_agree"])
        self.assertAlmostEqual(
            dv["agy_decomposition"]["primary_paired_sd"],
            dv["codex_pilot"]["primary_paired_sd"],
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
