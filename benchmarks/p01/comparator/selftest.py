#!/usr/bin/python3
"""Subprocess tests. Every mutation is re-sealed to exercise the semantic checks."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "work_codex1"
WORK.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(obj):
    return json.dumps(obj, sort_keys=True) + "\n"


def fixture(p, case, empty=False, target="R"):
    p.mkdir()
    ev = dict(version=1, query="Q", seed=42, threads={"cpu": 1}, assets={}, plan=[], done={})
    runner = dict(schema_version=1, target=target, tier="SELFTEST", mode="A1", cpus="0", complete=True,
                  timing=dict(exit_code=0, wall_s=1.25), argv=["test", str(p)], outputs={})
    (p/"DONE.ok").write_text("unit wall_s=1.250000\n")

    def stage(sid, files, **kw):
        item = dict(id=sid, stage=sid, round=0, model="CM1", source="db1", roles=sorted(files), **kw)
        ev["plan"].append(item)
        if case == "missing_last_shard" and sid == "end":
            return
        done = ev["done"][sid] = dict(exit_code=0, timed_out=False, files={})
        for role, text in files.items():
            f = p/(sid+"."+role)
            f.write_text(text)
            done["files"][role] = dict(path=f.name, sha256=sha(f))

    def origin(role, n=1, name="X.1", start=9, stop=4, src="db1", internal="seq12"):
        return f"{role}\t{n}\t{src}\t{internal}\t{name}\t{start}\t{stop}\t{'-' if start > stop else '+'}\n"

    val = "0.24999" if case == "threshold_flip" else "0.25"
    trace = dict(id="j=9", operator=">=", threshold="0.25", value=val, passed=(val == "0.25"))
    trace["pass"] = "CYK"
    stage("gate", {"trace": dump(trace)})
    if target == "R":
        (p/"query.fa").write_text(">Q\nACGT\n")
        inputs = dict(query=dict(path="query.fa", sha256=sha(p/"query.fa")), cpu=1, fast=1)
        for k in ("db0", "db1", "db2", "db0to1", "db0to2"):
            inputs[k] = k
            ev["assets"][k] = hashlib.sha256(k.encode()).hexdigest()
        ev["assets"]["query"] = inputs["query"]["sha256"]
        out = p
        names = ["query.afa"]
        (p/"rmsa.stdout").write_text("==== test ====\nqcmsearch -o cmsearch0.1.out --cpu 1 x db1\n"
                                     "qcmsearch -A cmsearch.1.a2m --cpu 1 x merged\n"
                                     "output cmsearch.1.afa (Nf>=129) as final MSA\n")
        final = ">query\nACGT\n>X.1 description\nA-GT\n"
        if case == "gap":
            final = final.replace("A-GT", "AG-T")
        if case == "header":
            final = final.replace("description", "extra")
        (p/"query.afa").write_text(final)
        stage("early", dict(blast="X.1\t9\t4\t0.1\t32\t4\t1\n", tblout="# [ok]\n", origins=origin("blast")))
        n = 0 if empty or case == "false_empty" else 1 if case == "lost_duplicate" else 2
        start, stop, strand = (4, 9, "+") if case == "reversed_endpoints" else (9, 4, "-")
        src = "db2" if case == "same_id_wrong_source" else "db1"
        output = "Query: CM1\nAccession: RF1\nHit scores:\n"
        origins, tab = "", ""
        for i in range(1, n+1):
            inc = "?" if case == "inclusion" else "!"
            output += f" ({i}) {inc} 1e-3 22.9 0.2 X.1 {start} {stop} {strand} cm no 0.55 -\n"
            origins += origin("report", i, start=start, stop=stop, src=src)
            if inc == "!":
                tab += f"X.1\t{start}\t{stop}\n"
                origins += origin("consumed", i, start=start, stop=stop, src=src)
        output += f"Total CM hits reported: {n}\n//\n[ok]\n"
        if case == "lost_footer":
            output = output.replace("[ok]", "")
        stage("full", dict(report=output, origins=origins, consumed=tab), call="cmsearch0.1.out")
        stage("selection", dict(retrieved=">X.1\nACGTAC\n", representatives=">X.1\nACGTAC\n",
                                nf="129.0\n", decision=dump(dict(branch="early", stop=case != "nf_branch")),
                                origins=origin("retrieved")+origin("representatives")))
        a2m = ">X.1\nACgGT\n"
        if case == "insertion":
            a2m = a2m.replace("g", "t")
        ar = ("Query: CM1\nAccession: RF1\nHit scores:\n"
              " (1) ! 1e-3 22.9 0.2 X.1 9 4 - cm no 0.55 -\nTotal CM hits reported: 1\n//\n[ok]\n")
        stage("realign", dict(a2m=a2m, alignment_report=ar,
                              origins=origin("a2m")+origin("alignment_report")), call="cmsearch.1.a2m")
        stage("end", dict(final=final, origins=origin("final", name="query", start=1, stop=4,
                                                     src="query", internal="Q")+origin("final", 2)))
    else:
        inputs = dict(n_models=1, parallel=1, jobs=1, poll_s=0.02)
        for k in ("cm_lib", "fasta"):
            ev["assets"][k] = hashlib.sha256(k.encode()).hexdigest()
            inputs[k] = dict(sha256=ev["assets"][k], path=k)
        ev["scanned_models"] = 1
        names = ["candidates.tsv", "refined_hits.tsv", "hits.tbl", "summary.json"]
        out = p/"igpu_out"
        (out/"stream").mkdir(parents=True)
        (out/"refined_parts").mkdir()
        (out/"stream/DONE").write_text("models\t1\n")
        for name in names[:2]:
            (out/name).write_text("#target_name\tcm_name\tcm_acc\tseq_from\tseq_to\tstrand\tscore\tevalue\n")
        (out/"hits.tbl").write_text("# [ok]\n")
        (out/"summary.json").write_text(dump(dict(wall_s=1, scan_process_s=1, refinement_tail_s=0,
            candidates=0, refined_hits=0, model_files=0, scan_command=["scan", "cm_lib", "fasta", "--hits-out", "candidates.tsv", "--hits-stream", "stream"], tblout="hits.tbl",
            timeline={"started": {}, "finished": {}})))
        if case == "i_missing_done":
            (out/"stream/DONE").unlink()
    runner["inputs"] = inputs
    for name in names:
        f = out/name
        runner["outputs"][name] = dict(path=str(f), bytes=f.stat().st_size, sha256=sha(f))
    (p/"run_manifest.json").write_text(dump(runner))
    ev["manifest_sha256"] = sha(p/"run_manifest.json")
    (p/"evidence.json").write_text(dump(ev))
    (p/"evidence.ok").write_text(sha(p/"evidence.json")+"\n")


def tests():
    cases = {"positive": 0, "double_empty": 0, "same_id_wrong_source": 1, "lost_duplicate": 1,
             "reversed_endpoints": 1, "threshold_flip": 1, "missing_last_shard": 2, "false_empty": 1,
             "nf_branch": 1, "lost_footer": 2, "inclusion": 1, "gap": 1, "insertion": 1, "header": 0,
             "i_empty": 0, "i_missing_done": 2}
    for case, expected in cases.items():
        with tempfile.TemporaryDirectory(dir=WORK) as work:
            d = Path(work)
            for side in ("A", "B"):
                fixture(d/side, case if side == "B" else "", case == "double_empty",
                        "I" if case.startswith("i_") else "R")
            result = subprocess.run([sys.executable, "-I", "-B", HERE/"compare_p01.py", d/"A", d/"B", "--out", d/"out"],
                                    capture_output=True, text=True)
            if result.returncode != expected:
                raise RuntimeError((case, expected, result.returncode, result.stdout, result.stderr))
            data = json.loads((d/"out/result.json").read_text())
            if expected:
                first = json.loads((d/"out/first_difference.json").read_text())
                group = first["group"]
            else:
                group = "-"
                assert data["status"] == "PASS"
                if case == "double_empty":
                    assert any(k.endswith("/report") and data["groups"][k]["recall"] == "N/A"
                               for k in data["double_empty"])
                if case == "header":
                    assert data["headers_changed"]
            print(f"{case}\t{result.returncode}\t{data['status']}\t{group}")


if __name__ == "__main__":
    tests()
