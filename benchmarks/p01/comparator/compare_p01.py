#!/usr/bin/python3
"""Independent, read-only P01 decoder. No imports from the runner or engines."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

HEADER = "#target_name\tcm_name\tcm_acc\tseq_from\tseq_to\tstrand\tscore\tevalue"
I_OUTPUT = {"hits.tbl", "refined_hits.tsv", "candidates.tsv", "summary.json"}
HEX = re.compile("[0-9a-f]{64}")


class Invalid(ValueError):
    pass


def require(ok, *detail):
    if not ok:
        raise Invalid(" ".join(map(str, detail)))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pairs(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def reject_constant(value):
    raise Invalid("invalid JSON number " + value)


def decode(line):
    return json.loads(line, object_pairs_hook=pairs, parse_constant=reject_constant)


def load(path):
    return decode(path.read_text(encoding="utf-8"))


def key(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def num(x):
    n = Decimal(str(x))
    require(n.is_finite(), "non-finite number", x)
    return n


def coord(a, b, strand):
    a, b = int(a), int(b)
    require(a > 0 and b > 0 and strand in ("+", "-") and
            (a == b or (a < b) == (strand == "+")), "invalid directed coordinates", a, b, strand)
    return a, b


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as inp:
        for line in inp:
            yield line.rstrip("\r\n")


def fasta(path, empty=False):
    rows = []
    header, seq = None, []
    for line in lines(path):
        if not line.strip():
            continue
        if line.startswith(">"):
            if header is not None:
                require(header.strip() and seq, path, "empty FASTA record")
                rows.append((header, "".join(seq)))
            header, seq = line[1:], []
        else:
            require(header is not None and re.fullmatch(r"[A-Za-z.*~-]+", line), path, "bad FASTA line", line[:80])
            seq.append(line)
    if header is not None:
        require(header.strip() and seq, path, "empty last FASTA record")
        rows.append((header, "".join(seq)))
    require(rows or empty, path, "empty FASTA")
    return rows


def tsv(path):
    it = lines(path)
    require(next(it, None) == HEADER, path, "missing TSV header")
    for i, line in enumerate(it, 2):
        fields = line.split("\t")
        require(len(fields) == 8 and fields[0].strip() and fields[1], path, i, line)
        target, cm, acc, a, b, strand, score, e = fields
        a, b = coord(a, b, strand)
        require(num(e) >= 0, path, i, "negative E-value")
        yield target, cm, acc or "-", a, b, strand, num(score), num(e)


def tbl(path, combined=False):
    last = None
    for i, line in enumerate(lines(path), 1):
        if not line.strip():
            continue
        require(last != "# [ok]", path, "records after [ok]")
        last = line.strip()
        if line.startswith("#"):
            continue
        f = line.split(maxsplit=17)
        require(len(f) >= 17 and f[16] in ("!", "?"), path, i, line)
        if len(f) == 17:
            f.append("-")
        coord(f[7], f[8], f[9])
        require(min(int(f[5]), int(f[6])) > 0 and int(f[11]) >= 0 and
                0 <= num(f[12]) <= 1 and num(f[15]) >= 0, path, i, line)
        num(f[13]), num(f[14])
        yield tuple(f)
    require(combined or last == "# [ok]", path, "missing # [ok]")


def short_hit(f):
    return f[0], f[2], f[3], int(f[7]), int(f[8]), f[9], num(f[14]), num(f[15])


def serial(row):
    # Decimal equality for the internal cross-format check. Preserve printed precision across runs.
    return [str(x) if isinstance(x, Decimal) else x for x in row]


def report(path):
    """The human-readable Infernal 1.1.3 (-o) report, including '?'."""
    rows, query, acc, start, sections, in_scores, ended = [], None, "-", 0, 0, False, False
    declared = None
    for i, line in enumerate(lines(path), 1):
        s = line.strip()
        if not s:
            continue
        require(not ended, path, "data after [ok]")
        if s.startswith("Query:"):
            require(query is None, path, "unclosed query")
            query, acc, start, declared = s.split()[1], "-", len(rows), None
        elif s.startswith("Accession:"):
            acc = s.split()[1]
        elif s == "Hit scores:":
            require(query and not in_scores, path, "orphan hit section")
            in_scores = True
        elif s.startswith("(") and in_scores:
            f = s.split(maxsplit=12)
            require(len(f) >= 12 and f[0] == "(%d)" % (len(rows)-start+1)
                    and f[1] in ("!", "?"), path, i, line)
            a, b = coord(f[6], f[7], f[8])
            require(num(f[2]) >= 0 and 0 <= num(f[11]) <= 1, path, i, line)
            num(f[3]), num(f[4])
            rows.append((query, acc, f[5], a, b, f[8], f[1], f[3], f[2], f[4], *f[9:12]))
        elif re.match(r"Total (CM|HMM) hits reported:", s):
            declared = int(s.split(":", 1)[1].split()[0])
        elif s == "//":
            require(query and in_scores and declared == len(rows)-start,
                    path, "missing or inconsistent hit count", query, declared, len(rows)-start)
            sections += 1
            query, in_scores = None, False
        elif s == "[ok]":
            ended = True
    require(ended and sections and query is None, path, "incomplete Infernal report")
    return rows


def same_bag(a, b, what):
    if a != b:
        raise Invalid(f"{what} inconsistent, first missing {next(iter(a-b), None)!r}, extra {next(iter(b-a), None)!r}")


def native_part(part, stream, expected, inputs, regions):
    # Upstream emits a non-standard Infinity for candidate_cutoff only.
    manifest = json.loads((part / "manifest.json").read_text(), object_pairs_hook=pairs)
    settings = manifest["settings"]
    require(manifest["inputs"]["hits"]["sha256"] == digest(stream), part, "wrong stream digest")
    if inputs:
        for role in ("fasta", "cm_lib"):
            require(manifest["inputs"][role]["sha256"] == inputs[role]["sha256"], part, role, "changed")
        require(settings["n_models"] == inputs["n_models"], part, "wrong model multiplicity")
    require(manifest["z_mb"] == 2 * manifest["original_residues"] * settings["n_models"] / 1e6, part, "Z")
    models = sorted(part.glob("cm_*"))
    require(models and len(models) == len(manifest["models"]), part, "missing model")
    projected, tasks, count = Counter(), 0, 0
    for d, info in zip(models, manifest["models"]):
        require(load(d / "result.json") == info, d, "invalid model result")
        mapping = load(d / "regions.json")
        require(len(mapping) == info["regions"], d, "bad region count")
        for target, strand, lo, hi in mapping.values():
            require(1 <= lo <= hi and strand in ("+", "-"), d, target, "invalid region")
            regions.append([stream.stem, info["cm"], info["accession"], info["W"], target, strand, lo, hi])
        count += info["candidates"]
        chunks = info.get("chunks", [])
        require(bool(chunks) == bool(settings["region_chunk_nt"]), d, "unexpected chunk mode")
        require({c.name for c in d.glob("chunk_*")} == {f"chunk_{i:04d}" for i in range(len(chunks))},
                d, "missing/extra chunk")
        raw = Counter(tbl(d / "refined.tbl", bool(chunks)))
        tasks += len(chunks) or 1
        if chunks:
            union, region_ids = Counter(), []
            for i, chunk in enumerate(chunks):
                c = d / f"chunk_{i:04d}"
                require(chunk["chunk"] == i and load(c / "result.json") == chunk, c, "bad chunk metadata")
                region_ids.extend(chunk["region_ids"])
                piece = Counter(tbl(c / "refined.tbl"))
                require(piece.total() == chunk["reported_hits"] and all(f[0] in chunk["region_ids"] for f in piece),
                        c, "wrong chunk hits")
                union.update(piece)
            same_bag(Counter(mapping.keys()), Counter(region_ids), d)
            same_bag(union, raw, d)
        require(raw.total() == info["reported_hits"], d, "model hit count")
        for f, multiplicity in raw.items():
            target, strand, lo, hi = mapping[f[0]]
            a, b = int(f[7]), int(f[8])
            require(1 <= lo <= hi and f[9] == "+" and b <= hi-lo+1 and strand in ("+", "-"), d, f)
            x, y = (lo+a-1, lo+b-1) if strand == "+" else (hi-a+1, hi-b+1)
            projected[(target, *f[1:7], str(x), str(y), strand, *f[10:])] += multiplicity
    require(count == expected and tasks == manifest["search_tasks"] and projected.total() == manifest["reported_hits"],
            part, "task/candidate/hit counts")
    same_bag(Counter(short_hit(f) for f in projected.elements()), Counter(tsv(part/"refined_hits.tsv")), part)
    return projected


def local(base, rel):
    p = base / rel
    require(not Path(rel).is_absolute() and p.resolve().is_relative_to(base) and p.is_file(),
            base, "missing/unsafe file", rel)
    return p


def numbered(rows):
    return [(i, *r) for i, r in enumerate(rows)]


def alignment(path, empty=False, a2m=False):
    rows = fasta(path, empty)
    lengths = {len(re.sub("[a-z.]", "", seq) if a2m else seq) for _, seq in rows}
    require(len(lengths) <= 1 and 0 not in lengths, path, "inconsistent alignment widths")
    return [(i, name.split()[0], seq) for i, (name, seq) in enumerate(rows)]


class Run:
    def __init__(self, root, smoke=False, evidence=None):
        self.root = root.resolve(strict=True)
        self.smoke = smoke
        self.bags, self.files, self.headers, self.info = {}, {}, {}, {}
        self.skipped = []
        self.ev = Path(evidence).resolve() if evidence else self.root

    def put(self, level, group, rows):
        label = f"L{level}/{group}"
        require(label not in self.bags, label, "duplicate group")
        self.bags[label] = Counter(key(row) for row in rows)

    def note(self, group, path):
        self.files[group] = digest(path)
        if group.endswith((".afa", ".afa.gz", ".a2m")):
            headers = [s for s in lines(path) if s.startswith(">")]
            self.headers[group] = hashlib.sha256(key(headers).encode()).hexdigest()

    def read(self):
        root = self.root
        self.manifest = {}
        if (root/"run_manifest.json").exists():
            m = self.manifest = load(root/"run_manifest.json")
            self.target = m["target"]
            require(self.target in ("I", "R") and m["schema_version"] == 1 and m["complete"] is True
                    and m["timing"]["exit_code"] == 0 and not m["timing"].get("timed_out")
                    and m["argv"] and m["tier"] and num(m["timing"]["wall_s"]) >= 0, root, "runner failed")
            done = (root/"DONE.ok").read_text().strip()
            require(done.endswith(f"wall_s={m['timing']['wall_s']:.6f}"), root, "incomplete DONE.ok")
            is_i = self.target == "I"
            data = root/"igpu_out" if is_i else root
            needed = I_OUTPUT if is_i else {p.name for p in root.glob("query.*") if p.name != "query.fa"} | {"query.afa"}
            require(needed <= m["outputs"].keys(), root, "incomplete output inventory", needed-m["outputs"].keys())
            for name, rec in m["outputs"].items():
                f = local(data, name)
                require(f.name == Path(rec["path"]).name and f.stat().st_size == rec["bytes"]
                        and digest(f) == rec["sha256"], f, "size/digest mismatch")
                self.note(name, f)
            inputs = m["inputs"]
            roles = ["fasta", "cm_lib"] if is_i else ["query"]
            for role in roles:
                require(HEX.fullmatch(inputs[role]["sha256"]), role, "invalid input digest")
            if not is_i:
                require(digest(root/"query.fa") == inputs["query"]["sha256"], root, "query digest")
            params = ["parallel", "jobs", "poll_s", "n_models"] if is_i else ["cpu", "fast", "db0", "db1", "db2", "db0to1", "db0to2"]
            contract = {k: inputs[k] for k in params}
            contract.update({r: inputs[r]["sha256"] for r in roles})
            self.put(0, "runner", [[self.target, m["tier"], m["cpus"], contract, sorted(m["outputs"])]])
            self.info.update(mode=m["mode"], tier=m["tier"])
        else:
            require(self.smoke and (root/"summary.json").is_file(), root, "missing run_manifest.json")
            self.target, data = "I", root
            self.skipped.append("runner manifest + DONE.ok")
        self.info["target"] = self.target
        if self.target == "I":
            self.read_i(data)
        else:
            self.read_r(data)
        if self.smoke:
            self.skipped.append("strict evidence, source mapping and Level 1")
        else:
            self.evidence()
        return self

    def read_i(self, p):
        summary = load(p/"summary.json")
        for name in I_OUTPUT:
            self.note(name, p/name)
        for t in ("wall_s", "scan_process_s", "refinement_tail_s"):
            require(num(summary[t]) >= 0, p, t)
        require(summary["scan_command"] and Path(summary["tblout"]).name == "hits.tbl", p, "scanner argv")
        models = int(re.fullmatch(r"models\s+([1-9]\d*)", (p/"stream/DONE").read_text().strip())[1])
        streams = sorted((p/"stream").glob("*.tsv"))
        names = {f.stem for f in streams}
        ordinals = [int(f.stem.split("_", 1)[0]) for f in streams]
        require(len(names) == summary["model_files"] == len(set(ordinals)) and all(1 <= n <= models for n in ordinals)
                and names == set(summary["timeline"]["started"]) == set(summary["timeline"]["finished"])
                and names == {d.name for d in (p/"refined_parts").iterdir() if d.is_dir()}
                and not list((p/"stream").glob("*.tmp*")), p, "stream/timeline/parts incomplete")
        cand = list(tsv(p/"candidates.tsv"))
        ref = list(tsv(p/"refined_hits.tsv"))
        hits = list(tbl(p/"hits.tbl"))
        require(len(cand) == summary["candidates"] and len(ref) == summary["refined_hits"], p, "summary counts")
        all_cand, raw, regions = Counter(), Counter(), []
        for stream in streams:
            rows = list(tsv(stream))
            require(rows and 0 <= summary["timeline"]["started"][stream.stem] <= summary["timeline"]["finished"][stream.stem],
                    stream, "empty or unfinished")
            all_cand.update(rows)
            raw.update(native_part(p/"refined_parts"/stream.stem, stream, len(rows), self.manifest.get("inputs"), regions))
        same_bag(Counter(cand), all_cand, "candidates vs stream")
        same_bag(Counter(hits), raw, "hits.tbl vs raw chunks")
        same_bag(Counter(ref), Counter(map(short_hit, hits)), "refined vs hits.tbl")
        cmd = list(summary["scan_command"])
        require(len(cmd) >= 3, p, "missing scanner command")
        if self.manifest:
            for idx, role in enumerate(("cm_lib", "fasta"), 1):
                require(cmd[idx] == self.manifest["inputs"][role]["path"], p, "scan input", role)
        for flag, out_name in (("--hits-out", "candidates.tsv"), ("--hits-stream", "stream")):
            idx = cmd.index(flag)+1
            require(Path(cmd[idx]).name == out_name, p, flag, "bad output path")
            cmd[idx] = out_name
        self.put(0, "models", [[models, sorted(names), cmd[3:]]])
        self.put(2, "refined", map(serial, ref))
        self.put(2, "all", hits)
        self.put(2, "bang", (f for f in hits if f[16] == "!"))
        self.put(3, "regions", regions)
        self.put(4, "candidates", map(serial, cand))
        self.put(4, "hits.tbl", hits)
        self.info.update(scanned_models=models, streams=len(names), candidates=len(cand), hits=len(hits))

    def read_r(self, p):
        query = fasta(p/"query.fa")
        final = alignment(p/"query.afa")
        require(len(query) == 1 and final[0][1] == "query" and
                final[0][2].replace("-", "").upper().replace("U", "T") == query[0][1].upper().replace("U", "T"),
                p, "query mismatch")
        self.put(4, "query.afa", final)
        stages, branches, calls = [], [], []
        for line in lines(p/"rmsa.stdout"):
            if line.startswith("==== "):
                stages.append(line.strip())
            if line.startswith("output ") and "as final MSA" in line:
                s = line.split()
                s[1] = Path(s[1]).name
                branches.append(s)
            if "qcmsearch " in line or "qnhmmer " in line:
                command = line.split("|", 1)[0].split()
                if "-A" in command or "-o" in command:
                    calls.append([Path(s).name if "/" in s else s for s in command])
        require(stages and branches and branches[-1][-1] == "MSA", p, "missing R stages or decision")
        self.put(0, "stage_log", numbered([(s,) for s in stages]))
        self.put(0, "search_calls", numbered(calls))
        self.put(3, "branch_log", numbered(branches))
        self.calls = calls
        for path in sorted(p.glob("query.*.afa.gz")):
            self.put(3, path.name, alignment(path))
        for path in sorted(p.glob("query.db*.gz")):
            self.put(3, path.name, numbered(fasta(path, empty=True)))
        contact = p/"query.contact.txt"
        if contact.exists():
            ranks = []
            for row in lines(contact):
                f = row.split()
                require(len(f) == 4 and num(f[1]) >= 0 and int(f[2]) >= 0, contact, row)
                num(f[3])
                ranks.append((Path(f[0]).name, *f[1:]))
            require(ranks and ranks[0][0] == branches[-1][1], p, "PLMC selection")
            self.put(3, "plmc", numbered(ranks))
        self.info.update(stages=len(stages), calls=len(calls), decisions=branches, final_rows=len(final))


    def evidence(self):
        base = self.ev
        path = local(base, "evidence.json")
        require(local(base, "evidence.ok").read_text().strip() == digest(path), base, "unsealed evidence")
        ev = load(path)
        require(ev["version"] == 1 and ev["manifest_sha256"] == digest(self.root/"run_manifest.json"),
                path, "wrong runner manifest")
        asset_keys = ({"fasta", "cm_lib"} if self.target == "I" else
                      {"query", "db0", "db1", "db2", "db0to1", "db0to2"})
        require(asset_keys <= ev["assets"].keys() and all(HEX.fullmatch(x) for x in ev["assets"].values()),
                path, "missing asset digest")
        for k in asset_keys:
            rec = self.manifest["inputs"][k]
            if isinstance(rec, dict):
                require(ev["assets"][k] == rec["sha256"], path, k, "inconsistent digest")
        require(ev["query"] and ev["seed"] is not None and ev["threads"] and ev["plan"], path, "incomplete contract")
        argv = [x.replace(str(self.root), "$RUN") for x in self.manifest["argv"]]
        if self.target == "R":
            argv = ["rMSA.pl" if s.endswith("/rMSA.pl") else s for s in argv]
        self.put(0, "settings", [[ev["query"], ev["seed"], ev["threads"], ev["assets"], argv]])
        ids = [s["id"] for s in ev["plan"]]
        require(len(ids) == len(set(ids)) and set(ids) == set(ev["done"]), path, "missing or extra shard")
        self.put(0, "plan", enumerate(ev["plan"]))
        roles_seen, captured = Counter(), Counter()
        for item in ev["plan"]:
            sid, roles = item["id"], item["roles"]
            label = key([ev["query"], item["stage"], item["round"], item["source"], item["model"], sid])
            require(sid and item["stage"] and item["source"] and item["model"] and roles and
                    len(set(roles)) == len(roles), path, "bad plan", item)
            entry = ev["done"][sid]
            require(entry["exit_code"] == 0 and entry["timed_out"] is False and
                    set(roles) == set(entry["files"]), path, sid, "incomplete stage")
            files = {}
            for name in roles:
                rec = entry["files"][name]
                f = local(base, rec["path"])
                require(digest(f) == rec["sha256"], f, "evidence digest mismatch")
                files[name] = f
                self.note(label + "/" + name, f)
            roles_seen.update(roles)
            for name in ("report", "a2m", "no_alignment"):
                if name in roles:
                    captured[("report" if name == "report" else "a2m", item["call"])] += 1
            self.stage(label, files, item)
        require(roles_seen["trace"], path, "missing gate trace")
        if self.target == "I":
            require(ev["scanned_models"] == self.info["scanned_models"], path, "model count")
        else:
            require(roles_seen["blast"] and roles_seen["tblout"], path, "missing BLAST or cmscan")
            expected = Counter()
            for c in self.calls:
                mode = "-A" if "-A" in c else "-o"
                expected[("a2m" if mode == "-A" else "report", c[c.index(mode)+1])] += 1
            # Additional reports from -A pipelines are collected as 'alignment_report'.
            same_bag(expected, captured, "search captures")
            require(roles_seen["final"] == 1 and roles_seen["nf"] and roles_seen["decision"] and
                    roles_seen["retrieved"] and roles_seen["representatives"], path, "missing R provenance")

    def stage(self, label, files, item):
        def put(level, role, rows):
            self.put(level, label + "/" + role, rows)

        origins = {}
        if "origins" in files:
            for line in lines(files["origins"]):
                role, idx, source, internal, acc, left, right, strand = line.split("\t")
                k = (role, int(idx))
                require(k not in origins and source and internal and acc, label, "invalid origin", k)
                a, b = coord(left, right, strand)
                origins[k] = (source, internal, acc, a, b, strand)

        def bind(role, rows, projection=None):
            out = []
            for n, row in enumerate(rows, 1):
                origin = origins.pop((role, n))
                if projection:
                    require(projection(row) == origin[2:], label, role, n, "origin mismatch")
                out.append((origin, *row))
            return out

        parsed = []
        if "a2m" in files or "no_alignment" in files:
            if item["call"] != "nhmmer.a2m":
                require("alignment_report" in files, label, "missing -A report")
        for role, f in files.items():
            if role == "origins":
                continue
            if role == "trace":
                rows = []
                for line in lines(f):
                    x = decode(line)
                    require(x["id"] and x["pass"] and x["operator"] in (">=", ">", "<", "<="), f, line)
                    v, t = num(x["value"]), num(x["threshold"])
                    test = {">=": v >= t, ">": v > t, "<": v < t, "<=": v <= t}
                    require(test[x["operator"]] is x["passed"], f, "inconsistent gate", line)
                    rows.append(x)
                require(rows, f, "empty trace")
                put(1, role, rows)
            elif role in ("report", "alignment_report"):
                rows = bind(role, report(f), lambda r: r[2:6])
                put(2, role, rows)
                included = [r for r in rows if r[7] == "!"]
                put(2, role + ".bang", included)
                if role == "report":
                    require("consumed" in files, label, "missing downstream table")
                    parsed = included
            elif role == "tblout":
                rows = bind(role, tbl(f))
                require(all(r[0][3:] == (int(r[8]), int(r[9]), r[10]) for r in rows), label, "tblout origin coordinates")
                put(2, role, rows)
                put(2, role + ".bang", (r for r in rows if r[17] == "!"))
            elif role in ("blast", "consumed", "rfam_map"):
                data = []
                for line in lines(f):
                    fields = line.split("\t")
                    require(len(fields) == (7 if role == "blast" else 3), f, "wrong columns", line)
                    a, b = int(fields[1]), int(fields[2])
                    require(a > 0 and b > 0 and fields[0], f, line)
                    if role == "blast":
                        require(num(fields[3]) >= 0 and int(fields[5]) >= 0, f, line)
                        num(fields[4])
                    data.append((fields[0], a, b, *fields[3:]))
                rows = bind(role, data)
                require(all(r[0][2:5] == r[1:4] for r in rows), label, role, "origin mismatch")
                put(2, role, rows)
                put(3, role + ".ordered", numbered(rows))
                if role == "consumed":
                    consumed = rows
            elif role in ("retrieved", "representatives"):
                put(3, role, numbered(bind(role, fasta(f, empty=True))))
            elif role == "nf":
                value = f.read_text().strip()
                require(num(value) >= 0 and "decision" in files, f, "missing Nf decision")
                put(3, role, [[value]])
            elif role == "decision":
                event = load(f)
                require(event["branch"] and isinstance(event["stop"], bool) and "nf" in files, f, "Nf branch")
                put(3, role, [event])
            elif role in ("a2m", "final"):
                rows = alignment(f, a2m=role == "a2m")
                if role == "final":
                    require(rows == alignment(self.root/"query.afa"), f, "wrong final AFA")
                put(4, role, bind(role, rows))
                self.note(label + "." + ("a2m" if role == "a2m" else "afa"), f)
            elif role == "no_alignment":
                require("no alignment saved" in f.read_text().lower() and "a2m" not in files, f, role)
                put(4, role, [])
            else:
                raise Invalid(f"{label} unknown role {role}")
        require(not origins, label, "extra origin records")
        if "alignment_report" in files:
            n = self.bags[f"L2/{label}/alignment_report.bang"].total()
            require("a2m" in files or "no_alignment" in files, label, "unpaired -A report")
            require(n == self.bags[f"L4/{label}/" + ("a2m" if "a2m" in files else "no_alignment")].total(),
                    label, "number of included hits vs A2M")
        if "report" in files:
            require([(r[0], *r[3:6]) for r in parsed] == consumed, label, "! projection vs consumed")


def difference(a, b):
    report = {"status": "PASS", "groups": {}, "double_empty": [], "first_difference": None}
    for label in sorted(a.bags.keys() | b.bags.keys()):
        x, y = a.bags.get(label, Counter()), b.bags.get(label, Counter())
        missing, extra = x-y, y-x
        absent = label not in a.bags or label not in b.bags
        n, m = x.total(), y.total()
        recall = ("N/A" if not m else "NO_REFERENCE") if not n else (n-missing.total())/n
        report["groups"][label] = dict(reference=n, candidate=m, missing=missing.total(),
                                       extra=extra.total(), recall=recall, absent=absent)
        if not n and not m and not absent:
            report["double_empty"].append(label)
        if (absent or missing or extra) and not report["first_difference"]:
            report["status"] = "DIFF"
            def example(delta):
                if delta:
                    k = next(iter(delta))
                    return {"record": decode(k), "reference": x[k], "candidate": y[k]}
            report["first_difference"] = dict(group=label, absent=absent, missing=example(missing),
                                               extra=example(extra))
    for name in ("files", "headers"):
        x, y = getattr(a, name), getattr(b, name)
        report[name + "_changed"] = {k: [x.get(k), y.get(k)] for k in sorted(x.keys() | y.keys())
                                      if x.get(k) != y.get(k)}
    return report


def save(path, record):
    temp = path.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ref-evidence", type=Path)
    parser.add_argument("--cand-evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke != (args.candidate is None):
        parser.error("use --smoke for a single run, otherwise supply a pair")
    roots = [x for x in (args.reference, args.candidate, args.ref_evidence, args.cand_evidence) if x]
    if any(args.out.resolve().is_relative_to(p.resolve()) for p in roots):
        parser.error("output cannot be inside a run or evidence directory")
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"inputs": [str(r.resolve()) for r in roots], "runs": []}
    side = "reference"
    try:
        a = Run(args.reference, args.smoke, args.ref_evidence).read()
        result["runs"].append(a.info)
        if args.smoke:
            result.update(status="FORMAT_ONLY", unavailable=a.skipped,
                          counts={k: v.total() for k, v in a.bags.items()}, files=a.files)
            code = 0
        else:
            side = "candidate"
            require(not args.reference.samefile(args.candidate), "require independent runs")
            b = Run(args.candidate, False, args.cand_evidence).read()
            result["runs"].append(b.info)
            result.update(difference(a, b))
            code = int(result["status"] != "PASS")
    except (OSError, ValueError, KeyError, IndexError, AttributeError, TypeError, InvalidOperation,
            OverflowError, EOFError) as exc:
        result.update(status="INVALID", first_difference={"group": "L0/integrity", "side": side,
                                                         "error": f"{type(exc).__name__}: {exc}"})
        code = 2
    if code:
        save(args.out/"first_difference.json", {"inputs": result["inputs"], **result["first_difference"]})
    save(args.out/"result.json", result)
    print(key({"status": result["status"], "result": str(args.out/"result.json"),
               "first_difference": result.get("first_difference")}))
    return code


if __name__ == "__main__":
    sys.exit(main())
