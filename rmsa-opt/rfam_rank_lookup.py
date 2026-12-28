#!/usr/bin/env python3
"""Read-only client for Codex's verified full-line GNU-sort ranked rfam_map index.
Never writes to the index directory; authenticates source identity, SHA-256, tool
digests, locale, posting digests, and rank monotonicity. Falls back cleanly to the
exact native GNU grep/sort/Perl pipeline inside --tmpdir on any mismatch or edge case."""
import argparse
import contextlib
import hashlib
import heapq
import io
import itertools
import json
import os
import re
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

TOOL_PATHS = ["/usr/bin/sort", "/usr/bin/perl", "/usr/bin/grep", "/usr/bin/gzip"]


class DirectFallback(Exception):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_identity(p: Path) -> list:
    st = p.stat()
    return [str(p.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def tool_versions() -> dict:
    return {tp: sha256_file(Path(tp)) for tp in TOOL_PATHS}


def reader_cmd(src: Path) -> list:
    return ["/usr/bin/gzip", "-dc", "--", str(src)] if src.name.endswith(".gz") else ["/usr/bin/cat", "--", str(src)]


def sorter_cmd(mode: int, tmpdir: str) -> list:
    k = {1: 4, 2: 6}[mode]
    return ["/usr/bin/sort", "--parallel=2", "-S", "768M", "-T", tmpdir, f"-gk{k},{k}"]


def perl_projection(mode: int) -> str:
    pats = {
        1: r"^(\S+)\s+\S+\s+\S+\s+\S+\s+(\d+)\s+(\d+)",
        2: r"^\S+\s+(\S+)\s+(\d+)\s+(\d+)",
    }
    adj = "$s++;$e++;" if mode == 1 else ""
    return f'if (/{pats[mode]}/) {{ my ($acc,$s,$e)=($1,$2,$3); {adj} print "$acc\\t$s\\t$e\\n"; }}'


def canonical_families(families: list) -> list:
    out = []
    for k in families:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", k):
            raise ValueError(f"invalid family token: {k!r}")
        if k not in out:
            out.append(k)
            if len(out) > 100:
                break
    return out


def run_pipe(cmds: list, consumer, env: dict, tmpdir: str, grep_idx: int = None):
    procs = []
    with contextlib.ExitStack() as stack:
        errors = []
        last = None
        try:
            for cmd in cmds:
                err = stack.enter_context(tempfile.TemporaryFile(dir=tmpdir))
                errors.append(err)
                p = sp.Popen(cmd, stdin=last, stdout=sp.PIPE, stderr=err, cwd=tmpdir, env=env)
                procs.append(p)
                if last is not None:
                    last.close()
                last = p.stdout
            val = consumer(last)
            for k, q in enumerate(procs):
                rc = q.wait()
                if rc != 0 and not (k == grep_idx and rc == 1):
                    errors[k].seek(0)
                    raise RuntimeError((q.args[0], rc, errors[k].read(1024).decode(errors="replace")))
            return val
        finally:
            if last is not None:
                last.close()
            for q in reversed(procs):
                if q.poll() is None:
                    q.kill()
                q.wait()


def native_lookup(src: Path, mode: int, fams: list, limit: int, tmpdir: str):
    env = dict(os.environ, LC_ALL="C.UTF-8", LANG="C.UTF-8", TMPDIR=tmpdir)
    counts = []
    popped = []
    f = fams[:]
    while f:
        regex = "|".join(f"({t})" for t in f)

        def consume(stream):
            data = []
            n = 0
            for row in stream:
                n += 1
                if n <= limit:
                    data.append(row)
            return n, b"".join(data)

        with tempfile.TemporaryDirectory(dir=tmpdir) as stmp:
            count, buf = run_pipe(
                [reader_cmd(src), ["/usr/bin/grep", "-P", "--", regex], sorter_cmd(mode, stmp),
                 ["/usr/bin/perl", "-ne", perl_projection(mode)]],
                consume, env=env, tmpdir=stmp, grep_idx=1,
            )
        counts.append(count)
        if count <= limit or len(f) == 1:
            return buf, f, counts, popped
        popped.append((count, f.pop()))
    return b"", [], counts, popped


def checked_posting(seg: bytes, limit: int):
    last = 0
    for line in itertools.islice(io.BytesIO(seg), limit):
        r, t = line.split(b"\t", 1)
        rank = int(r)
        if rank <= last or t.count(b"\t") != 2 or not t.endswith(b"\n"):
            raise DirectFallback("invalid posting format")
        yield rank, t
        last = rank


def fast_lookup(src: Path, mode: int, idx: Path, fams: list, limit: int):
    if len(fams) >= 100:
        raise DirectFallback("unsafe PCRE capture count >= 100")
    if not all(re.fullmatch(r"RF[0-9]{5}", x) for x in fams):
        raise DirectFallback("noncanonical family token")
    idx_json = idx / "index.json"
    ready = idx / "ready"
    postings = idx / "postings"
    if not (idx_json.is_file() and ready.is_file() and postings.is_file()):
        raise DirectFallback("index files missing")
    if sha256_file(idx_json) != ready.read_text().strip():
        raise DirectFallback("index ready digest mismatch")
    m = json.loads(idx_json.read_text())
    if m.get("schema") != 1 or m.get("mode") != mode or m.get("locale") != "C.UTF-8" or m.get("tools") != tool_versions():
        raise DirectFallback("index schema/mode/locale/tools mismatch")
    if m.get("cap", 0) < limit:
        raise DirectFallback("limit exceeds index cap")
    if m.get("source") != file_identity(src) or m.get("sha256") != sha256_file(src):
        raise DirectFallback("source file changed")
    fam = m["families"]
    if any(fam[x]["amb"] for x in fams if x in fam):
        raise DirectFallback("ambiguous multi-family row")

    n_of = lambda x: fam[x]["n"] if x in fam else 0
    total = sum(n_of(x) for x in fams)
    counts = [total] if fams else []
    popped = []
    f = fams[:]
    while total > limit and len(f) > 1:
        victim = f.pop()
        popped.append((total, victim))
        total -= n_of(victim)
        counts.append(total)

    readers = []
    with postings.open("rb") as fp:
        if os.fstat(fp.fileno()).st_size != m["size"]:
            raise DirectFallback("postings file size mismatch")
        for x in f:
            if not n_of(x):
                continue
            z = fam[x]
            if z["off"] < 0 or z["size"] < 1 or z["off"] + z["size"] > m["size"]:
                raise DirectFallback("posting offset out of bounds")
            fp.seek(z["off"])
            val = fp.read(z["size"])
            if hashlib.sha256(val).hexdigest() != z["digest"] or val.count(b"\n") != min(m["cap"], n_of(x)):
                raise DirectFallback("posting digest mismatch")
            readers.append(checked_posting(val, limit))

    rows = []
    last = 0
    for rank, row in itertools.islice(heapq.merge(*readers), limit):
        if not (last < rank <= m["rows"]):
            raise DirectFallback("non-unique or invalid rank")
        rows.append(row)
        last = rank
    if len(rows) != min(total, limit):
        raise DirectFallback("truncated index merge")
    return b"".join(rows), f, counts, popped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--mode", required=True, type=int, choices=(1, 2))
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--families", required=True)
    ap.add_argument("--limit", type=int, default=200000)
    ap.add_argument("--tmpdir", required=True, type=Path)
    ap.add_argument("--tab-out", required=True, type=Path)
    ap.add_argument("--fam-out", required=True, type=Path)
    ap.add_argument("--meta-out", type=Path, default=None)
    ap.add_argument("--dual-audit", action="store_true")
    a = ap.parse_args()

    t0 = time.monotonic()
    src = a.src.absolute()
    before = file_identity(src)
    fams = canonical_families([x for x in a.families.split(",") if x])
    reason = None
    try:
        tab, kept, counts, popped = fast_lookup(src, a.mode, a.index, fams, a.limit)
        backend = "index"
    except (DirectFallback, ValueError, TypeError, OSError, KeyError) as exc:
        reason = str(exc)
        tab, kept, counts, popped = native_lookup(src, a.mode, fams, a.limit, str(a.tmpdir))
        backend = "native"

    if a.dual_audit and backend == "index":
        ntab, nkept, ncounts, npopped = native_lookup(src, a.mode, fams, a.limit, str(a.tmpdir))
        if tab != ntab or kept != nkept or counts != ncounts:
            raise RuntimeError(
                f"DUAL AUDIT MISMATCH: idx=({len(tab)}B,{kept},{counts}) vs native=({len(ntab)}B,{nkept},{ncounts})"
            )

    if before != file_identity(src):
        raise RuntimeError("source changed during lookup")

    a.tab_out.write_bytes(tab)
    a.fam_out.write_text("".join(f"{x}\n" for x in kept))
    for cnt, victim in popped:
        print(f"db{a.mode}. cmscan hit number {cnt}>{a.limit}.")
        print(f"remove the last family {victim}.")
    meta = {
        "backend": backend,
        "reason": reason,
        "mode": a.mode,
        "families_in": fams,
        "families_kept": kept,
        "counts": counts,
        "n_rows": tab.count(b"\n"),
        "tab_sha256": hashlib.sha256(tab).hexdigest(),
        "wall_s": round(time.monotonic() - t0, 6),
    }
    if a.meta_out is not None:
        a.meta_out.write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
