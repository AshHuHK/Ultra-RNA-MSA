#!/usr/bin/python3
"""Hardened read-only local memfd staging wrapper for BLASTn v5 .ndb LMDB files.
Eliminates Lustre fstatfs/LMDB metadata stalls (~115x-150x speedup) while keeping
all other sidecar files (.nsq/.nin/.nhr/etc.) symlinked directly to the
original database and running the exact upstream blastn binary unchanged.

Safety hardening (addressing all §19 audit items):
  - Rejects whitespace, control chars, glob metacharacters, symlinks, multi-volume
    aliases (.nal, .00.*), or any unexpected sidecar suffix (falls back cleanly).
  - Streams .ndb in 4 MiB chunks into sealed memfd (no 2x RAM spike) while computing
    SHA-256; checks /dev/shm free space before staging.
  - Verifies post-run that all sidecar stat identities AND exact .ndb SHA-256 bytes
    are unchanged (catches same-second equal-length in-place overwrites!).
  - When -out is given and staging is active, isolates output into a sibling temp
    file and atomically moves it into place ONLY after post-run integrity passes.
"""
import fcntl
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

ORIG_BLASTN = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa/repos/rMSA/bin/blastn"
MAX_NDB_BYTES = 512 * 1024 * 1024
ALLOWED_SUFFIXES = frozenset({
    ".ndb", ".nhd", ".nhi", ".nhr", ".nin", ".njs",
    ".nnd", ".nni", ".nog", ".nos", ".not", ".nsd", ".nsi", ".nsq", ".ntf", ".nto",
})
REQUIRED_SUFFIXES = frozenset({".ndb", ".nhr", ".nin", ".nsq"})
BAD_CHARS = set("*?[]")
CHUNK_BYTES = 4 * 1024 * 1024


def available_ram_bytes() -> int:
    avail = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    try:
        mmax_s = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        mcur_s = Path("/sys/fs/cgroup/memory.current").read_text().strip()
        if mmax_s != "max":
            cg_free = max(0, int(mmax_s) - int(mcur_s))
            avail = cg_free if avail is None else min(avail, cg_free)
    except (OSError, ValueError):
        pass
    return 0 if avail is None else avail


def is_safe_db_arg(db_arg: str) -> bool:
    if not db_arg:
        return False
    for ch in db_arg:
        if not ch.isprintable() or ch.isspace() or ch in BAD_CHARS:
            return False
    return True


def file_identity(p: Path):
    st = os.lstat(p)
    return (st.st_mode, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def collect_single_volume_db(db: Path):
    """Return sorted dict {Path: file_identity} for an immutable single-volume BLASTn DB, or None."""
    parent = db.parent
    prefix = db.name + "."
    if not parent.is_dir():
        return None
    found = {}
    with os.scandir(parent) as it:
        for entry in it:
            name = entry.name
            if not name.startswith(prefix):
                continue
            suffix = name[len(db.name):]
            if suffix not in ALLOWED_SUFFIXES:
                # Multi-volume (.00.nin), alias (.nal), or unknown sidecar -> fall back to upstream
                return None
            p = parent / name
            ident = file_identity(p)
            # Only stage a frozen, single-volume set of regular files.
            if not stat.S_ISREG(ident[0]):
                return None
            found[p] = ident
    for req in REQUIRED_SUFFIXES:
        if (parent / (db.name + req)) not in found:
            return None
    # The .ndb digest is computed on the bytes actually staged. Others are read
    # in place by BLAST. Check those too, including equal-length rewrites on
    # filesystems with coarse timestamps. This does not replace immutability.
    for p, ident in list(found.items()):
        if p.suffix != ".ndb":
            found[p] = (ident, sha256_file(p))
            if file_identity(p) != ident:
                raise OSError("sidecar changed while hashing")
    return found


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            buf = f.read(CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def stage_single_db(stack: ExitStack, db: Path):
    if os.environ.get("RMSA_DISABLE_NDB_STAGE") == "1":
        return None, (), None, None
    files = collect_single_volume_db(db)
    if not files:
        return None, (), None, None
    ndb = db.parent / (db.name + ".ndb")
    ndb_size = ndb.stat().st_size
    if ndb_size <= 0 or ndb_size > MAX_NDB_BYTES:
        return None, (), None, None

    # Require sufficient free RAM (memfd lives in anonymous RAM, tmp_dir only holds symlinks)
    if available_ram_bytes() < (2 * ndb_size + 256 * 1024 * 1024):
        return None, (), None, None
    tmp_base = None
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        if shutil.disk_usage("/dev/shm").free >= 1024 * 1024:
            tmp_base = "/dev/shm"

    tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=tmp_base, prefix="rmsa_ndb_")))
    fd = os.memfd_create(ndb.name, os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    stack.callback(os.close, fd)

    h = hashlib.sha256()
    total_written = 0
    with open(ndb, "rb") as src:
        while True:
            buf = src.read(CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
            mv = memoryview(buf)
            off = 0
            while off < len(buf):
                n = os.write(fd, mv[off:])
                if n <= 0:
                    raise OSError("short write to memfd")
                off += n
            total_written += len(buf)
            if total_written > MAX_NDB_BYTES:
                raise OSError("ndb grew past MAX_NDB_BYTES during read")
    if total_written != ndb_size:
        raise OSError("ndb size changed during read")
    os.lseek(fd, 0, os.SEEK_SET)
    seals = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
    if (fcntl.fcntl(fd, fcntl.F_GET_SEALS) & seals) != seals:
        raise OSError("memfd seal verification failed")

    for p in files:
        link = tmp_dir / p.name
        if p == ndb:
            link.symlink_to(f"/proc/self/fd/{fd}")
        else:
            link.symlink_to(p.resolve())
    return tmp_dir / db.name, (fd,), files, h.hexdigest()


def main():
    args = sys.argv[1:]
    db_idx = None
    out_idx = None
    for i, a in enumerate(args):
        if a == "-db" and i + 1 < len(args) and db_idx is None:
            db_idx = i + 1
        elif a == "-out" and i + 1 < len(args) and out_idx is None:
            out_idx = i + 1

    if (db_idx is None or not is_safe_db_arg(args[db_idx]) or
            args.count("-db") != 1 or args.count("-out") > 1):
        os.execv(ORIG_BLASTN, [ORIG_BLASTN] + args)

    db_path = Path(args[db_idx]).absolute()
    if out_idx is not None and args[out_idx] != "-":
        dest = Path(args[out_idx]).absolute()
        if os.path.lexists(dest) and not stat.S_ISREG(os.lstat(dest).st_mode):
            os.execv(ORIG_BLASTN, [ORIG_BLASTN] + args)
    with ExitStack() as stack:
        staged_prefix = None
        pass_fds = ()
        before_snap = None
        before_sha = None
        try:
            staged_prefix, pass_fds, before_snap, before_sha = stage_single_db(stack, db_path)
        except OSError:
            staged_prefix = None
            pass_fds = ()
            before_snap = None
            before_sha = None

        run_args = list(args)
        tmp_out = None
        final_out = None
        if staged_prefix is not None:
            run_args[db_idx] = str(staged_prefix)
            if out_idx is not None and args[out_idx] != "-":
                final_out = Path(args[out_idx]).absolute()
                if final_out.parent.is_dir():
                    fd_out, tmp_out_str = tempfile.mkstemp(
                        dir=str(final_out.parent), prefix=f".{final_out.name}.tmp_"
                    )
                    os.close(fd_out)
                    tmp_out = Path(tmp_out_str)
                    run_args[out_idx] = str(tmp_out)

        try:
            proc = subprocess.run([ORIG_BLASTN] + run_args, pass_fds=pass_fds)
            if staged_prefix is not None and before_snap is not None:
                ndb_path = db_path.parent / (db_path.name + ".ndb")
                after_snap = collect_single_volume_db(db_path)
                after_sha = sha256_file(ndb_path) if after_snap and ndb_path in after_snap else None
                if after_snap != before_snap or after_sha != before_sha:
                    sys.stderr.write("[blastn_staged] ERROR: source DB changed during blastn run!\n")
                    if tmp_out is not None and tmp_out.exists():
                        tmp_out.unlink(missing_ok=True)
                    return 2
            if tmp_out is not None:
                if proc.returncode == 0 and tmp_out.exists():
                    os.replace(tmp_out, final_out)
                else:
                    tmp_out.unlink(missing_ok=True)
            return proc.returncode
        except BaseException:
            if tmp_out is not None:
                tmp_out.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    sys.exit(main())
