"""Filter-free search (K6v2.1): concurrent GPU scan + global priority LPT-sharded CPU refinement.

Preserves exact A0 CLI contract, exact region padding/merging, exact native cmsearch
--nohmm --nohmmonly --toponly --notrunc scoring, exact refined_parts/manifest/chunk
audit layout (compatible with p01/comparator/compare_p01.py), and exact hits.tbl /
refined_hits.tsv outputs.

K6v2.1 optimizations:
  1. Single FASTA load (with duplicate-ID guard) and CM byte-offset index (CM header-only
     parsing, stopping before CM body / appended HMMER3 section) in memory.
  2. Avoids Infernal 1.1.5's 100,000 nt / 1,000-seq esl_sqio_ReadBlock single-thread trap
     (infernal.h:116, cmsearch.c:278) AND avoids A0's 4,594-spawn QDB rebuild tax:
     each model's merged regions are LPT bin-packed into K <= total_cores balanced shards
     and dispatched into ONE global priority queue ordered by -(residues * W), each shard
     running native `cmsearch --cpu 1`.
  3. Default scan order matches A0 exact CM order & CLI argv for strict L0-L4 parity;
     optional `--lpt-order` enables LPT GPU scan ordering for maximum GPU/CPU overlap.
"""
import argparse
import csv
import hashlib
import heapq
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

from .refine import map_coordinates, merge_intervals, read_fasta, revcomp
from .tblout import export_tblout

BIN = Path(__file__).resolve().parent / 'bin'


def rows(path):
    return [l.rstrip('\n') for l in open(path) if l.strip() and not l.startswith('#')]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    data = json.dumps(obj, indent=2) + '\n'
    with open(tmp, 'w') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_fasta_checked(path):
    """Read FASTA and reject duplicate sequence IDs (which would shrink Z)."""
    seqs = {}
    name = None
    chunks = []
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    seqs[name] = ''.join(chunks)
                name = line[1:].split()[0]
                if name in seqs:
                    raise ValueError(f'Duplicate FASTA sequence ID: {name}')
                chunks = []
            else:
                chunks.append(line)
        if name is not None:
            seqs[name] = ''.join(chunks)
    return seqs


def index_cm_library(cm_lib_path):
    """Build byte-offset index of every CM record in cm_lib in one sequential pass.

    Restricts NAME/ACC/W parsing to each record's CM header (stops at CM body / HMMER3
    section) and flags ambiguous duplicates so callers fall back to cmfetch or reject.
    """
    by_acc = {}
    by_name = {}
    dup_acc = set()
    dup_name = set()

    def _commit(start, end, name, acc, w):
        if start is None or name is None or w is None:
            return
        rec = (start, end, w, name, acc or '-')
        if name in by_name:
            dup_name.add(name)
        else:
            by_name[name] = rec
        if acc and acc != '-':
            if acc in by_acc:
                dup_acc.add(acc)
            else:
                by_acc[acc] = rec

    with open(cm_lib_path, 'rb') as f:
        cur_start = None
        cur_name = None
        cur_acc = None
        cur_w = None
        in_cm_hdr = False
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if line.startswith(b'INFERNAL1/a'):
                _commit(cur_start, pos, cur_name, cur_acc, cur_w)
                cur_start = pos
                cur_name = None
                cur_acc = None
                cur_w = None
                in_cm_hdr = True
            elif in_cm_hdr:
                if line.startswith(b'CM') or line.startswith(b'HMMER3/'):
                    in_cm_hdr = False
                elif cur_name is None and line.startswith(b'NAME '):
                    cur_name = line.split()[1].decode('ascii', errors='replace')
                elif cur_acc is None and line.startswith(b'ACC '):
                    cur_acc = line.split()[1].decode('ascii', errors='replace')
                elif cur_w is None and line.startswith(b'W '):
                    cur_w = int(line.split()[1])
        _commit(cur_start, f.tell(), cur_name, cur_acc, cur_w)
    for k in dup_name:
        by_name.pop(k, None)
    for k in dup_acc:
        by_acc.pop(k, None)
    return by_name, by_acc


def lpt_pack_regions(mapping, k_shards):
    """Longest-Processing-Time bin packing of region dicts into <= k_shards balanced chunks."""
    items = sorted(mapping.items(), key=lambda kv: (kv[1][3] - kv[1][2] + 1, kv[0]), reverse=True)
    k = max(1, min(k_shards, len(items)))
    bins = [(0, i, {}) for i in range(k)]
    heapq.heapify(bins)
    for rname, meta in items:
        load, idx, d = heapq.heappop(bins)
        d[rname] = meta
        heapq.heappush(bins, (load + (meta[3] - meta[2] + 1), idx, d))
    bins.sort(key=lambda b: b[1])
    return [d for _, _, d in bins if d]


def choose_shard_count(n_reg, n_res, w, total_cores):
    """Choose number of parallel cmsearch --cpu 1 shards balancing QDB cost vs parallelism."""
    if n_reg <= 1:
        return 1
    work = n_res * max(1, w)
    if w >= 800:
        # Heavy CM (e.g. SSU_rRNA_bacteria, Intron_gpI): use up to all cores so wall time is minimal
        target = min(n_reg, total_cores)
    elif w >= 300:
        # Medium CM: ~1 shard per 4M (res*W) work, bounded by total_cores
        min_sh = min(4, total_cores)
        target = min(n_reg, max(min_sh, min(total_cores, (work + 3_999_999) // 4_000_000)))
    else:
        # Light CM (e.g. tRNA, 5S): pack ~30k nt/shard to slash process spawns while staying parallel
        target = min(n_reg, max(1, min(total_cores, (n_res + 29_999) // 30_000)))
    return max(1, min(n_reg, target))


class GlobalPriorityPool:
    """Fixed-size worker thread pool executing tasks in descending priority order."""

    def __init__(self, n_workers: int):
        self.n_workers = max(1, n_workers)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._heap = []
        self._seq = 0
        self._closed = False
        self._errors = []
        self._threads = [threading.Thread(target=self._run, daemon=True) for _ in range(self.n_workers)]
        for th in self._threads:
            th.start()

    def submit(self, priority: float, fn, *args):
        with self._cond:
            self._seq += 1
            heapq.heappush(self._heap, (-priority, self._seq, fn, args))
            self._cond.notify()

    def _run(self):
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait()
                if not self._heap and self._closed:
                    return
                _, _, fn, args = heapq.heappop(self._heap)
            try:
                fn(*args)
            except BaseException as exc:
                with self._lock:
                    self._errors.append(exc)

    def shutdown_and_join(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        for th in self._threads:
            th.join()
        if self._errors:
            raise self._errors[0]


def main():
    argv = sys.argv[1:]
    scan_extra = []
    if '--' in argv:
        k = argv.index('--')
        scan_extra = argv[k + 1:]
        argv = argv[:k]
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out-dir', required=True)
    p.add_argument('--scanner', default=str(BIN / 'infernal-gpu-scan'), help='GPU scanner (default: the bundled one)')
    p.add_argument('--cm-lib', required=True, help='CM library for refinement')
    p.add_argument('--scan-cm', help='CM file the scanner searches (default: --cm-lib)')
    p.add_argument('--fasta', required=True)
    p.add_argument('--infernal-bin', required=True)
    p.add_argument('--n-models', type=int, required=True, help='E-value multiplicity for refinement')
    p.add_argument('--report-evalue', default='1')
    p.add_argument('--parallel', type=int, default=4, help='legacy hint; global pool uses affinity CPUs')
    p.add_argument('--jobs', type=int, default=4, help='legacy hint; global pool uses affinity CPUs')
    p.add_argument('--refine-cores', type=int, default=0, help='total CPU cores for refinement (0=auto affinity/cgroup)')
    p.add_argument('--k6v3b-tickets', type=int, default=-1, help='number of 2-extra-thread D&C tickets for K6v3b (-1=auto: 1 if K6v3b binary, else 0)')
    p.add_argument('--poll-s', type=float, default=0.02)
    p.add_argument('--no-cyk-filter', action='store_true', help='refine with cmsearch --noF6')
    p.add_argument('--lpt-order', action='store_true', help='enable LPT model scan ordering (opt-in; default preserves A0 model order & argv)')
    p.add_argument('--replay-stream-dir', help='offline CPU-only mode: refine pre-existing stream dir without running GPU scanner')
    a = p.parse_args(argv)

    out = Path(a.out_dir).resolve()
    out.mkdir(exist_ok=False)
    stream = Path(a.replay_stream_dir).resolve() if a.replay_stream_dir else (out / 'stream')
    if not a.replay_stream_dir:
        stream.mkdir()
    parts = out / 'refined_parts'
    parts.mkdir()
    t0 = time.monotonic()
    log = {'started': {}, 'finished': {}}

    try:
        aff_cores = len(os.sched_getaffinity(0))
    except Exception:
        aff_cores = os.cpu_count() or 1
    try:
        cg = Path('/sys/fs/cgroup/cpu.max').read_text().strip().split()
        if len(cg) == 2 and cg[0] != 'max':
            cg_cores = max(1, int(cg[0]) // int(cg[1]))
            aff_cores = min(aff_cores, cg_cores)
    except Exception:
        pass
    total_cores = a.refine_cores if a.refine_cores > 0 else aff_cores
    if a.k6v3b_tickets >= 0:
        k6_tickets = a.k6v3b_tickets
    elif 'INFERNAL_K6V3B_TICKETS' in os.environ:
        k6_tickets = max(0, int(os.environ['INFERNAL_K6V3B_TICKETS']))
    elif 'k6v3b' in str(Path(a.infernal_bin).resolve()).lower() and total_cores >= 6:
        k6_tickets = 1
    else:
        k6_tickets = 0
    outer_cores = max(1, total_cores - 2 * k6_tickets) if k6_tickets > 0 else total_cores
    k6_slots_tmp = None
    chunk_env = dict(os.environ)
    chunk_env.pop('SSU17_HITS', None)
    if k6_tickets > 0:
        k6_slots_tmp = tempfile.TemporaryDirectory(prefix='s19_slots_')
        for ti in range(k6_tickets):
            (Path(k6_slots_tmp.name) / f'ticket{ti}').write_text('')
        chunk_env['SSU17_DC'] = '1'
        chunk_env['S19_SLOTS'] = k6_slots_tmp.name
        chunk_env['OMP_NUM_THREADS'] = '3'
        chunk_env['OMP_THREAD_LIMIT'] = '3'
        chunk_env['OMP_DYNAMIC'] = 'FALSE'
        chunk_env['OMP_WAIT_POLICY'] = 'PASSIVE'

    # Start GPU scanner IMMEDIATELY (unless offline replay) while loading FASTA + CM index on CPU
    scan_cmd = [a.scanner, a.scan_cm or a.cm_lib, a.fasta, '--hits-out', str(out / 'candidates.tsv'),
                '--hits-stream', str(stream), *(['--lpt-order'] if a.lpt_order else []), *scan_extra]
    scanner = None
    so = se = None
    if not a.replay_stream_dir:
        so, se = open(out / 'scan.stdout', 'w'), open(out / 'scan.stderr', 'w')
        scanner = subprocess.Popen(scan_cmd, stdout=so, stderr=se)

    cm_lib_path = Path(a.cm_lib).resolve()
    fasta_path = Path(a.fasta).resolve()
    try:
        seqs = read_fasta_checked(a.fasta)
        total_residues = sum(map(len, seqs.values()))
        z_mb = 2 * total_residues * a.n_models / 1e6
        cm_by_name, cm_by_acc = index_cm_library(a.cm_lib)
        fa_sha = file_sha256(fasta_path)
        cm_sha = file_sha256(cm_lib_path)
    except BaseException:
        if scanner is not None and scanner.poll() is None:
            scanner.terminate()
            try:
                scanner.wait(timeout=5)
            except subprocess.TimeoutExpired:
                scanner.kill()
        if so:
            so.close()
        if se:
            se.close()
        raise
    cmsearch_bin = str(Path(a.infernal_bin) / 'cmsearch')
    stage_flags = ['--nohmm', *(['--noF6'] if a.no_cyk_filter else [])]

    def extract_cm(cm_name, cm_acc, dst_path):
        rec = None
        if cm_acc and cm_acc != '-':
            cand = cm_by_acc.get(cm_acc)
            if cand is not None and cand[3] == cm_name:
                rec = cand
        else:
            cand = cm_by_name.get(cm_name)
            if cand is not None and cand[4] == '-':
                rec = cand
        if rec is None:
            with open(dst_path, 'w') as fout:
                subprocess.run([str(Path(a.infernal_bin) / 'cmfetch'), str(cm_lib_path),
                                cm_acc if cm_acc != '-' else cm_name], stdout=fout, check=True)
            with open(dst_path) as f:
                w = next(int(l.split()[1]) for l in f if l.startswith('W '))
            return w
        start_off, end_off, w, _, _ = rec
        with open(cm_lib_path, 'rb') as fin:
            fin.seek(start_off)
            data = fin.read(end_off - start_off)
        with open(dst_path, 'wb') as fout:
            fout.write(data)
        return w

    def write_regions_fa(fafile, mapping):
        with open(fafile, 'w') as fout:
            for rname, (target, strand, lo, hi) in mapping.items():
                seq = seqs[target][lo - 1:hi]
                if strand == '-':
                    seq = revcomp(seq)
                fout.write(f'>{rname}\n{seq}\n')

    pool = GlobalPriorityPool(outer_cores)
    part_states = []

    def run_chunk(pstate, mstate, chunk_idx, chunk_dir, chunk_map):
        tc0 = time.monotonic()
        tbl = chunk_dir / 'refined.tbl'
        cmd = [cmsearch_bin, *stage_flags, '--nohmmonly', '--toponly', '--notrunc',
               '--noali', '--cpu', '1', '--smxsize', '32768',
               '-Z', str(z_mb), '-E', str(a.report_evalue),
               '--tblout', str(tbl), str(mstate['cmfile']), str(chunk_dir / 'regions.fa')]
        with open(chunk_dir / 'search.stdout', 'w') as out_f, open(chunk_dir / 'search.stderr', 'w') as err_f:
            subprocess.run(cmd, stdout=out_f, stderr=err_f, env=chunk_env, check=True)

        chunk_rows = []
        with open(tbl) as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                r = line.split()
                target, strand, lo, hi = chunk_map[r[0]]
                if r[9] != '+':
                    raise ValueError('Unexpected minus hit under --toponly')
                frm, to = map_coordinates(lo, hi, strand, int(r[7]), int(r[8]))
                chunk_rows.append((r[0], [target, mstate['cm'], mstate['acc'], frm, to, strand, float(r[14]), float(r[15])]))
        tc1 = time.monotonic()
        crec = dict(
            chunk=chunk_idx,
            regions=len(chunk_map),
            region_ids=list(chunk_map),
            residues=sum(hi - lo + 1 for _, _, lo, hi in chunk_map.values()),
            cpu_search_wall_s=tc1 - tc0,
            started_s=tc0 - pstate['start'],
            finished_s=tc1 - pstate['start'],
            reported_hits=len(chunk_rows),
            command=cmd,
        )
        (chunk_dir / 'result.json').write_text(json.dumps(crec, indent=2) + '\n')

        with mstate['lock']:
            mstate['outputs'].append((chunk_idx, chunk_dir, chunk_rows, crec))
            done_model = (len(mstate['outputs']) == mstate['n_chunks'])
        if done_model:
            finish_model(pstate, mstate)

    def finish_model(pstate, mstate):
        outs = sorted(mstate['outputs'], key=lambda x: x[0])
        # Restore exact A0 region insertion order before stable E-value sort (s19_order.diff).
        ordinal = {name: i for i, name in enumerate(mstate['mapping'])}
        grouped = [pair for _, _, crows, _ in outs for pair in crows]
        mrows = [row for _, row in sorted(grouped, key=lambda t: ordinal[t[0]])]
        chunks = [crec for _, _, _, crec in outs]
        mrec = dict(
            cm=mstate['cm'],
            accession=mstate['acc'],
            candidates=mstate['candidates'],
            regions=len(mstate['mapping']),
            W=mstate['W'],
            residues=mstate['residues'],
            cpu_search_wall_s=max(r['finished_s'] for r in chunks) - min(r['started_s'] for r in chunks),
            reported_hits=len(mrows),
            chunks=chunks,
            cpu_search_wall_sum_s=sum(r['cpu_search_wall_s'] for r in chunks),
        )
        with open(mstate['dir'] / 'refined.tbl', 'w') as combined:
            combined.write('# Combined chunk tblout; commands in chunk result.json files.\n')
            for _, cdir, _, _ in outs:
                with open(cdir / 'refined.tbl') as f:
                    for line in f:
                        if not line.startswith('#') and line.strip():
                            combined.write(line)
        (mstate['dir'] / 'result.json').write_text(json.dumps(mrec, indent=2) + '\n')

        with pstate['lock']:
            pstate['model_results'].append((mstate['ordinal'], mrows, mrec))
            done_part = (len(pstate['model_results']) == pstate['n_models'])
        if done_part:
            finish_part(pstate)

    def finish_part(pstate):
        mres = sorted(pstate['model_results'], key=lambda x: x[0])
        all_rows = [row for _, mrows, _ in mres for row in mrows]
        records = [mrec for _, _, mrec in mres]
        d_root = pstate['root']
        with open(d_root / 'refined_hits.tsv', 'w') as f:
            f.write('#target_name\tcm_name\tcm_acc\tseq_from\tseq_to\tstrand\tscore\tevalue\n')
            csv.writer(f, delimiter='\t').writerows(sorted(all_rows, key=lambda r: r[7]))
        chunk_res_list = [c['residues'] for rec in records for c in rec.get('chunks', [])]
        obs_max_chunk = max(chunk_res_list) if chunk_res_list else 0
        stream_sha = file_sha256(pstate['tsv'])
        manifest = dict(
            inputs=dict(
                hits=dict(path=str(pstate['tsv']), sha256=stream_sha),
                fasta=dict(path=str(fasta_path), sha256=fa_sha),
                cm_lib=dict(path=str(cm_lib_path), sha256=cm_sha),
            ),
            settings=dict(
                n_models=a.n_models,
                region_chunk_nt=obs_max_chunk,
                chunk_metric='observed_max_residues',
                chunk_mode='lpt',
                chunk_residues=chunk_res_list,
                report_evalue=a.report_evalue,
                no_cyk_filter=a.no_cyk_filter,
            ),
            hits=str(pstate['tsv']),
            fasta=str(fasta_path),
            cm_lib=str(cm_lib_path),
            n_models=a.n_models,
            original_residues=total_residues,
            total_residues=total_residues,
            z_mb=z_mb,
            Z_mb=z_mb,
            report_evalue=a.report_evalue,
            candidate_cutoff=None,
            no_cyk_filter=a.no_cyk_filter,
            search_tasks=pstate['total_chunks'],
            scheduler='k6v2_global_priority_lpt_shards',
            search_workers_per_task=1,
            refinement_wall_s=time.monotonic() - pstate['start'],
            models=records,
            requested_families_without_candidates=[],
            reported_hits=len(all_rows),
            significant_hits=sum(r[7] < 0.01 for r in all_rows),
        )
        atomic_write_json(d_root / 'manifest.json', manifest)
        log['finished'][pstate['stem']] = time.monotonic() - t0

    def enqueue_stream_file(tsv_path: Path):
        stem = tsv_path.stem
        d_root = parts / stem
        d_root.mkdir(parents=True, exist_ok=False)
        p_start = time.monotonic()
        log['started'][stem] = p_start - t0

        candidates = defaultdict(list)
        with open(tsv_path) as f:
            for row in csv.reader(f, delimiter='\t'):
                if not row or row[0].startswith('#'):
                    continue
                target, cm, acc, frm, to, strand, score, ev = row[:8]
                acc = acc or '-'
                target = target.split()[0]
                lo, hi = sorted((int(frm), int(to)))
                if strand not in ('+', '-') or not 1 <= lo <= hi <= len(seqs[target]):
                    raise ValueError('Invalid candidate coordinates: ' + str(row))
                candidates[(cm, acc)].append((target, strand, lo, hi))

        pstate = dict(
            stem=stem, tsv=tsv_path.resolve(), root=d_root, start=p_start,
            n_models=len(candidates), total_chunks=0,
            lock=threading.Lock(), model_results=[],
        )
        part_states.append(pstate)
        if not candidates:
            finish_part(pstate)
            return

        pending_tasks = []
        for ordinal, ((cm_name, cm_acc), entries) in enumerate(sorted(candidates.items())):
            mdir = d_root / f'cm_{ordinal:04d}'
            mdir.mkdir()
            cmfile = mdir / 'model.cm'
            w = extract_cm(cm_name, cm_acc, cmfile)

            grouped = defaultdict(list)
            for target, strand, lo, hi in entries:
                grouped[(target, strand)].append((max(1, lo - w), min(len(seqs[target]), hi + w)))

            mapping = {}
            idx = 0
            for (target, strand), intervals in sorted(grouped.items()):
                for lo, hi in merge_intervals(intervals):
                    mapping[f'region_{idx:06d}'] = (target, strand, lo, hi)
                    idx += 1
            (mdir / 'regions.json').write_text(json.dumps(mapping, indent=2) + '\n')

            n_res = sum(hi - lo + 1 for _, _, lo, hi in mapping.values())
            k_shards = choose_shard_count(len(mapping), n_res, w, total_cores)
            shards = lpt_pack_regions(mapping, k_shards)
            pstate['total_chunks'] += len(shards)
            mstate = dict(
                ordinal=ordinal, cm=cm_name, acc=cm_acc, candidates=len(entries),
                W=w, residues=n_res, dir=mdir, cmfile=cmfile, mapping=mapping,
                n_chunks=len(shards), lock=threading.Lock(), outputs=[],
            )
            for cidx, cmap in enumerate(shards):
                cdir = mdir / f'chunk_{cidx:04d}'
                cdir.mkdir()
                write_regions_fa(cdir / 'regions.fa', cmap)
                (cdir / 'regions.json').write_text(json.dumps(cmap, indent=2) + '\n')
                cres = sum(hi - lo + 1 for _, _, lo, hi in cmap.values())
                pending_tasks.append((float(cres) * float(w), pstate, mstate, cidx, cdir, cmap))

        for prio, ps, ms, cidx, cdir, cmap in pending_tasks:
            pool.submit(prio, run_chunk, ps, ms, cidx, cdir, cmap)

    seen = set()
    poll_s = min(a.poll_s, 0.05) if a.poll_s > 0 else 0.02
    if a.replay_stream_dir:
        for f in sorted(stream.glob('*.tsv')):
            seen.add(f.name)
            enqueue_stream_file(f)
        scan_s = 0.0
    else:
        rc0_without_done_since = None
        while True:
            for f in sorted(stream.glob('*.tsv')):
                if f.name not in seen:
                    seen.add(f.name)
                    enqueue_stream_file(f)
            rc = scanner.poll()
            if rc is not None and (stream / 'DONE').exists():
                for f in sorted(stream.glob('*.tsv')):
                    if f.name not in seen:
                        seen.add(f.name)
                        enqueue_stream_file(f)
                break
            if rc not in (None, 0):
                break
            if rc == 0:
                if rc0_without_done_since is None:
                    rc0_without_done_since = time.monotonic()
                elif time.monotonic() - rc0_without_done_since > 5.0:
                    raise RuntimeError(f'scanner exited 0 without publishing {stream / "DONE"}')
            time.sleep(poll_s)
        scan_s = time.monotonic() - t0

    pool.shutdown_and_join()
    if k6_slots_tmp is not None:
        k6_slots_tmp.cleanup()
    if so:
        so.close()
    if se:
        se.close()
    if scanner is not None and scanner.returncode != 0:
        sys.exit(f'scanner exited {scanner.returncode}; see {out}/scan.stderr')

    if not a.replay_stream_dir:
        streamed = sorted(r for f in stream.glob('*.tsv') for r in rows(f))
        full = sorted(rows(out / 'candidates.tsv'))
        if streamed != full:
            sys.exit(f'streamed candidates ({len(streamed)}) differ from --hits-out ({len(full)})')
        n_cand = len(full)
    else:
        n_cand = sum(len(rows(f)) for f in stream.glob('*.tsv'))

    merged = []
    for f in sorted(parts.glob('*/refined_hits.tsv')):
        merged += [r.split('\t') for r in rows(f)]
    merged.sort(key=lambda r: float(r[7]))
    with open(out / 'refined_hits.tsv', 'w') as o:
        o.write('#target_name\tcm_name\tcm_acc\tseq_from\tseq_to\tstrand\tscore\tevalue\n')
        for r in merged:
            o.write('\t'.join(r) + '\n')
    summary = dict(wall_s=time.monotonic() - t0, scan_process_s=scan_s, candidates=n_cand,
                   model_files=len(seen), refined_hits=len(merged),
                   refinement_tail_s=(time.monotonic() - t0) - scan_s, timeline=log,
                   scan_command=scan_cmd, k6_total_cores=total_cores)
    export_tblout(out, out / 'hits.tbl', require_complete=False)
    summary['wall_s'] = time.monotonic() - t0
    summary['refinement_tail_s'] = summary['wall_s'] - scan_s
    summary['tblout'] = str(out / 'hits.tbl')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('timeline', 'scan_command')}), flush=True)


if __name__ == '__main__':
    main()
