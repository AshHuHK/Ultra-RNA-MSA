#!/usr/bin/env bash
set -euo pipefail
RMSA=/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa
RIBO=/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/visiting/data/tools/riboseek/bin/riboseek
W=/tmp/cluster90_eval
DB="$W/db90/targetDB_gpu"
export CUDA_VISIBLE_DEVICES=0
export MMSEQS_FORCE_MERGE=1

python3 - << 'PY'
from pathlib import Path
RMSA = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/rmsa")
W = Path("/tmp/cluster90_eval")
all_recs = []
for q in ("r_le300_01", "r_b301_450_01", "r_gt450_01"):
    lines = [l.strip() for l in (RMSA / f"p01/panels/pilot_r_dev/queries/{q}.fa").read_text().splitlines() if l.strip()]
    seq = "".join(l for l in lines if not l.startswith(">"))
    rec = f">{q}\n{seq}\n"
    (W / f"{q}.fa").write_text(rec)
    all_recs.append(rec)
(W / "q3.fa").write_text("".join(all_recs))
PY

run_one() {
  local TAG="$1"
  local QFA="$2"
  local MAXSEQS="$3"
  local EVAL="$4"
  local ODIR="$W/res_${TAG}"
  rm -rf "$ODIR" && mkdir -p "$ODIR/tmp" "$ODIR/a3m"
  "$RIBO" createdb "$QFA" "$ODIR/qDB" --dbtype 2 > /dev/null 2>&1
  local T0 T1 T2
  T0=$(date +%s.%N)
  "$RIBO" search "$ODIR/qDB" "$DB" "$ODIR/aln" "$ODIR/tmp" \
    -a 1 --gpu 1 --max-seqs "$MAXSEQS" -e "$EVAL" --threads 24 > "$ODIR/search.log" 2>&1
  T1=$(date +%s.%N)
  "$RIBO" result2msa "$ODIR/qDB" "$DB" "$ODIR/aln" "$ODIR/msa" \
    --msa-format-mode 6 --threads 24 > "$ODIR/msa.log" 2>&1
  "$RIBO" unpackdb "$ODIR/msa" "$ODIR/a3m" --unpack-suffix .a3m --unpack-name-mode 1 > /dev/null 2>&1
  "$RIBO" convertalis "$ODIR/qDB" "$DB" "$ODIR/aln" "$ODIR/hits.tsv" \
    --format-output "query,target,fident,alnlen,evalue,bits,qstart,qend,tstart,tend" --threads 24 > /dev/null 2>&1
  T2=$(date +%s.%N)
  local HITS
  HITS=$(wc -l < "$ODIR/hits.tsv")
  python3 -c "
import json
d = {'tag': '$TAG', 'max_seqs': $MAXSEQS, 'evalue': '$EVAL', 'search_s': round($T1 - $T0, 3), 'msa_tsv_s': round($T2 - $T1, 3), 'total_s': round($T2 - $T0, 3), 'hit_lines': $HITS}
print('TIMING:', json.dumps(d))
with open('$W/gpu_timings.jsonl', 'a') as f: f.write(json.dumps(d) + '\n')
"
}

rm -f "$W/gpu_timings.jsonl"
echo "=== Single-query (default -e 1e-3, --max-seqs 5000, apples-to-apples with N1) ==="
for Q in r_le300_01 r_b301_450_01 r_gt450_01; do
  run_one "single_${Q}" "$W/${Q}.fa" 5000 1e-3
done

echo "=== Batch 3-query (default -e 1e-3, --max-seqs 5000) ==="
run_one "batch3_default" "$W/q3.fa" 5000 1e-3

echo "=== Batch 3-query loose sensitivity (-e 10, --max-seqs 10000) ==="
run_one "batch3_loose" "$W/q3.fa" 10000 10
