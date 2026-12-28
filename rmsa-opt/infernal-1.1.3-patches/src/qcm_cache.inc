/* qcm_cache.inc — Exact lossless cross-stage sequence-hit cache for qcmsearch (rMSA Stage-1 -> Stage-2)
 * Activated ONLY when QCM_CACHE_SAVE or QCM_CACHE_LOAD env var is set.
 * Fail-closed contract:
 *   1. Cryptographic SHA-256 of the entire CM file must match byte-for-byte.
 *   2. Every pipeline filter threshold (F1..F6, F1b..F5b, F6env), mode flag, truncation flag,
 *      domaindef parameter, QDB/tau/align option, and strand flag must match bit-for-bit.
 *   3. Threshold monotonicity: pli->T >= hdr.T_save (and if by_E: pli->Z >= hdr.Z_save && pli->E <= hdr.E_save).
 *   4. Only single-window complete sequences (start==1 && n==L && C==0 && L<=CM_MAX_RESIDUE_COUNT) are cached/reused.
 *   5. Every hash-table hit verifies exact length L and exact memcmp(dsq[1..L]) byte-equality.
 */
#include <stdint.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

/* Compact self-contained SHA-256 for CM file verification */
static const uint32_t qcm_sha256_k[64] = {
  0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
  0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
  0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
  0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
  0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
  0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
  0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
  0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t qcm_rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void qcm_sha256_block(uint32_t st[8], const uint8_t blk[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++)
    w[i] = ((uint32_t)blk[i*4]<<24)|((uint32_t)blk[i*4+1]<<16)|((uint32_t)blk[i*4+2]<<8)|blk[i*4+3];
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = qcm_rotr32(w[i-15],7) ^ qcm_rotr32(w[i-15],18) ^ (w[i-15]>>3);
    uint32_t s1 = qcm_rotr32(w[i-2],17) ^ qcm_rotr32(w[i-2],19)  ^ (w[i-2]>>10);
    w[i] = w[i-16] + s0 + w[i-7] + s1;
  }
  uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
  for (int i = 0; i < 64; i++) {
    uint32_t S1 = qcm_rotr32(e,6)^qcm_rotr32(e,11)^qcm_rotr32(e,25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + qcm_sha256_k[i] + w[i];
    uint32_t S0 = qcm_rotr32(a,2)^qcm_rotr32(a,13)^qcm_rotr32(a,22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static int qcm_sha256_file(const char *path, uint8_t out[32]) {
  FILE *fp = fopen(path, "rb");
  if (!fp) return 0;
  uint32_t st[8] = {
    0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
    0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
  };
  uint8_t buf[65536], tail[128];
  uint64_t total = 0;
  size_t rem = 0;
  for (;;) {
    size_t n = fread(buf, 1, sizeof(buf), fp);
    if (n == 0) break;
    total += (uint64_t)n;
    size_t off = 0;
    if (rem > 0) {
      size_t take = (64 - rem < n) ? (64 - rem) : n;
      memcpy(tail + rem, buf, take);
      rem += take; off += take;
      if (rem == 64) { qcm_sha256_block(st, tail); rem = 0; }
    }
    while (off + 64 <= n) { qcm_sha256_block(st, buf + off); off += 64; }
    if (off < n) { rem = n - off; memcpy(tail, buf + off, rem); }
  }
  int ferr = ferror(fp);
  fclose(fp);
  if (ferr) return 0;
  tail[rem++] = 0x80;
  if (rem > 56) {
    memset(tail + rem, 0, 64 - rem);
    qcm_sha256_block(st, tail);
    rem = 0;
  }
  memset(tail + rem, 0, 56 - rem);
  uint64_t bits = total * 8ULL;
  for (int i = 0; i < 8; i++) tail[56 + i] = (uint8_t)(bits >> (56 - i * 8));
  qcm_sha256_block(st, tail);
  for (int i = 0; i < 8; i++) {
    out[i*4+0]=(uint8_t)(st[i]>>24); out[i*4+1]=(uint8_t)(st[i]>>16);
    out[i*4+2]=(uint8_t)(st[i]>>8);  out[i*4+3]=(uint8_t)(st[i]);
  }
  return 1;
}

static inline void qcm_hash_seq(const uint8_t *dsq, int64_t L, uint64_t *h1, uint64_t *h2) {
  uint64_t a = 0xcbf29ce484222325ULL ^ (uint64_t)L;
  uint64_t b = 0x84222325cbf29ce4ULL ^ ((uint64_t)L * 0x9e3779b97f4a7c15ULL);
  for (int64_t i = 0; i < L; i++) {
    uint64_t v = dsq[i];
    a = (a ^ v) * 0x100000001b3ULL;
    b = (b ^ (v + 0x517cc1b727220a95ULL)) * 0xbf58476d1ce4e5b9ULL;
    b ^= b >> 27;
  }
  a ^= a >> 33; a *= 0xff51afd7ed558ccdULL; a ^= a >> 33;
  b ^= b >> 30; b *= 0x94d049bb133111ebULL; b ^= b >> 31;
  *h1 = a; *h2 = b;
}

typedef struct {
  double F1, F2, F3, F4, F5, F6, F1b, F2b, F3b, F4b, F5b, F6env;
  double fcyk_beta, final_beta, fcyk_tau, final_tau, maxtau;
  float  rt1, rt2, rt3, wcx, mxsize_limit;
  int    ns, do_wcx, mxsize_set, do_reseeding;
  uint32_t seed;
  int    do_top, do_bot, do_one_cmpass, do_one_cmpass_olap, do_not_iterate;
  int    do_max, do_nohmm, do_mid, do_rfam;
  int    do_msv, do_vit, do_fwd, do_gfwd, do_edef, do_fcyk;
  int    do_msvbias, do_vitbias, do_fwdbias, do_gfwdbias, do_edefbias;
  int    do_trunc_ends, do_trunc_any, do_trunc_only, do_trunc_5p_ends, do_trunc_3p_ends;
  int    do_fcykenv, do_null2, do_null3;
  int    do_glocal_cm_always, do_glocal_cm_cur, do_glocal_cm_sometimes;
  int    fcyk_cm_search_opts, final_cm_search_opts;
  int    fcyk_cm_exp_mode, final_cm_exp_mode;
  int    cm_config_opts, cm_align_opts;
  int    maxW, cmW, clen, use_bit_cutoffs, by_E, do_hmmonly_cur, do_trm_F3;
} QCM_CACHE_CFG;

typedef struct {
  char     magic[8];
  uint32_t endian;
  uint32_t n_entries;
  uint8_t  cm_sha256[32];
  QCM_CACHE_CFG cfg;
  double   Z_save;
  double   T_save;
  double   E_save;
} QCM_CACHE_HDR;

typedef struct {
  int     clan_idx, pass_idx, in_rc, root, mode;
  int64_t srcL, start, stop;
  float   score, bias;
  double  pvalue;
  int     has_evalue, hmmonly, glocal;
  /* CM_ALIDISPLAY numeric fields */
  int     ad_N, ad_N_el;
  int     cfrom_emit, cto_emit, cfrom_span, cto_span, clen;
  int64_t sqfrom, sqto;
  float   ad_sc, avgpp, gc, matrix_Mb;
  double  tau, elapsed_secs;
  int     ad_hmmonly;
  /* String lengths (-1 means NULL) for 13 non-seq strings */
  int32_t slen[13];
} QCM_CACHE_HIT_DISK;

typedef struct {
  QCM_CACHE_HIT_DISK meta;
  char *strs[13]; /* rfline,ncline,csline,model,mline,aseq,ppline,aseq_el,rfline_el,ppline_el,cmname,cmacc,cmdesc */
} QCM_CACHE_HIT;

typedef struct {
  uint64_t h1, h2;
  uint32_t L;
  uint32_t nhits;
  uint8_t *dsq;
  QCM_CACHE_HIT *hits;
} QCM_CACHE_ENTRY;

typedef struct qcm_cache_s {
  QCM_CACHE_ENTRY *entries;
  uint32_t n_entries;
  uint32_t *htab;    /* 1-based index into entries[], 0 = empty */
  uint32_t hmask;
  uint8_t *blob;     /* single backing allocation for all dsq + strings */
  QCM_CACHE_HIT *hit_pool;
} QCM_CACHE;

static void qcm_fill_cache_cfg(const CM_PIPELINE *pli, QCM_CACHE_CFG *c) {
  memset(c, 0, sizeof(*c));
  c->F1 = pli->F1; c->F2 = pli->F2; c->F3 = pli->F3; c->F4 = pli->F4; c->F5 = pli->F5; c->F6 = pli->F6;
  c->F1b = pli->F1b; c->F2b = pli->F2b; c->F3b = pli->F3b; c->F4b = pli->F4b; c->F5b = pli->F5b; c->F6env = pli->F6env;
  c->fcyk_beta = pli->fcyk_beta; c->final_beta = pli->final_beta;
  c->fcyk_tau = pli->fcyk_tau; c->final_tau = pli->final_tau; c->maxtau = pli->maxtau;
  c->rt1 = pli->rt1; c->rt2 = pli->rt2; c->rt3 = pli->rt3; c->wcx = pli->wcx; c->mxsize_limit = pli->mxsize_limit;
  c->seed = esl_randomness_GetSeed(pli->r);
  c->ns = pli->ns; c->do_wcx = pli->do_wcx; c->mxsize_set = pli->mxsize_set; c->do_reseeding = pli->do_reseeding;
  c->do_top = pli->do_top; c->do_bot = pli->do_bot;
  c->do_one_cmpass = pli->do_one_cmpass; c->do_one_cmpass_olap = pli->do_one_cmpass_olap; c->do_not_iterate = pli->do_not_iterate;
  c->do_max = pli->do_max; c->do_nohmm = pli->do_nohmm; c->do_mid = pli->do_mid; c->do_rfam = pli->do_rfam;
  c->do_msv = pli->do_msv; c->do_vit = pli->do_vit; c->do_fwd = pli->do_fwd; c->do_gfwd = pli->do_gfwd;
  c->do_edef = pli->do_edef; c->do_fcyk = pli->do_fcyk;
  c->do_msvbias = pli->do_msvbias; c->do_vitbias = pli->do_vitbias; c->do_fwdbias = pli->do_fwdbias;
  c->do_gfwdbias = pli->do_gfwdbias; c->do_edefbias = pli->do_edefbias;
  c->do_trunc_ends = pli->do_trunc_ends; c->do_trunc_any = pli->do_trunc_any; c->do_trunc_only = pli->do_trunc_only;
  c->do_trunc_5p_ends = pli->do_trunc_5p_ends; c->do_trunc_3p_ends = pli->do_trunc_3p_ends;
  c->do_fcykenv = pli->do_fcykenv; c->do_null2 = pli->do_null2; c->do_null3 = pli->do_null3;
  c->do_glocal_cm_always = pli->do_glocal_cm_always; c->do_glocal_cm_cur = pli->do_glocal_cm_cur; c->do_glocal_cm_sometimes = pli->do_glocal_cm_sometimes;
  c->fcyk_cm_search_opts = pli->fcyk_cm_search_opts; c->final_cm_search_opts = pli->final_cm_search_opts;
  c->fcyk_cm_exp_mode = pli->fcyk_cm_exp_mode; c->final_cm_exp_mode = pli->final_cm_exp_mode;
  c->cm_config_opts = pli->cm_config_opts; c->cm_align_opts = pli->cm_align_opts;
  c->maxW = pli->maxW; c->cmW = pli->cmW; c->clen = pli->clen;
  c->use_bit_cutoffs = pli->use_bit_cutoffs; c->by_E = pli->by_E;
  c->do_hmmonly_cur = pli->do_hmmonly_cur; c->do_trm_F3 = pli->do_trm_F3;
}

static void qcm_cache_destroy(QCM_CACHE *c) {
  if (!c) return;
  free(c->entries);
  free(c->htab);
  free(c->blob);
  free(c->hit_pool);
  free(c);
}

static void qcm_cache_save(const char *save_path, const char *cmfile, const char *dbfile,
                           const CM_PIPELINE *pli, ESL_ALPHABET *abc, const CM_TOPHITS *th)
{
  if (!save_path || !save_path[0] || !cmfile || !dbfile || strcmp(dbfile, "-") == 0) return;
  if (pli->do_hmmonly_cur || pli->do_trm_F3 || pli->be_verbose || !pli->do_reseeding || pli->use_bit_cutoffs) return;

  QCM_CACHE_HDR hdr;
  memset(&hdr, 0, sizeof(hdr));
  memcpy(hdr.magic, "QCMC0002", 8);
  hdr.endian = 0x01020304u;
  if (!qcm_sha256_file(cmfile, hdr.cm_sha256)) return;
  qcm_fill_cache_cfg(pli, &hdr.cfg);
  hdr.Z_save = pli->Z;
  hdr.T_save = pli->T;
  hdr.E_save = pli->E;

  ESL_SQFILE *sfp = NULL;
  if (esl_sqfile_OpenDigital(abc, dbfile, eslSQFILE_UNKNOWN, NULL, &sfp) != eslOK) return;

  char tmp_path[4096];
  snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", save_path, (long)getpid());
  FILE *fp = fopen(tmp_path, "wb");
  if (!fp) { esl_sqfile_Close(sfp); return; }
  if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); unlink(tmp_path); esl_sqfile_Close(sfp); return; }

  ESL_SQ *sq = esl_sq_CreateDigital(abc);
  int64_t seq_idx = 0;
  int64_t hi = 0;
  uint32_t n_written = 0;
  int ok = 1;

  while (ok && esl_sqio_Read(sfp, sq) == eslOK) {
    /* Advance hit cursor to seq_idx (th->hit is sorted by cm_idx, seq_idx after SortForOverlapRemoval) */
    while (hi < th->N && th->hit[hi]->seq_idx < seq_idx) hi++;
    int64_t h_start = hi;
    while (hi < th->N && th->hit[hi]->seq_idx == seq_idx) hi++;

    if (sq->n > 0 && sq->n <= CM_MAX_RESIDUE_COUNT) {
      uint32_t nh = 0;
      int all_ad = 1;
      for (int64_t k = h_start; k < hi; k++) {
        CM_HIT *h = th->hit[k];
        if (h->flags & CM_HIT_IS_REMOVED_DUPLICATE) continue;
        if (!h->ad) { all_ad = 0; break; }
        nh++;
      }
      if (all_ad) {
        uint64_t h1, h2;
        qcm_hash_seq(sq->dsq + 1, sq->n, &h1, &h2);
        uint32_t L32 = (uint32_t)sq->n;
        if (fwrite(&h1, 8, 1, fp) != 1 || fwrite(&h2, 8, 1, fp) != 1 ||
            fwrite(&L32, 4, 1, fp) != 1 || fwrite(&nh, 4, 1, fp) != 1 ||
            fwrite(sq->dsq + 1, 1, (size_t)L32, fp) != (size_t)L32) {
          ok = 0; break;
        }
        for (int64_t k = h_start; k < hi && ok; k++) {
          CM_HIT *h = th->hit[k];
          if (h->flags & CM_HIT_IS_REMOVED_DUPLICATE) continue;
          CM_ALIDISPLAY *ad = h->ad;
          QCM_CACHE_HIT_DISK d;
          memset(&d, 0, sizeof(d));
          d.clan_idx = h->clan_idx; d.pass_idx = h->pass_idx; d.in_rc = h->in_rc;
          d.root = h->root; d.mode = h->mode;
          d.srcL = h->srcL; d.start = h->start; d.stop = h->stop;
          d.score = h->score; d.bias = h->bias; d.pvalue = h->pvalue;
          d.has_evalue = h->has_evalue; d.hmmonly = h->hmmonly; d.glocal = h->glocal;
          d.ad_N = ad->N; d.ad_N_el = ad->N_el;
          d.cfrom_emit = ad->cfrom_emit; d.cto_emit = ad->cto_emit;
          d.cfrom_span = ad->cfrom_span; d.cto_span = ad->cto_span; d.clen = ad->clen;
          d.sqfrom = ad->sqfrom; d.sqto = ad->sqto;
          d.ad_sc = ad->sc; d.avgpp = ad->avgpp; d.gc = ad->gc; d.matrix_Mb = ad->matrix_Mb;
          d.tau = ad->tau; d.elapsed_secs = ad->elapsed_secs; d.ad_hmmonly = ad->hmmonly;
          const char *sp[13] = {
            ad->rfline, ad->ncline, ad->csline, ad->model, ad->mline, ad->aseq, ad->ppline,
            ad->aseq_el, ad->rfline_el, ad->ppline_el, ad->cmname, ad->cmacc, ad->cmdesc
          };
          for (int s = 0; s < 13; s++) d.slen[s] = sp[s] ? (int32_t)strlen(sp[s]) : -1;
          if (fwrite(&d, sizeof(d), 1, fp) != 1) { ok = 0; break; }
          for (int s = 0; s < 13; s++) {
            if (d.slen[s] >= 0 && fwrite(sp[s], 1, (size_t)d.slen[s] + 1, fp) != (size_t)d.slen[s] + 1) {
              ok = 0; break;
            }
          }
        }
        n_written++;
      }
    }
    esl_sq_Reuse(sq);
    seq_idx++;
  }
  esl_sq_Destroy(sq);
  esl_sqfile_Close(sfp);

  if (ok) {
    hdr.n_entries = n_written;
    if (fseek(fp, 0, SEEK_SET) != 0 || fwrite(&hdr, sizeof(hdr), 1, fp) != 1 || fflush(fp) != 0) ok = 0;
  }
  if (fclose(fp) != 0) ok = 0;
  if (ok) {
    if (rename(tmp_path, save_path) != 0) unlink(tmp_path);
  } else {
    unlink(tmp_path);
  }
}

static QCM_CACHE *qcm_cache_load(const char *load_path, const char *cmfile, const CM_PIPELINE *pli) {
  if (!load_path || !load_path[0] || !cmfile) return NULL;
  if (pli->do_hmmonly_cur || pli->do_trm_F3 || pli->be_verbose || !pli->do_reseeding || pli->use_bit_cutoffs) return NULL;

  struct stat st;
  if (stat(load_path, &st) != 0 || !S_ISREG(st.st_mode)) return NULL;
  int fd = open(load_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) return NULL;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { close(fd); return NULL; }
  FILE *fp = fdopen(fd, "rb");
  if (!fp) { close(fd); return NULL; }
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
  long fsize = ftell(fp);
  if (fsize < (long)sizeof(QCM_CACHE_HDR) || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }

  QCM_CACHE_HDR hdr;
  if (fread(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); return NULL; }
  if (memcmp(hdr.magic, "QCMC0002", 8) != 0 || hdr.endian != 0x01020304u || hdr.n_entries == 0) {
    fclose(fp); return NULL;
  }

  uint8_t cur_sha[32];
  if (!qcm_sha256_file(cmfile, cur_sha) || memcmp(hdr.cm_sha256, cur_sha, 32) != 0) {
    fclose(fp); return NULL;
  }
  QCM_CACHE_CFG cur_cfg;
  qcm_fill_cache_cfg(pli, &cur_cfg);
  if (memcmp(&hdr.cfg, &cur_cfg, sizeof(QCM_CACHE_CFG)) != 0) {
    fclose(fp); return NULL;
  }
  /* Strict threshold monotonicity check */
  if (pli->by_E) {
    if (pli->Z < hdr.Z_save || pli->E > hdr.E_save || pli->T < hdr.T_save) { fclose(fp); return NULL; }
  } else {
    if (pli->T < hdr.T_save) { fclose(fp); return NULL; }
  }

  size_t body_sz = (size_t)fsize - sizeof(QCM_CACHE_HDR);
  uint8_t *blob = (uint8_t *)malloc(body_sz ? body_sz : 1);
  if (!blob) { fclose(fp); return NULL; }
  if (body_sz > 0 && fread(blob, 1, body_sz, fp) != body_sz) { free(blob); fclose(fp); return NULL; }
  fclose(fp);

  /* First pass: validate bounds and count total hits */
  size_t pos = 0;
  size_t total_hits = 0;
  for (uint32_t i = 0; i < hdr.n_entries; i++) {
    if (pos + 24 > body_sz) { free(blob); return NULL; }
    uint32_t L32, nh;
    memcpy(&L32, blob + pos + 16, 4);
    memcpy(&nh,  blob + pos + 20, 4);
    pos += 24;
    if (pos + L32 > body_sz) { free(blob); return NULL; }
    pos += L32;
    total_hits += nh;
    for (uint32_t h = 0; h < nh; h++) {
      if (pos + sizeof(QCM_CACHE_HIT_DISK) > body_sz) { free(blob); return NULL; }
      QCM_CACHE_HIT_DISK d;
      memcpy(&d, blob + pos, sizeof(d));
      pos += sizeof(d);
      for (int s = 0; s < 13; s++) {
        if (d.slen[s] >= 0) {
          size_t sl = (size_t)d.slen[s] + 1;
          if (pos + sl > body_sz || blob[pos + d.slen[s]] != '\0') { free(blob); return NULL; }
          pos += sl;
        }
      }
    }
  }
  if (pos != body_sz) { free(blob); return NULL; }

  QCM_CACHE *c = (QCM_CACHE *)calloc(1, sizeof(QCM_CACHE));
  uint32_t hsz = 1;
  while (hsz < hdr.n_entries * 2u) hsz <<= 1;
  c->entries  = (QCM_CACHE_ENTRY *)calloc(hdr.n_entries, sizeof(QCM_CACHE_ENTRY));
  c->htab     = (uint32_t *)calloc(hsz, sizeof(uint32_t));
  c->hit_pool = (QCM_CACHE_HIT *)calloc(total_hits ? total_hits : 1, sizeof(QCM_CACHE_HIT));
  c->blob     = blob;
  c->n_entries = hdr.n_entries;
  c->hmask    = hsz - 1u;
  if (!c->entries || !c->htab || !c->hit_pool) { qcm_cache_destroy(c); return NULL; }

  /* Second pass: index entries into read-only hash table */
  pos = 0;
  size_t hcur = 0;
  for (uint32_t i = 0; i < hdr.n_entries; i++) {
    QCM_CACHE_ENTRY *e = &c->entries[i];
    memcpy(&e->h1,    blob + pos + 0,  8);
    memcpy(&e->h2,    blob + pos + 8,  8);
    memcpy(&e->L,     blob + pos + 16, 4);
    memcpy(&e->nhits, blob + pos + 20, 4);
    pos += 24;
    e->dsq = blob + pos;
    pos += e->L;
    e->hits = (e->nhits > 0) ? &c->hit_pool[hcur] : NULL;
    for (uint32_t h = 0; h < e->nhits; h++) {
      QCM_CACHE_HIT *ch = &c->hit_pool[hcur++];
      memcpy(&ch->meta, blob + pos, sizeof(QCM_CACHE_HIT_DISK));
      pos += sizeof(QCM_CACHE_HIT_DISK);
      for (int s = 0; s < 13; s++) {
        if (ch->meta.slen[s] >= 0) {
          ch->strs[s] = (char *)(blob + pos);
          pos += (size_t)ch->meta.slen[s] + 1;
        } else {
          ch->strs[s] = NULL;
        }
      }
    }
    uint32_t slot = (uint32_t)e->h1 & c->hmask;
    int dup = 0;
    while (c->htab[slot] != 0) {
      const QCM_CACHE_ENTRY *ex = &c->entries[c->htab[slot] - 1u];
      if (ex->h1 == e->h1 && ex->h2 == e->h2 && ex->L == e->L && memcmp(ex->dsq, e->dsq, e->L) == 0) {
        dup = 1; break;
      }
      slot = (slot + 1u) & c->hmask;
    }
    if (!dup) c->htab[slot] = i + 1u;
  }
  return c;
}

static CM_ALIDISPLAY *qcm_cache_materialize_ad(const QCM_CACHE_HIT *ch, const ESL_SQ *dbsq) {
  CM_ALIDISPLAY *ad = (CM_ALIDISPLAY *)calloc(1, sizeof(CM_ALIDISPLAY));
  if (!ad) return NULL;
  const QCM_CACHE_HIT_DISK *m = &ch->meta;
  ad->mem = NULL; ad->memsize = 0;
  ad->N = m->ad_N; ad->N_el = m->ad_N_el;
  ad->cfrom_emit = m->cfrom_emit; ad->cto_emit = m->cto_emit;
  ad->cfrom_span = m->cfrom_span; ad->cto_span = m->cto_span; ad->clen = m->clen;
  ad->sqfrom = m->sqfrom; ad->sqto = m->sqto;
  ad->sc = m->ad_sc; ad->avgpp = m->avgpp; ad->gc = m->gc; ad->matrix_Mb = m->matrix_Mb;
  ad->tau = m->tau; ad->elapsed_secs = m->elapsed_secs; ad->hmmonly = m->ad_hmmonly;

  char **dst[13] = {
    &ad->rfline, &ad->ncline, &ad->csline, &ad->model, &ad->mline, &ad->aseq, &ad->ppline,
    &ad->aseq_el, &ad->rfline_el, &ad->ppline_el, &ad->cmname, &ad->cmacc, &ad->cmdesc
  };
  for (int s = 0; s < 13; s++) {
    if (ch->strs[s]) {
      if (esl_strdup(ch->strs[s], m->slen[s], dst[s]) != eslOK) { cm_alidisplay_Destroy(ad); return NULL; }
    }
  }
  if (esl_strdup(dbsq->name, -1, &ad->sqname) != eslOK ||
      esl_strdup(dbsq->acc,  -1, &ad->sqacc)  != eslOK ||
      esl_strdup(dbsq->desc, -1, &ad->sqdesc) != eslOK) {
    cm_alidisplay_Destroy(ad); return NULL;
  }
  return ad;
}

/* Thread-safe read-only lookup & injection. Returns 1 on exact cache hit, 0 on miss. */
static int qcm_cache_try_inject(const QCM_CACHE *c, const ESL_SQ *dbsq, CM_PIPELINE *pli, CM_TOPHITS *th) {
  if (!c || dbsq->start != 1 || dbsq->n != dbsq->L || dbsq->C != 0 || dbsq->n <= 0 || dbsq->n > CM_MAX_RESIDUE_COUNT)
    return 0;
  uint64_t h1, h2;
  qcm_hash_seq(dbsq->dsq + 1, dbsq->n, &h1, &h2);
  uint32_t slot = (uint32_t)h1 & c->hmask;
  const QCM_CACHE_ENTRY *found = NULL;
  while (c->htab[slot] != 0) {
    const QCM_CACHE_ENTRY *e = &c->entries[c->htab[slot] - 1u];
    if (e->h1 == h1 && e->h2 == h2 && e->L == (uint32_t)dbsq->n && memcmp(e->dsq, dbsq->dsq + 1, (size_t)dbsq->n) == 0) {
      found = e; break;
    }
    slot = (slot + 1u) & c->hmask;
  }
  if (!found) return 0;

  for (uint32_t i = 0; i < found->nhits; i++) {
    const QCM_CACHE_HIT *ch = &found->hits[i];
    const QCM_CACHE_HIT_DISK *m = &ch->meta;
    if (m->score < (float)pli->T) continue;
    CM_HIT *h = NULL;
    if (cm_tophits_CreateNextHit(th, &h) != eslOK) cm_Fail("qcm_cache: out of memory");
    if (esl_strdup(dbsq->name, -1, &h->name) != eslOK) cm_Fail("qcm_cache: out of memory");
    h->acc  = (dbsq->acc[0]  != '\0') ? NULL : NULL;
    if (dbsq->acc[0]  != '\0' && esl_strdup(dbsq->acc,  -1, &h->acc)  != eslOK) cm_Fail("qcm_cache: out of memory");
    if (dbsq->desc[0] != '\0' && esl_strdup(dbsq->desc, -1, &h->desc) != eslOK) cm_Fail("qcm_cache: out of memory");
    h->cm_idx     = pli->cur_cm_idx;
    h->clan_idx   = pli->cur_clan_idx;
    h->seq_idx    = pli->cur_seq_idx;
    h->pass_idx   = m->pass_idx;
    h->srcL       = dbsq->L;
    h->start      = m->start;
    h->stop       = m->stop;
    h->in_rc      = m->in_rc;
    h->root       = m->root;
    h->mode       = m->mode;
    h->score      = m->score;
    h->bias       = m->bias;
    h->pvalue     = m->pvalue;
    h->evalue     = 0.0;
    h->has_evalue = m->has_evalue;
    h->hmmonly    = m->hmmonly;
    h->glocal     = m->glocal;
    h->flags      = 0;
    h->ad         = qcm_cache_materialize_ad(ch, dbsq);
    if (!h->ad) cm_Fail("qcm_cache: out of memory materializing ad");
  }
  return 1;
}
