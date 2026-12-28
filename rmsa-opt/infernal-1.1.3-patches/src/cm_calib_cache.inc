/* cm_calib_cache.inc — Hardened pure-CM calibration cache (opt-in via CMCALIB_CACHE_DIR).
 *
 * Security & strictness contract:
 *  - Enabled ONLY when CMCALIB_CACHE_DIR is non-empty, --seed != 0, not --forecast/--memreq,
 *    not --mpi, and no diagnostic score/histogram output files (--hfile/--sfile/--qqfile/--ffile/--xfile)
 *    are requested.
 *  - Cache key hashes the canonical post-cm_Configure CM read-set (both glocal & local)
 *    plus all calibration CLI/RNG parameters; explicitly excludes non-CM metadata
 *    (NAME, ACC, DESC, NSEQ, EFFN, CKSUM, EFP7GF, attached P7 filter HMM cm->fp7, COM, DATE).
 *  - On hit, only cfg->expAA[cmi][0..3] is populated; cmcalibrate's normal pass-2 rewrite
 *    preserves every target CM's own headers and fp7 HMM byte-for-byte.
 *  - Hardened I/O: stat + O_NONBLOCK open + fstat(S_ISREG + exact size + dev/ino match) +
 *    magic + key match + SHA-256 integrity trailer; atomic tmp + rename store; fail-soft.
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <sys/stat.h>
#include <unistd.h>

#define CMCC_MAGIC      "CMCC0001"
#define CMCC_REC_BYTES  264u  /* 8 magic + 32 key + 4*48 modes + 32 sha256 */

typedef struct {
  uint32_t state[8];
  uint64_t bitlen;
  uint8_t  data[64];
  size_t   datalen;
} CMCC_SHA256;

static const uint32_t cmcc_k[64] = {
  0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
  0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
  0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
  0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
  0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
  0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
  0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
  0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t cmcc_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void cmcc_sha256_transform(CMCC_SHA256 *ctx, const uint8_t d[64]) {
  uint32_t m[64], a, b, c, dd, e, f, g, h, t1, t2;
  for (int i = 0, j = 0; i < 16; ++i, j += 4)
    m[i] = ((uint32_t)d[j] << 24) | ((uint32_t)d[j+1] << 16) | ((uint32_t)d[j+2] << 8) | (uint32_t)d[j+3];
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = cmcc_rotr(m[i-15], 7) ^ cmcc_rotr(m[i-15], 18) ^ (m[i-15] >> 3);
    uint32_t s1 = cmcc_rotr(m[i-2], 17) ^ cmcc_rotr(m[i-2], 19)  ^ (m[i-2] >> 10);
    m[i] = m[i-16] + s0 + m[i-7] + s1;
  }
  a = ctx->state[0]; b = ctx->state[1]; c = ctx->state[2]; dd = ctx->state[3];
  e = ctx->state[4]; f = ctx->state[5]; g = ctx->state[6]; h  = ctx->state[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = cmcc_rotr(e, 6) ^ cmcc_rotr(e, 11) ^ cmcc_rotr(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    t1 = h + S1 + ch + cmcc_k[i] + m[i];
    uint32_t S0 = cmcc_rotr(a, 2) ^ cmcc_rotr(a, 13) ^ cmcc_rotr(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    t2 = S0 + maj;
    h = g; g = f; f = e; e = dd + t1; dd = c; c = b; b = a; a = t1 + t2;
  }
  ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += dd;
  ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void cmcc_sha256_init(CMCC_SHA256 *ctx) {
  ctx->datalen = 0; ctx->bitlen = 0;
  ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u; ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
  ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu; ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void cmcc_sha256_update(CMCC_SHA256 *ctx, const void *buf, size_t len) {
  const uint8_t *p = (const uint8_t *)buf;
  for (size_t i = 0; i < len; ++i) {
    ctx->data[ctx->datalen++] = p[i];
    if (ctx->datalen == 64) {
      cmcc_sha256_transform(ctx, ctx->data);
      ctx->bitlen += 512;
      ctx->datalen = 0;
    }
  }
}

static void cmcc_sha256_final(CMCC_SHA256 *ctx, uint8_t out[32]) {
  size_t i = ctx->datalen;
  if (i < 56) {
    ctx->data[i++] = 0x80;
    while (i < 56) ctx->data[i++] = 0;
  } else {
    ctx->data[i++] = 0x80;
    while (i < 64) ctx->data[i++] = 0;
    cmcc_sha256_transform(ctx, ctx->data);
    memset(ctx->data, 0, 56);
  }
  ctx->bitlen += (uint64_t)ctx->datalen * 8u;
  for (int j = 0; j < 8; ++j) ctx->data[63 - j] = (uint8_t)(ctx->bitlen >> (j * 8));
  cmcc_sha256_transform(ctx, ctx->data);
  for (int j = 0; j < 4; ++j)
    for (int k = 0; k < 8; ++k)
      out[j + k * 4] = (uint8_t)((ctx->state[k] >> (24 - j * 8)) & 0xffu);
}

static void cmcc_to_hex(const uint8_t d[32], char hex[65]) {
  static const char hx[] = "0123456789abcdef";
  for (int j = 0; j < 32; ++j) {
    hex[2 * j]     = hx[d[j] >> 4];
    hex[2 * j + 1] = hx[d[j] & 0xf];
  }
  hex[64] = '\0';
}

static inline void cmcc_hash_i32(CMCC_SHA256 *h, int32_t v) {
  cmcc_sha256_update(h, &v, sizeof(v));
}
static inline void cmcc_hash_f32(CMCC_SHA256 *h, float v) {
  if (v == 0.0f) v = 0.0f; /* normalize -0.0f */
  cmcc_sha256_update(h, &v, sizeof(v));
}
static inline void cmcc_hash_f64(CMCC_SHA256 *h, double v) {
  if (v == 0.0) v = 0.0;   /* normalize -0.0 */
  cmcc_sha256_update(h, &v, sizeof(v));
}

static void cmcc_hash_cm_configured(CMCC_SHA256 *h, const CM_t *cm) {
  int32_t hdr[10] = {
    cm->M, cm->clen, cm->nodes, cm->W, cm->W_setby,
    cm->abc->type, cm->abc->K, cm->abc->Kp,
    cm->config_opts, cm->search_opts
  };
  cmcc_sha256_update(h, hdr, sizeof(hdr));
  /* Mask flags to CM-scoring-relevant bits only (ignore CMH_FP7, CMH_EXPTAIL_STATS, etc.). */
  int32_t rel_flags = cm->flags & (CMH_BITS | CMH_LOCAL_BEGIN | CMH_LOCAL_END | CM_IS_CONFIGURED);
  cmcc_hash_i32(h, rel_flags);
  cmcc_hash_f32(h, cm->pbegin);
  cmcc_hash_f32(h, cm->pend);
  cmcc_hash_f32(h, cm->el_selfsc);
  cmcc_hash_f64(h, cm->beta_W);
  cmcc_hash_f32(h, cm->null3_omega);
  for (int a = 0; a < cm->abc->K; a++) cmcc_hash_f32(h, cm->null[a]);

  cmcc_sha256_update(h, cm->sttype,  (size_t)cm->M * sizeof(char));
  cmcc_sha256_update(h, cm->ndidx,   (size_t)cm->M * sizeof(int));
  cmcc_sha256_update(h, cm->stid,    (size_t)cm->M * sizeof(char));
  cmcc_sha256_update(h, cm->cfirst,  (size_t)cm->M * sizeof(int));
  cmcc_sha256_update(h, cm->cnum,    (size_t)cm->M * sizeof(int));
  cmcc_sha256_update(h, cm->plast,   (size_t)cm->M * sizeof(int));
  cmcc_sha256_update(h, cm->pnum,    (size_t)cm->M * sizeof(int));
  cmcc_sha256_update(h, cm->ndtype,  (size_t)cm->nodes * sizeof(char));
  cmcc_sha256_update(h, cm->nodemap, (size_t)cm->nodes * sizeof(int));

  for (int v = 0; v < cm->M; v++) {
    int cn = (cm->sttype[v] == B_st || cm->sttype[v] == E_st) ? 0 : cm->cnum[v];
    for (int x = 0; x < cn; x++) {
      cmcc_hash_f32(h, cm->t[v][x]);
      cmcc_hash_f32(h, cm->tsc[v][x]);
    }
    int ne = 0;
    if (cm->sttype[v] == MP_st) ne = cm->abc->K * cm->abc->K;
    else if (cm->sttype[v] == ML_st || cm->sttype[v] == MR_st ||
             cm->sttype[v] == IL_st || cm->sttype[v] == IR_st) ne = cm->abc->K;
    for (int x = 0; x < ne; x++) {
      cmcc_hash_f32(h, cm->e[v][x]);
      cmcc_hash_f32(h, cm->esc[v][x]);
    }
    cmcc_hash_f32(h, cm->begin[v]);
    cmcc_hash_f32(h, cm->beginsc[v]);
    cmcc_hash_f32(h, cm->end[v]);
    cmcc_hash_f32(h, cm->endsc[v]);
  }

  int32_t has_qdb = (cm->qdbinfo != NULL) ? 1 : 0;
  cmcc_hash_i32(h, has_qdb);
  if (cm->qdbinfo) {
    cmcc_hash_f64(h, cm->qdbinfo->beta1);
    cmcc_hash_f64(h, cm->qdbinfo->beta2);
    cmcc_hash_i32(h, cm->qdbinfo->setby);
    int32_t qmask = (cm->qdbinfo->dmin1 ? 1 : 0) | (cm->qdbinfo->dmax1 ? 2 : 0) |
                    (cm->qdbinfo->dmin2 ? 4 : 0) | (cm->qdbinfo->dmax2 ? 8 : 0);
    cmcc_hash_i32(h, qmask);
    if (cm->qdbinfo->dmin1) cmcc_sha256_update(h, cm->qdbinfo->dmin1, (size_t)cm->M * sizeof(int));
    if (cm->qdbinfo->dmax1) cmcc_sha256_update(h, cm->qdbinfo->dmax1, (size_t)cm->M * sizeof(int));
    if (cm->qdbinfo->dmin2) cmcc_sha256_update(h, cm->qdbinfo->dmin2, (size_t)cm->M * sizeof(int));
    if (cm->qdbinfo->dmax2) cmcc_sha256_update(h, cm->qdbinfo->dmax2, (size_t)cm->M * sizeof(int));
  }
}

static int cmcc_can_use(const ESL_GETOPTS *go, const struct cfg_s *cfg, const char **ret_dir) {
  const char *dir = getenv("CMCALIB_CACHE_DIR");
  if (!dir || !dir[0]) return 0;
  if (cfg->do_mpi) return 0;
  if (esl_opt_GetInteger(go, "--seed") == 0) return 0;
  if (esl_opt_IsUsed(go, "--forecast") || esl_opt_IsUsed(go, "--memreq")) return 0;
  if (cfg->hfp || cfg->sfp || cfg->qfp || cfg->ffp || cfg->xfp) return 0;
  if (ret_dir) *ret_dir = dir;
  return 1;
}

static void cmcc_compute_key(const ESL_GETOPTS *go, const struct cfg_s *cfg,
                             const CM_t *cm_glc, const CM_t *cm_loc,
                             uint8_t key32[32], char hex65[65]) {
  CMCC_SHA256 h;
  cmcc_sha256_init(&h);
  cmcc_sha256_update(&h, CMCC_MAGIC, 8);
  int32_t cli_i[7] = {
    cfg->N, cfg->L,
    (int32_t)esl_opt_GetInteger(go, "--seed"),
    (int32_t)esl_opt_GetBoolean(go, "--nonbanded"),
    (int32_t)esl_opt_GetBoolean(go, "--nonull3"),
    (int32_t)esl_opt_GetBoolean(go, "--random"),
    (int32_t)esl_opt_IsOn(go, "--tailp")
  };
  cmcc_sha256_update(&h, cli_i, sizeof(cli_i));
  cmcc_hash_f64(&h, esl_opt_GetReal(go, "--beta"));
  cmcc_hash_f32(&h, cfg->sc_cutoff);
  if (esl_opt_IsOn(go, "--tailp")) {
    cmcc_hash_f64(&h, esl_opt_GetReal(go, "--tailp"));
  } else {
    int32_t tn[2] = { (int32_t)esl_opt_GetInteger(go, "--gtailn"),
                      (int32_t)esl_opt_GetInteger(go, "--ltailn") };
    cmcc_sha256_update(&h, tn, sizeof(tn));
  }
  int32_t has_gc = (cfg->gc_freq != NULL) ? 1 : 0;
  cmcc_hash_i32(&h, has_gc);
  if (cfg->gc_freq) {
    for (int i = 0; i < GC_SEGMENTS; i++) cmcc_hash_f64(&h, cfg->gc_freq[i]);
  }
  int32_t has_dnull = (cfg->dnull != NULL) ? 1 : 0;
  cmcc_hash_i32(&h, has_dnull);
  if (cfg->dnull) {
    for (int a = 0; a < cm_glc->abc->K; a++) cmcc_hash_f64(&h, cfg->dnull[a]);
  }
  cmcc_hash_cm_configured(&h, cm_glc);
  cmcc_hash_cm_configured(&h, cm_loc);
  cmcc_sha256_final(&h, key32);
  cmcc_to_hex(key32, hex65);
}

static int cmcc_read_exact(int fd, uint8_t *buf, size_t n) {
  size_t got = 0;
  while (got < n) {
    ssize_t r = read(fd, buf + got, n - got);
    if (r < 0) {
      if (errno == EINTR) continue;
      return 0;
    }
    if (r == 0) return 0;
    got += (size_t)r;
  }
  return 1;
}

static int cmcc_write_exact(int fd, const uint8_t *buf, size_t n) {
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = write(fd, buf + sent, n - sent);
    if (w < 0) {
      if (errno == EINTR) continue;
      return 0;
    }
    sent += (size_t)w;
  }
  return 1;
}

static int cmcc_lookup(const char *dir, const uint8_t key32[32], const char hex65[65],
                       ExpInfo_t **expA_out) {
  char path[1200];
  int pn = snprintf(path, sizeof(path), "%s/%s.cmcc", dir, hex65);
  if (pn <= 0 || (size_t)pn >= sizeof(path)) return 0;

  struct stat st1, st2;
  if (stat(path, &st1) != 0) return 0;
  if (!S_ISREG(st1.st_mode) || st1.st_size != (off_t)CMCC_REC_BYTES) return 0;

  int fd = open(path, O_RDONLY | O_NONBLOCK);
  if (fd < 0) return 0;
  if (fstat(fd, &st2) != 0 || !S_ISREG(st2.st_mode) || st2.st_size != (off_t)CMCC_REC_BYTES ||
      st2.st_dev != st1.st_dev || st2.st_ino != st1.st_ino) {
    close(fd);
    return 0;
  }

  uint8_t buf[CMCC_REC_BYTES];
  int ok = cmcc_read_exact(fd, buf, CMCC_REC_BYTES);
  close(fd);
  if (!ok) return 0;

  if (memcmp(buf, CMCC_MAGIC, 8) != 0) return 0;
  if (memcmp(buf + 8, key32, 32) != 0) return 0;

  CMCC_SHA256 chk;
  uint8_t digest[32];
  cmcc_sha256_init(&chk);
  cmcc_sha256_update(&chk, buf, CMCC_REC_BYTES - 32u);
  cmcc_sha256_final(&chk, digest);
  if (memcmp(digest, buf + CMCC_REC_BYTES - 32u, 32) != 0) return 0;

  double lam[EXP_NMODES], mu_o[EXP_NMODES], mu_e[EXP_NMODES], dbs[EXP_NMODES], tp[EXP_NMODES];
  int32_t nr[EXP_NMODES], iv[EXP_NMODES];
  size_t off = 40;
  for (int em = 0; em < EXP_NMODES; em++) {
    memcpy(&lam[em],  buf + off, 8); off += 8;
    memcpy(&mu_o[em], buf + off, 8); off += 8;
    memcpy(&mu_e[em], buf + off, 8); off += 8;
    memcpy(&dbs[em],  buf + off, 8); off += 8;
    memcpy(&tp[em],   buf + off, 8); off += 8;
    memcpy(&nr[em],   buf + off, 4); off += 4;
    memcpy(&iv[em],   buf + off, 4); off += 4;
    if (iv[em] != 1 || !(lam[em] > 0.0) || !isfinite(lam[em]) || !isfinite(mu_o[em]) ||
        !isfinite(mu_e[em]) || !(dbs[em] > 0.0) || nr[em] <= 0 || !(tp[em] > 0.0 && tp[em] <= 1.0)) {
      return 0;
    }
  }
  for (int em = 0; em < EXP_NMODES; em++) {
    SetExpInfo(expA_out[em], lam[em], mu_o[em], dbs[em], (int)nr[em], tp[em]);
    expA_out[em]->mu_extrap = mu_e[em];
  }
  return 1;
}

static void cmcc_store(const char *dir, const uint8_t key32[32], const char hex65[65],
                       ExpInfo_t *const *expA_in) {
  if (mkdir(dir, 0755) != 0 && errno != EEXIST) return;
  char tmp_path[1280], dst_path[1200];
  int tn = snprintf(tmp_path, sizeof(tmp_path), "%s/%s.tmp.%ld", dir, hex65, (long)getpid());
  int dn = snprintf(dst_path, sizeof(dst_path), "%s/%s.cmcc", dir, hex65);
  if (tn <= 0 || (size_t)tn >= sizeof(tmp_path) || dn <= 0 || (size_t)dn >= sizeof(dst_path)) return;

  uint8_t buf[CMCC_REC_BYTES];
  memset(buf, 0, sizeof(buf));
  memcpy(buf, CMCC_MAGIC, 8);
  memcpy(buf + 8, key32, 32);
  size_t off = 40;
  for (int em = 0; em < EXP_NMODES; em++) {
    const ExpInfo_t *ei = expA_in[em];
    double lam = ei->lambda, mu_o = ei->mu_orig, mu_e = ei->mu_extrap;
    double dbs = ei->dbsize, tp = ei->tailp;
    int32_t nr = (int32_t)ei->nrandhits, iv = ei->is_valid ? 1 : 0;
    memcpy(buf + off, &lam,  8); off += 8;
    memcpy(buf + off, &mu_o, 8); off += 8;
    memcpy(buf + off, &mu_e, 8); off += 8;
    memcpy(buf + off, &dbs,  8); off += 8;
    memcpy(buf + off, &tp,   8); off += 8;
    memcpy(buf + off, &nr,   4); off += 4;
    memcpy(buf + off, &iv,   4); off += 4;
  }
  CMCC_SHA256 chk;
  cmcc_sha256_init(&chk);
  cmcc_sha256_update(&chk, buf, CMCC_REC_BYTES - 32u);
  cmcc_sha256_final(&chk, buf + CMCC_REC_BYTES - 32u);

  int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0644);
  if (fd < 0) return;
  int ok = cmcc_write_exact(fd, buf, CMCC_REC_BYTES);
  if (close(fd) != 0) ok = 0;
  if (!ok || rename(tmp_path, dst_path) != 0) {
    unlink(tmp_path);
  }
}
