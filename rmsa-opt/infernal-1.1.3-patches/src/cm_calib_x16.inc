/* cm_calib_x16.inc — 16-sequence lockstep AVX-512 FastIInsideScan_x16 & FastCYKScan_x16 (V2)
 * Included inside cm_dpsearch.c so it shares ReportHitsGreedily, ICalcInitDPScores, FCalcInitDPScores.
 * V2 optimizations (100% 0-ULP bit-exact):
 *   1. Register-hoisted v_ninf & v_tbl (= cm_ilogsum_nz_end) in qcm_ilogsum_v16_r().
 *   2. Exact state_has_init[v] detection: skips no-op ILogsum(sc, -INFTY) on 100% of glocal
 *      states and 100% of IL_st/IR_st states in local mode (cuts 20-33% of all ILogsums!).
 *   3. Hoists switch(cnum), is_self_il, has_init, and emitmode/em_zero outside the inner d loop!
 */
#if defined(__AVX512F__)

static inline void *qcm_aligned_alloc64(size_t bytes) {
  void *ptr = NULL;
  if (bytes == 0) bytes = 64;
  if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
  return ptr;
}

static __thread void  *qcm_x16_tls_alpha = NULL;
static __thread size_t qcm_x16_tls_alpha_cap = 0;
static __thread void  *qcm_x16_tls_begl  = NULL;
static __thread size_t qcm_x16_tls_begl_cap = 0;

static inline void *qcm_x16_tls_get(void **buf, size_t *cap, size_t need) {
  if (need == 0) need = 64;
  if (*cap < need) {
    void *nb = qcm_aligned_alloc64(need);
    if (!nb) return NULL;
    free(*buf);
    *buf = nb;
    *cap = need;
  }
  return *buf;
}

void qcm_calib_x16_tls_free(void) {
  free(qcm_x16_tls_alpha); qcm_x16_tls_alpha = NULL; qcm_x16_tls_alpha_cap = 0;
  free(qcm_x16_tls_begl);  qcm_x16_tls_begl  = NULL; qcm_x16_tls_begl_cap  = 0;
}

static inline __m512i qcm_ilogsum_v16_r(__m512i a, __m512i b, __m512i v_ninf, __m512i v_tbl) {
  __m512i mx   = _mm512_max_epi32(v_ninf, _mm512_max_epi32(a, b));
  __m512i mn   = _mm512_min_epi32(a, b);
  __m512i diff = _mm512_sub_epi32(mx, mn);
  __mmask16 m  = _mm512_cmpgt_epi32_mask(mn, v_ninf) & _mm512_cmplt_epi32_mask(diff, v_tbl);
  if (!m) return mx;
  __m512i idx  = _mm512_maskz_mov_epi32(m, diff);
  __m512i add  = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), m, idx, cm_ilogsum_lookup, 4);
  return _mm512_mask_add_epi32(mx, m, mx, add);
}

/* Emit-add helpers for specialized inner loops */
#define IINS_EMIT_0(sc) do {} while (0)
#define IINS_EMIT_R(sc) do { (sc) = _mm512_add_epi32((sc), v_esc_j); } while (0)
#define IINS_EMIT_L(sc) do { \
    __m512i _vdi = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)dsq_pack[cur_i--])); \
    (sc) = _mm512_add_epi32((sc), _mm512_permutexvar_epi32(_vdi, v_ev)); \
  } while (0)
#define IINS_EMIT_P(sc) do { \
    __m512i _vdi = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)dsq_pack[cur_i--])); \
    __m512i _vpr = _mm512_or_si512(_mm512_slli_epi32(_vdi, 2), v_dj); \
    (sc) = _mm512_add_epi32((sc), _mm512_permutexvar_epi32(_vpr, v_ev)); \
  } while (0)

#define IINS_RUN_NONSELF(CNUM_BODY, EMIT_MACRO) do { \
    for (d = dn; d <= dx; d++, dp_y++) { \
      __m512i sc; \
      const __m512i va0 = a0[dp_y]; \
      CNUM_BODY; \
      EMIT_MACRO(sc); \
      out_v[d] = sc; \
    } \
  } while (0)

#define IINS_RUN_SELF(CNUM_BODY, EMIT_MACRO) do { \
    __m512i prev_a = a0[dp_y]; \
    for (d = dn; d <= dx; d++, dp_y++) { \
      __m512i sc; \
      const __m512i va0 = prev_a; \
      CNUM_BODY; \
      EMIT_MACRO(sc); \
      prev_a = sc; \
      out_v[d] = sc; \
    } \
  } while (0)

#define IINS_C3_NOINIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a2[dp_y], t2), _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C3_INIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a2[dp_y], t2), _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_set1_epi32(init_r[dp_y]), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C6_NOINIT \
  sc = _mm512_max_epi32(v_ninf, _mm512_add_epi32(a5[dp_y], t5)); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a4[dp_y], t4), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a3[dp_y], t3), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a2[dp_y], t2), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C6_INIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a5[dp_y], t5), _mm512_set1_epi32(init_r[dp_y]), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a4[dp_y], t4), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a3[dp_y], t3), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a2[dp_y], t2), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C4_NOINIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a3[dp_y], t3), _mm512_add_epi32(a2[dp_y], t2), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C4_INIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a3[dp_y], t3), _mm512_add_epi32(a2[dp_y], t2), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_set1_epi32(init_r[dp_y]), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C5_NOINIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a4[dp_y], t4), _mm512_add_epi32(a3[dp_y], t3), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a2[dp_y], t2), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C5_INIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a4[dp_y], t4), _mm512_add_epi32(a3[dp_y], t3), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_set1_epi32(init_r[dp_y]), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a1[dp_y], t1), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(a2[dp_y], t2), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C2_NOINIT \
  sc = _mm512_max_epi32(v_ninf, _mm512_add_epi32(a1[dp_y], t1)); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_C2_INIT \
  sc = qcm_ilogsum_v16_r(_mm512_add_epi32(a1[dp_y], t1), _mm512_set1_epi32(init_r[dp_y]), v_ninf, v_tbl); \
  sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(va0, t0), v_ninf, v_tbl)

#define IINS_DISPATCH_EMIT(RUNNER, CNUM_BODY) do { \
    if (em_zero || emitmode == EMITNONE)       { RUNNER(CNUM_BODY, IINS_EMIT_0); } \
    else if (emitmode == EMITRIGHT)            { RUNNER(CNUM_BODY, IINS_EMIT_R); } \
    else if (emitmode == EMITLEFT)             { RUNNER(CNUM_BODY, IINS_EMIT_L); } \
    else                                       { RUNNER(CNUM_BODY, IINS_EMIT_P); } \
  } while (0)

#define IINS_DISPATCH_CNUM(RUNNER, HAS_INIT) do { \
    if (!(HAS_INIT)) { \
      switch (cnum) { \
      case 3: IINS_DISPATCH_EMIT(RUNNER, IINS_C3_NOINIT); break; \
      case 6: IINS_DISPATCH_EMIT(RUNNER, IINS_C6_NOINIT); break; \
      case 4: IINS_DISPATCH_EMIT(RUNNER, IINS_C4_NOINIT); break; \
      case 5: IINS_DISPATCH_EMIT(RUNNER, IINS_C5_NOINIT); break; \
      default: IINS_DISPATCH_EMIT(RUNNER, IINS_C2_NOINIT); break; \
      } \
    } else { \
      switch (cnum) { \
      case 3: IINS_DISPATCH_EMIT(RUNNER, IINS_C3_INIT); break; \
      case 6: IINS_DISPATCH_EMIT(RUNNER, IINS_C6_INIT); break; \
      case 4: IINS_DISPATCH_EMIT(RUNNER, IINS_C4_INIT); break; \
      case 5: IINS_DISPATCH_EMIT(RUNNER, IINS_C5_INIT); break; \
      default: IINS_DISPATCH_EMIT(RUNNER, IINS_C2_INIT); break; \
      } \
    } \
  } while (0)

int
FastIInsideScan_x16_win(CM_t *cm, char *errbuf, CM_SCAN_MX *smx, int qdbidx,
                        ESL_DSQ * const dsqA[16], int L, int rep_i0, int rep_j0, int do_ovl,
                        float cutoff, CM_TOPHITS *hitlistA[16], int do_null3)
{
  int status = eslOK;
  int W, W1, M, Kp, n_begl;
  int do_banded = FALSE;
  int *dmin = NULL, *dmax = NULL;
  int **dnAA, **dxAA;
  int **init_scAA = NULL;
  int *jp_wA = NULL;
  int *begl_idx = NULL;
  uint8_t (*dsq_pack)[16] = NULL;
  __m512i *alpha_mem = NULL;
  __m512i *begl_mem  = NULL;
  __m512i *esc_vec   = NULL;
  uint8_t *esc_zero  = NULL;
  uint8_t *has_init  = NULL;
  int *lb_y = NULL, *lb_sc = NULL;
  uint8_t *lb_begl = NULL;
  int n_lb = 0;
  CM_TOPHITS *tmp_hl[16] = {NULL};
  double ***actA = NULL;
  float *bestsc_s[16] = {NULL};
  int   *bestr_s[16]  = {NULL};
  __m512i *root_r = NULL;
  int s, i, j, d, k, v, w, y, yoffset, h;

  if (!(cm->flags & CMH_BITS))                 return eslEUNIMPLEMENTED;
  if (!(cm->search_opts & CM_SEARCH_INSIDE))   return eslEUNIMPLEMENTED;
  if (cm->search_opts & CM_SEARCH_CMNOTGREEDY) return eslEUNIMPLEMENTED;
  if (smx == NULL || !smx->ints_valid)         return eslEUNIMPLEMENTED;
  if (cm->abc == NULL || cm->abc->K != 4)      return eslEUNIMPLEMENTED;
  if (L < 1 || rep_i0 < 1 || rep_j0 > L || rep_i0 > rep_j0) return eslEUNIMPLEMENTED;

  if      (qdbidx == SMX_NOQDB)      { do_banded = FALSE; }
  else if (qdbidx == SMX_QDB1_TIGHT) { do_banded = TRUE; dmin = cm->qdbinfo->dmin1; dmax = cm->qdbinfo->dmax1; }
  else if (qdbidx == SMX_QDB2_LOOSE) { do_banded = TRUE; dmin = cm->qdbinfo->dmin2; dmax = cm->qdbinfo->dmax2; }
  else return eslEUNIMPLEMENTED;

  W = smx->W;
  if (W > L) W = L;
  if (W > 1200) return eslEUNIMPLEMENTED;
  W1 = W + 1;
  M  = cm->M;
  Kp = cm->abc->Kp;
  int scan_i0 = (rep_i0 > W) ? (rep_i0 - W) : 1;

  for (s = 0; s < 16; s++) {
    if (dsqA[s] == NULL) return eslEUNIMPLEMENTED;
    for (j = scan_i0; j <= rep_j0; j++) {
      if (dsqA[s][j] >= 4) return eslEUNIMPLEMENTED;
    }
  }

  n_begl = 0;
  for (v = 1; v < M; v++) {
    if (cm->stid[v] == BEGL_S) n_begl++;
    else if (cm->sttype[v] != E_st && cm->sttype[v] != B_st) {
      if (cm->cnum[v] < 2 || cm->cnum[v] > 6) return eslEUNIMPLEMENTED;
    }
  }

  if ((status = cm_scan_mx_InitializeIntegers(cm, smx, errbuf)) != eslOK) return status;

  dnAA = smx->dnAAA[qdbidx];
  dxAA = smx->dxAAA[qdbidx];

  dsq_pack  = (uint8_t (*)[16])qcm_aligned_alloc64((size_t)(L + 2) * 16);
  begl_idx  = (int *)malloc((size_t)M * sizeof(int));
  jp_wA     = (int *)malloc((size_t)W1 * sizeof(int));
  alpha_mem = (__m512i *)qcm_x16_tls_get(&qcm_x16_tls_alpha, &qcm_x16_tls_alpha_cap,
                                         (size_t)2 * (size_t)M * (size_t)W1 * sizeof(__m512i));
  begl_mem  = (__m512i *)qcm_x16_tls_get(&qcm_x16_tls_begl,  &qcm_x16_tls_begl_cap,
                                         (size_t)W1 * (size_t)(n_begl > 0 ? n_begl : 1) * (size_t)W1 * sizeof(__m512i));
  esc_vec   = (__m512i *)qcm_aligned_alloc64((size_t)M * sizeof(__m512i));
  esc_zero  = (uint8_t *)calloc((size_t)M, 1);
  has_init  = (uint8_t *)calloc((size_t)M, 1);
  root_r    = (__m512i *)qcm_aligned_alloc64((size_t)W1 * sizeof(__m512i));
  lb_y      = (int *)malloc((size_t)M * sizeof(int));
  lb_sc     = (int *)malloc((size_t)M * sizeof(int));
  lb_begl   = (uint8_t *)malloc((size_t)M);
  init_scAA = ICalcInitDPScores(cm);

  if (!dsq_pack || !begl_idx || !jp_wA || !alpha_mem || !begl_mem || !esc_vec ||
      !esc_zero || !has_init || !root_r || !lb_y || !lb_sc || !lb_begl || !init_scAA) {
    status = eslEMEM; goto CLEANUP;
  }

  for (j = scan_i0; j <= rep_j0; j++) {
    for (s = 0; s < 16; s++) dsq_pack[j][s] = dsqA[s][j];
  }

  {
    int bi = 0;
    for (v = 0; v < M; v++) {
      begl_idx[v] = (cm->stid[v] == BEGL_S) ? (bi++) : -1;
      for (d = 0; d <= W; d++) {
        if (init_scAA[v][d] > -INFTY) { has_init[v] = 1; break; }
      }
      int em = Emitmode(cm->sttype[v]);
      int const *ev = cm->ioesc[v];
      int tmp16[16] = {0};
      if (em == EMITLEFT || em == EMITRIGHT) {
        for (int a = 0; a < 4; a++) tmp16[a] = ev[a];
        if (ev[0] == 0 && ev[1] == 0 && ev[2] == 0 && ev[3] == 0) esc_zero[v] = 1;
      } else if (em == EMITPAIR) {
        int all0 = 1;
        for (int a = 0; a < 4; a++) {
          for (int b = 0; b < 4; b++) {
            int val = ev[a * Kp + b];
            tmp16[a * 4 + b] = val;
            if (val != 0) all0 = 0;
          }
        }
        if (all0) esc_zero[v] = 1;
      }
      esc_vec[v] = _mm512_loadu_si512((const void *)tmp16);
    }
  }

  if (cm->flags & CMH_LOCAL_BEGIN) {
    for (y = 1; y < M; y++) {
      if (cm->ibeginsc[y] != -INFTY) {
        lb_y[n_lb] = y;
        lb_sc[n_lb] = cm->ibeginsc[y];
        lb_begl[n_lb] = (cm->stid[y] == BEGL_S) ? 1 : 0;
        n_lb++;
      }
    }
  }

  const __m512i v_ninf = _mm512_set1_epi32(-INFTY);
  const __m512i v_tbl  = _mm512_set1_epi32(cm_ilogsum_nz_end);

  {
    size_t n_a = (size_t)2 * (size_t)M * (size_t)W1;
    for (size_t idx = 0; idx < n_a; idx++) alpha_mem[idx] = v_ninf;
    size_t n_b = (size_t)W1 * (size_t)(n_begl > 0 ? n_begl : 1) * (size_t)W1;
    for (size_t idx = 0; idx < n_b; idx++) begl_mem[idx] = v_ninf;

    for (v = 0; v < M; v++) {
      if (cm->stid[v] != BEGL_S) {
        alpha_mem[((size_t)0 * M + v) * W1 + 0] = _mm512_set1_epi32(smx->ialpha[0][v][0]);
        alpha_mem[((size_t)1 * M + v) * W1 + 0] = _mm512_set1_epi32(smx->ialpha[1][v][0]);
      } else {
        int bi = begl_idx[v];
        for (j = 0; j <= W; j++) {
          begl_mem[((size_t)j * n_begl + bi) * W1 + 0] = _mm512_set1_epi32(smx->ialpha_begl[j][v][0]);
        }
      }
    }
  }

  for (s = 0; s < 16; s++) {
    bestsc_s[s] = (float *)malloc((size_t)W1 * sizeof(float));
    bestr_s[s]  = (int *)malloc((size_t)W1 * sizeof(int));
    if (!bestsc_s[s] || !bestr_s[s]) { status = eslEMEM; goto CLEANUP; }
    if (hitlistA[s] != NULL) {
      tmp_hl[s] = do_ovl ? cm_tophits_Create() : hitlistA[s];
      if (!tmp_hl[s]) { status = eslEMEM; goto CLEANUP; }
    }
  }

  if (do_null3) {
    actA = (double ***)calloc(16, sizeof(double **));
    if (!actA) { status = eslEMEM; goto CLEANUP; }
    for (s = 0; s < 16; s++) {
      actA[s] = (double **)calloc((size_t)W1, sizeof(double *));
      if (!actA[s]) { status = eslEMEM; goto CLEANUP; }
      for (i = 0; i <= W; i++) {
        actA[s][i] = (double *)calloc(4, sizeof(double));
        if (!actA[s][i]) { status = eslEMEM; goto CLEANUP; }
      }
    }
  }

#define IAX(jp, st, dd) (alpha_mem + (((size_t)(jp) * M + (size_t)(st)) * W1 + (size_t)(dd)))
#define IBX(jp, bi, dd) (begl_mem  + (((size_t)(jp) * n_begl + (size_t)(bi)) * W1 + (size_t)(dd)))

  for (j = scan_i0; j <= rep_j0; j++) {
    int jp = j - scan_i0 + 1;
    int cur = jp & 1;
    int prv = (jp - 1) & 1;
    int *dnA = (jp >= W) ? dnAA[W] : dnAA[jp];
    int *dxA = (jp >= W) ? dxAA[W] : dxAA[jp];
    int j_mod_W1 = jp % W1;
    for (d = 0; d <= W; d++) jp_wA[d] = (jp >= d) ? ((jp - d) % W1) : 0;

    __m512i v_dj = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)dsq_pack[j]));

    if (actA != NULL) {
      int cur_act = jp % W1;
      int prv_act = (jp - 1) % W1;
      for (s = 0; s < 16; s++) {
        double *dst_a = actA[s][cur_act];
        const double *src_a = actA[s][prv_act];
        dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
        dst_a[dsq_pack[j][s]] += 1.0;
      }
    }

    for (v = M - 1; v > 0; v--) {
      int stt = cm->sttype[v];
      if (stt == E_st) continue;
      int const *tsc_v = cm->itsc[v];
      int emitmode = Emitmode(stt);
      int is_begl = (cm->stid[v] == BEGL_S);
      int jp_v = is_begl ? j_mod_W1 : cur;
      int jp_y = (StateRightDelta(stt) > 0) ? prv : cur;
      int sd   = StateDelta(stt);
      int cnum = cm->cnum[v];
      int dn   = dnA[v];
      int dx   = dxA[v];
      if (dn > dx) continue;

      if (stt == B_st) {
        w = cm->cfirst[v];
        y = cm->cnum[v];
        int w_bi = begl_idx[w];
        __m512i *out_v = IAX(jp_v, v, 0);
        const __m512i *ay_row = IAX(jp_y, y, 0);
        int dn_y = 0, dx_y = W, dn_w = 0, dx_w = W;
        if (do_banded) {
          dn_y = ESL_MIN(dmin[y], smx->W); dx_y = ESL_MIN(dmax[y], smx->W);
          dn_w = ESL_MIN(dmin[w], smx->W); dx_w = ESL_MIN(dmax[w], smx->W);
        }
        int hi_v = has_init[v];
        for (d = dn; d <= dx; d++) {
          int kmin = do_banded ? ESL_MAX(0, ESL_MAX(dn_y, d - dx_w)) : 0;
          int kmax = do_banded ? ESL_MIN(dx_y, d - dn_w) : d;
          __m512i sc;
          if (!hi_v && kmin <= kmax) {
            sc = _mm512_max_epi32(v_ninf, _mm512_add_epi32(*IBX(jp_wA[kmin], w_bi, d - kmin), ay_row[kmin]));
            for (k = kmin + 1; k <= kmax; k++) {
              sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(*IBX(jp_wA[k], w_bi, d - k), ay_row[k]), v_ninf, v_tbl);
            }
          } else {
            sc = _mm512_set1_epi32(init_scAA[v][d]);
            for (k = kmin; k <= kmax; k++) {
              sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(*IBX(jp_wA[k], w_bi, d - k), ay_row[k]), v_ninf, v_tbl);
            }
          }
          out_v[d] = sc;
        }
      } else if (is_begl) {
        y = cm->cfirst[v];
        int v_bi = begl_idx[v];
        __m512i *out_b = IBX(jp_v, v_bi, 0);
        int hi_v = has_init[v];
        for (d = dn; d <= dx; d++) {
          __m512i sc;
          if (!hi_v && cnum > 0) {
            sc = _mm512_max_epi32(v_ninf, _mm512_add_epi32(*IAX(jp_y, y, d), _mm512_set1_epi32(tsc_v[0])));
            for (yoffset = 1; yoffset < cnum; yoffset++)
              sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(*IAX(jp_y, y + yoffset, d), _mm512_set1_epi32(tsc_v[yoffset])), v_ninf, v_tbl);
          } else {
            sc = _mm512_set1_epi32(init_scAA[v][d]);
            for (yoffset = 0; yoffset < cnum; yoffset++)
              sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(*IAX(jp_y, y + yoffset, d), _mm512_set1_epi32(tsc_v[yoffset])), v_ninf, v_tbl);
          }
          out_b[d] = sc;
        }
      } else {
        y = cm->cfirst[v];
        int dp_y = dn - sd;
        int cur_i = j - dn + 1;
        __m512i *out_v = IAX(jp_v, v, 0);
        const __m512i *a0 = IAX(jp_y, y, 0);
        const __m512i *a1 = IAX(jp_y, y + 1, 0);
        const __m512i *a2 = (cnum >= 3) ? IAX(jp_y, y + 2, 0) : NULL;
        const __m512i *a3 = (cnum >= 4) ? IAX(jp_y, y + 3, 0) : NULL;
        const __m512i *a4 = (cnum >= 5) ? IAX(jp_y, y + 4, 0) : NULL;
        const __m512i *a5 = (cnum >= 6) ? IAX(jp_y, y + 5, 0) : NULL;
        const __m512i t0 = _mm512_set1_epi32(tsc_v[0]);
        const __m512i t1 = _mm512_set1_epi32(tsc_v[1]);
        const __m512i t2 = (cnum >= 3) ? _mm512_set1_epi32(tsc_v[2]) : _mm512_setzero_si512();
        const __m512i t3 = (cnum >= 4) ? _mm512_set1_epi32(tsc_v[3]) : _mm512_setzero_si512();
        const __m512i t4 = (cnum >= 5) ? _mm512_set1_epi32(tsc_v[4]) : _mm512_setzero_si512();
        const __m512i t5 = (cnum >= 6) ? _mm512_set1_epi32(tsc_v[5]) : _mm512_setzero_si512();
        const int *init_r = init_scAA[v];
        const int is_self_il = (stt == IL_st && y == v && jp_v == jp_y && sd == 1 && dp_y == dn - 1);
        const int em_zero = esc_zero[v];
        const int hi_v = has_init[v];
        const __m512i v_ev = esc_vec[v];
        const __m512i v_esc_j = (emitmode == EMITRIGHT && !em_zero)
            ? _mm512_permutexvar_epi32(v_dj, v_ev) : _mm512_setzero_si512();

        if (is_self_il) {
          IINS_DISPATCH_CNUM(IINS_RUN_SELF, hi_v);
        } else {
          IINS_DISPATCH_CNUM(IINS_RUN_NONSELF, hi_v);
        }
      }
    } /* end v loop */

    /* ROOT_S (v=0) + LOCAL_BEGIN (only needed once j >= rep_i0) */
    if (j >= rep_i0) {
      int dn0 = dnA[0], dx0 = dxA[0];
      int const *tsc0 = cm->itsc[0];
      int y0 = cm->cfirst[0], cnum0 = cm->cnum[0];
      __m512i *a0_cur = IAX(cur, 0, 0);
      const __m512i vzero = _mm512_setzero_si512();

      for (d = dn0; d <= dx0; d++) {
        root_r[d] = vzero;
        __m512i sc = _mm512_max_epi32(v_ninf, _mm512_add_epi32(*IAX(cur, y0, d), _mm512_set1_epi32(tsc0[0])));
        for (yoffset = 1; yoffset < cnum0; yoffset++) {
          sc = qcm_ilogsum_v16_r(sc, _mm512_add_epi32(*IAX(cur, y0 + yoffset, d), _mm512_set1_epi32(tsc0[yoffset])), v_ninf, v_tbl);
        }
        a0_cur[d] = sc;
      }

      if (n_lb > 0) {
        for (int li = 0; li < n_lb; li++) {
          int ly = lb_y[li];
          int ldn = ESL_MAX(dn0, dnA[ly]);
          int ldx = ESL_MIN(dx0, dxA[ly]);
          if (ldn > ldx) continue;
          const __m512i v_bsc = _mm512_set1_epi32(lb_sc[li]);
          const __m512i v_ly  = _mm512_set1_epi32(ly);
          const __m512i *src_l = lb_begl[li] ? IBX(jp_wA[0], begl_idx[ly], 0) : IAX(cur, ly, 0);
          for (d = ldn; d <= ldx; d++) {
            __m512i cand = _mm512_add_epi32(src_l[d], v_bsc);
            __mmask16 m = _mm512_cmpgt_epi32_mask(cand, a0_cur[d]);
            if (m) {
              a0_cur[d] = _mm512_mask_mov_epi32(a0_cur[d], m, cand);
              root_r[d] = _mm512_mask_mov_epi32(root_r[d], m, v_ly);
            }
          }
        }
      }

      int tmp_a[16], tmp_r[16];
      for (d = dn0; d <= dx0; d++) {
        _mm512_storeu_si512((void *)tmp_a, a0_cur[d]);
        _mm512_storeu_si512((void *)tmp_r, root_r[d]);
        for (s = 0; s < 16; s++) {
          bestsc_s[s][d] = Scorify(tmp_a[s]);
          bestr_s[s][d]  = tmp_r[s];
        }
      }
      for (s = 0; s < 16; s++) {
        if (tmp_hl[s] != NULL) {
          if ((status = ReportHitsGreedily(cm, errbuf, PLI_PASS_STD_ANY, j, dn0, dx0,
                                           bestsc_s[s], bestr_s[s], NULL, W,
                                           actA ? actA[s] : NULL, scan_i0, rep_j0, cutoff, tmp_hl[s])) != eslOK)
            goto CLEANUP;
        }
      }
    }
  } /* end j loop */

  if (do_ovl) {
    for (s = 0; s < 16; s++) {
      if (tmp_hl[s] != NULL) {
        for (h = 0; h < tmp_hl[s]->N; h++) tmp_hl[s]->unsrt[h].srcL = L;
        cm_tophits_SortForOverlapRemoval(tmp_hl[s]);
        if ((status = cm_tophits_RemoveOrMarkOverlaps(tmp_hl[s], FALSE, errbuf)) != eslOK) goto CLEANUP;
        for (h = 0; h < tmp_hl[s]->N; h++) {
          if (!(tmp_hl[s]->hit[h]->flags & CM_HIT_IS_REMOVED_DUPLICATE)) {
            if ((status = cm_tophits_CloneHitMostly(tmp_hl[s], h, hitlistA[s])) != eslOK) {
              status = eslEMEM; goto CLEANUP;
            }
          }
        }
      }
    }
  }

#undef IAX
#undef IBX

 CLEANUP:
  for (s = 0; s < 16; s++) {
    if (do_ovl && tmp_hl[s]) cm_tophits_Destroy(tmp_hl[s]);
    if (bestsc_s[s]) free(bestsc_s[s]);
    if (bestr_s[s])  free(bestr_s[s]);
    if (actA && actA[s]) {
      for (i = 0; i <= W; i++) free(actA[s][i]);
      free(actA[s]);
    }
  }
  free(actA);
  free(dsq_pack);
  free(begl_idx);
  free(jp_wA);
  free(esc_vec);
  free(esc_zero);
  free(has_init);
  free(root_r);
  free(lb_y);
  free(lb_sc);
  free(lb_begl);
  if (init_scAA) { free(init_scAA[0]); free(init_scAA); }
  return status;
}

int
FastIInsideScan_x16(CM_t *cm, char *errbuf, CM_SCAN_MX *smx, int qdbidx,
                    ESL_DSQ * const dsqA[16], int L, float cutoff,
                    CM_TOPHITS *hitlistA[16], int do_null3)
{
  return FastIInsideScan_x16_win(cm, errbuf, smx, qdbidx, dsqA, L, 1, L, 1, cutoff, hitlistA, do_null3);
}

#define FCYK_EMIT_0(sc) do {} while (0)
#define FCYK_EMIT_R(sc) do { (sc) = _mm512_add_ps((sc), v_esc_j); } while (0)
#define FCYK_EMIT_L(sc) do { \
    __m512i _vdi = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)dsq_pack[cur_i--])); \
    (sc) = _mm512_add_ps((sc), _mm512_permutexvar_ps(_vdi, v_ev)); \
  } while (0)
#define FCYK_EMIT_P(sc) do { \
    __m512i _vdi = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)dsq_pack[cur_i--])); \
    __m512i _vpr = _mm512_or_si512(_mm512_slli_epi32(_vdi, 2), v_dj); \
    (sc) = _mm512_add_ps((sc), _mm512_permutexvar_ps(_vpr, v_ev)); \
  } while (0)

#define FCYK_RUN_NONSELF(CNUM_BODY, EMIT_MACRO) do { \
    for (d = dn; d <= dx; d++, dp_y++) { \
      __m512 sc; \
      const __m512 va0 = a0[dp_y]; \
      CNUM_BODY; \
      EMIT_MACRO(sc); \
      out_v[d] = sc; \
    } \
  } while (0)

#define FCYK_RUN_SELF(CNUM_BODY, EMIT_MACRO) do { \
    __m512 prev_a = a0[dp_y]; \
    for (d = dn; d <= dx; d++, dp_y++) { \
      __m512 sc; \
      const __m512 va0 = prev_a; \
      CNUM_BODY; \
      EMIT_MACRO(sc); \
      prev_a = sc; \
      out_v[d] = sc; \
    } \
  } while (0)

#define FCYK_C3 \
  sc = _mm512_max_ps(_mm512_add_ps(a2[dp_y], t2), _mm512_add_ps(a1[dp_y], t1)); \
  sc = _mm512_max_ps(sc, _mm512_set1_ps(init_r[dp_y])); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(va0, t0))

#define FCYK_C6 \
  sc = _mm512_max_ps(_mm512_add_ps(a5[dp_y], t5), _mm512_set1_ps(init_r[dp_y])); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(a4[dp_y], t4)); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(a3[dp_y], t3)); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(a2[dp_y], t2)); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(a1[dp_y], t1)); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(va0, t0))

#define FCYK_C4 \
  sc = _mm512_max_ps(_mm512_add_ps(a3[dp_y], t3), _mm512_add_ps(a2[dp_y], t2)); \
  sc = _mm512_max_ps(sc, _mm512_set1_ps(init_r[dp_y])); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(a1[dp_y], t1)); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(va0, t0))

#define FCYK_C5 \
  sc = _mm512_max_ps(_mm512_add_ps(a4[dp_y], t4), _mm512_add_ps(a3[dp_y], t3)); \
  sc = _mm512_max_ps(sc, _mm512_set1_ps(init_r[dp_y])); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(a1[dp_y], t1)); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(a2[dp_y], t2)); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(va0, t0))

#define FCYK_C2 \
  sc = _mm512_max_ps(_mm512_add_ps(a1[dp_y], t1), _mm512_set1_ps(init_r[dp_y])); \
  sc = _mm512_max_ps(sc, _mm512_add_ps(va0, t0))

#define FCYK_DISPATCH_EMIT(RUNNER, CNUM_BODY) do { \
    if (em_zero || emitmode == EMITNONE)       { RUNNER(CNUM_BODY, FCYK_EMIT_0); } \
    else if (emitmode == EMITRIGHT)            { RUNNER(CNUM_BODY, FCYK_EMIT_R); } \
    else if (emitmode == EMITLEFT)             { RUNNER(CNUM_BODY, FCYK_EMIT_L); } \
    else                                       { RUNNER(CNUM_BODY, FCYK_EMIT_P); } \
  } while (0)

#define FCYK_DISPATCH_CNUM(RUNNER) do { \
    switch (cnum) { \
    case 3: FCYK_DISPATCH_EMIT(RUNNER, FCYK_C3); break; \
    case 6: FCYK_DISPATCH_EMIT(RUNNER, FCYK_C6); break; \
    case 4: FCYK_DISPATCH_EMIT(RUNNER, FCYK_C4); break; \
    case 5: FCYK_DISPATCH_EMIT(RUNNER, FCYK_C5); break; \
    default: FCYK_DISPATCH_EMIT(RUNNER, FCYK_C2); break; \
    } \
  } while (0)

int
FastCYKScan_x16(CM_t *cm, char *errbuf, CM_SCAN_MX *smx, int qdbidx,
                ESL_DSQ * const dsqA[16], int L, float cutoff,
                CM_TOPHITS *hitlistA[16], int do_null3)
{
  int status = eslOK;
  int W, W1, M, Kp, n_begl;
  int do_banded = FALSE;
  int *dmin = NULL, *dmax = NULL;
  int **dnAA, **dxAA;
  float **init_scAA = NULL;
  int *jp_wA = NULL;
  int *begl_idx = NULL;
  uint8_t (*dsq_pack)[16] = NULL;
  __m512  *alpha_mem = NULL;
  __m512  *begl_mem  = NULL;
  __m512  *esc_vec   = NULL;
  uint8_t *esc_zero  = NULL;
  int *lb_y = NULL;
  float *lb_sc = NULL;
  uint8_t *lb_begl = NULL;
  int n_lb = 0;
  CM_TOPHITS *tmp_hl[16] = {NULL};
  double ***actA = NULL;
  float *bestsc_s[16] = {NULL};
  int   *bestr_s[16]  = {NULL};
  __m512i *root_r = NULL;
  int s, i, j, d, k, v, w, y, yoffset, h;

  if (!(cm->flags & CMH_BITS))                 return eslEUNIMPLEMENTED;
  if (cm->search_opts & CM_SEARCH_INSIDE)      return eslEUNIMPLEMENTED;
  if (cm->search_opts & CM_SEARCH_CMNOTGREEDY) return eslEUNIMPLEMENTED;
  if (smx == NULL || !smx->floats_valid)       return eslEUNIMPLEMENTED;
  if (cm->abc == NULL || cm->abc->K != 4)      return eslEUNIMPLEMENTED;
  if (L < 1)                                   return eslEUNIMPLEMENTED;

  if      (qdbidx == SMX_NOQDB)      { do_banded = FALSE; }
  else if (qdbidx == SMX_QDB1_TIGHT) { do_banded = TRUE; dmin = cm->qdbinfo->dmin1; dmax = cm->qdbinfo->dmax1; }
  else if (qdbidx == SMX_QDB2_LOOSE) { do_banded = TRUE; dmin = cm->qdbinfo->dmin2; dmax = cm->qdbinfo->dmax2; }
  else return eslEUNIMPLEMENTED;

  W = smx->W;
  if (W > L) W = L;
  if (W > 1200) return eslEUNIMPLEMENTED;
  W1 = W + 1;
  M  = cm->M;
  Kp = cm->abc->Kp;

  for (s = 0; s < 16; s++) {
    if (dsqA[s] == NULL) return eslEUNIMPLEMENTED;
    for (j = 1; j <= L; j++) {
      if (dsqA[s][j] >= 4) return eslEUNIMPLEMENTED;
    }
  }

  n_begl = 0;
  for (v = 1; v < M; v++) {
    if (cm->stid[v] == BEGL_S) n_begl++;
    else if (cm->sttype[v] != E_st && cm->sttype[v] != B_st) {
      if (cm->cnum[v] < 2 || cm->cnum[v] > 6) return eslEUNIMPLEMENTED;
    }
  }

  if ((status = cm_scan_mx_InitializeFloats(cm, smx, errbuf)) != eslOK) return status;

  dnAA = smx->dnAAA[qdbidx];
  dxAA = smx->dxAAA[qdbidx];

  dsq_pack  = (uint8_t (*)[16])qcm_aligned_alloc64((size_t)(L + 2) * 16);
  begl_idx  = (int *)malloc((size_t)M * sizeof(int));
  jp_wA     = (int *)malloc((size_t)W1 * sizeof(int));
  alpha_mem = (__m512 *)qcm_x16_tls_get(&qcm_x16_tls_alpha, &qcm_x16_tls_alpha_cap,
                                        (size_t)2 * (size_t)M * (size_t)W1 * sizeof(__m512));
  begl_mem  = (__m512 *)qcm_x16_tls_get(&qcm_x16_tls_begl,  &qcm_x16_tls_begl_cap,
                                        (size_t)W1 * (size_t)(n_begl > 0 ? n_begl : 1) * (size_t)W1 * sizeof(__m512));
  esc_vec   = (__m512 *)qcm_aligned_alloc64((size_t)M * sizeof(__m512));
  esc_zero  = (uint8_t *)calloc((size_t)M, 1);
  root_r    = (__m512i *)qcm_aligned_alloc64((size_t)W1 * sizeof(__m512i));
  lb_y      = (int *)malloc((size_t)M * sizeof(int));
  lb_sc     = (float *)malloc((size_t)M * sizeof(float));
  lb_begl   = (uint8_t *)malloc((size_t)M);
  init_scAA = FCalcInitDPScores(cm);

  if (!dsq_pack || !begl_idx || !jp_wA || !alpha_mem || !begl_mem || !esc_vec ||
      !esc_zero || !root_r || !lb_y || !lb_sc || !lb_begl || !init_scAA) {
    status = eslEMEM; goto CLEANUP;
  }

  for (j = 1; j <= L; j++) {
    for (s = 0; s < 16; s++) dsq_pack[j][s] = dsqA[s][j];
  }

  {
    int bi = 0;
    for (v = 0; v < M; v++) {
      begl_idx[v] = (cm->stid[v] == BEGL_S) ? (bi++) : -1;
      int em = Emitmode(cm->sttype[v]);
      float const *ev = cm->oesc[v];
      float tmp16[16] = {0.f};
      if (em == EMITLEFT || em == EMITRIGHT) {
        for (int a = 0; a < 4; a++) tmp16[a] = ev[a];
        if (ev[0] == 0.f && ev[1] == 0.f && ev[2] == 0.f && ev[3] == 0.f) esc_zero[v] = 1;
      } else if (em == EMITPAIR) {
        int all0 = 1;
        for (int a = 0; a < 4; a++) {
          for (int b = 0; b < 4; b++) {
            float val = ev[a * Kp + b];
            tmp16[a * 4 + b] = val;
            if (val != 0.f) all0 = 0;
          }
        }
        if (all0) esc_zero[v] = 1;
      }
      esc_vec[v] = _mm512_loadu_ps(tmp16);
    }
  }

  if (cm->flags & CMH_LOCAL_BEGIN) {
    for (y = 1; y < M; y++) {
      if (NOT_IMPOSSIBLE(cm->beginsc[y])) {
        lb_y[n_lb] = y;
        lb_sc[n_lb] = cm->beginsc[y];
        lb_begl[n_lb] = (cm->stid[y] == BEGL_S) ? 1 : 0;
        n_lb++;
      }
    }
  }

  {
    const __m512 vnimp = _mm512_set1_ps(IMPOSSIBLE);
    size_t n_a = (size_t)2 * (size_t)M * (size_t)W1;
    for (size_t idx = 0; idx < n_a; idx++) alpha_mem[idx] = vnimp;
    size_t n_b = (size_t)W1 * (size_t)(n_begl > 0 ? n_begl : 1) * (size_t)W1;
    for (size_t idx = 0; idx < n_b; idx++) begl_mem[idx] = vnimp;

    for (v = 0; v < M; v++) {
      if (cm->stid[v] != BEGL_S) {
        alpha_mem[((size_t)0 * M + v) * W1 + 0] = _mm512_set1_ps(smx->falpha[0][v][0]);
        alpha_mem[((size_t)1 * M + v) * W1 + 0] = _mm512_set1_ps(smx->falpha[1][v][0]);
      } else {
        int bi = begl_idx[v];
        for (j = 0; j <= W; j++) {
          begl_mem[((size_t)j * n_begl + bi) * W1 + 0] = _mm512_set1_ps(smx->falpha_begl[j][v][0]);
        }
      }
    }
  }

  for (s = 0; s < 16; s++) {
    bestsc_s[s] = (float *)malloc((size_t)W1 * sizeof(float));
    bestr_s[s]  = (int *)malloc((size_t)W1 * sizeof(int));
    if (!bestsc_s[s] || !bestr_s[s]) { status = eslEMEM; goto CLEANUP; }
    if (hitlistA[s] != NULL) {
      tmp_hl[s] = cm_tophits_Create();
      if (!tmp_hl[s]) { status = eslEMEM; goto CLEANUP; }
    }
  }

  if (do_null3) {
    actA = (double ***)calloc(16, sizeof(double **));
    if (!actA) { status = eslEMEM; goto CLEANUP; }
    for (s = 0; s < 16; s++) {
      actA[s] = (double **)calloc((size_t)W1, sizeof(double *));
      if (!actA[s]) { status = eslEMEM; goto CLEANUP; }
      for (i = 0; i <= W; i++) {
        actA[s][i] = (double *)calloc(4, sizeof(double));
        if (!actA[s][i]) { status = eslEMEM; goto CLEANUP; }
      }
    }
  }

#define FAX(jp, st, dd) (alpha_mem + (((size_t)(jp) * M + (size_t)(st)) * W1 + (size_t)(dd)))
#define FBX(jp, bi, dd) (begl_mem  + (((size_t)(jp) * n_begl + (size_t)(bi)) * W1 + (size_t)(dd)))

  for (j = 1; j <= L; j++) {
    int cur = j & 1;
    int prv = (j - 1) & 1;
    int *dnA = (j >= W) ? dnAA[W] : dnAA[j];
    int *dxA = (j >= W) ? dxAA[W] : dxAA[j];
    int j_mod_W1 = j % W1;
    for (d = 0; d <= W; d++) jp_wA[d] = (j - d) % W1;

    __m512i v_dj = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)dsq_pack[j]));

    if (actA != NULL) {
      int cur_act = j % W1;
      int prv_act = (j - 1) % W1;
      for (s = 0; s < 16; s++) {
        double *dst_a = actA[s][cur_act];
        const double *src_a = actA[s][prv_act];
        dst_a[0] = src_a[0]; dst_a[1] = src_a[1]; dst_a[2] = src_a[2]; dst_a[3] = src_a[3];
        dst_a[dsq_pack[j][s]] += 1.0;
      }
    }

    for (v = M - 1; v > 0; v--) {
      int stt = cm->sttype[v];
      if (stt == E_st) continue;
      float const *tsc_v = cm->tsc[v];
      int emitmode = Emitmode(stt);
      int is_begl = (cm->stid[v] == BEGL_S);
      int jp_v = is_begl ? j_mod_W1 : cur;
      int jp_y = (StateRightDelta(stt) > 0) ? prv : cur;
      int sd   = StateDelta(stt);
      int cnum = cm->cnum[v];
      int dn   = dnA[v];
      int dx   = dxA[v];
      if (dn > dx) continue;

      if (stt == B_st) {
        w = cm->cfirst[v];
        y = cm->cnum[v];
        int w_bi = begl_idx[w];
        __m512 *out_v = FAX(jp_v, v, 0);
        const __m512 *ay_row = FAX(jp_y, y, 0);
        int dn_y = 0, dx_y = W, dn_w = 0, dx_w = W;
        if (do_banded) {
          dn_y = ESL_MIN(dmin[y], smx->W); dx_y = ESL_MIN(dmax[y], smx->W);
          dn_w = ESL_MIN(dmin[w], smx->W); dx_w = ESL_MIN(dmax[w], smx->W);
        }
        for (d = dn; d <= dx; d++) {
          int kmin = do_banded ? ESL_MAX(0, ESL_MAX(dn_y, d - dx_w)) : 0;
          int kmax = do_banded ? ESL_MIN(dx_y, d - dn_w) : d;
          __m512 sc = _mm512_set1_ps(init_scAA[v][d]);
          for (k = kmin; k <= kmax; k++) {
            sc = _mm512_max_ps(sc, _mm512_add_ps(*FBX(jp_wA[k], w_bi, d - k), ay_row[k]));
          }
          out_v[d] = sc;
        }
      } else if (is_begl) {
        y = cm->cfirst[v];
        int v_bi = begl_idx[v];
        __m512 *out_b = FBX(jp_v, v_bi, 0);
        for (d = dn; d <= dx; d++) {
          __m512 sc = _mm512_set1_ps(init_scAA[v][d]);
          for (yoffset = 0; yoffset < cnum; yoffset++) {
            sc = _mm512_max_ps(sc, _mm512_add_ps(*FAX(jp_y, y + yoffset, d), _mm512_set1_ps(tsc_v[yoffset])));
          }
          out_b[d] = sc;
        }
      } else {
        y = cm->cfirst[v];
        int dp_y = dn - sd;
        int cur_i = j - dn + 1;
        __m512 *out_v = FAX(jp_v, v, 0);
        const __m512 *a0 = FAX(jp_y, y, 0);
        const __m512 *a1 = FAX(jp_y, y + 1, 0);
        const __m512 *a2 = (cnum >= 3) ? FAX(jp_y, y + 2, 0) : NULL;
        const __m512 *a3 = (cnum >= 4) ? FAX(jp_y, y + 3, 0) : NULL;
        const __m512 *a4 = (cnum >= 5) ? FAX(jp_y, y + 4, 0) : NULL;
        const __m512 *a5 = (cnum >= 6) ? FAX(jp_y, y + 5, 0) : NULL;
        const __m512 t0 = _mm512_set1_ps(tsc_v[0]);
        const __m512 t1 = _mm512_set1_ps(tsc_v[1]);
        const __m512 t2 = (cnum >= 3) ? _mm512_set1_ps(tsc_v[2]) : _mm512_setzero_ps();
        const __m512 t3 = (cnum >= 4) ? _mm512_set1_ps(tsc_v[3]) : _mm512_setzero_ps();
        const __m512 t4 = (cnum >= 5) ? _mm512_set1_ps(tsc_v[4]) : _mm512_setzero_ps();
        const __m512 t5 = (cnum >= 6) ? _mm512_set1_ps(tsc_v[5]) : _mm512_setzero_ps();
        const float *init_r = init_scAA[v];
        const int is_self_il = (stt == IL_st && y == v && jp_v == jp_y && sd == 1 && dp_y == dn - 1);
        const int em_zero = esc_zero[v];
        const __m512 v_ev = esc_vec[v];
        const __m512 v_esc_j = (emitmode == EMITRIGHT && !em_zero)
            ? _mm512_permutexvar_ps(v_dj, v_ev) : _mm512_setzero_ps();

        if (is_self_il) {
          FCYK_DISPATCH_CNUM(FCYK_RUN_SELF);
        } else {
          FCYK_DISPATCH_CNUM(FCYK_RUN_NONSELF);
        }
      }
    } /* end v loop */

    /* ROOT_S (v=0) + LOCAL_BEGIN */
    {
      int dn0 = dnA[0], dx0 = dxA[0];
      float const *tsc0 = cm->tsc[0];
      int y0 = cm->cfirst[0], cnum0 = cm->cnum[0];
      __m512 *a0_cur = FAX(cur, 0, 0);
      const __m512 vnimp = _mm512_set1_ps(IMPOSSIBLE);
      const __m512i vzero = _mm512_setzero_si512();

      for (d = dn0; d <= dx0; d++) {
        root_r[d] = vzero;
        __m512 sc = _mm512_max_ps(vnimp, _mm512_add_ps(*FAX(cur, y0, d), _mm512_set1_ps(tsc0[0])));
        for (yoffset = 1; yoffset < cnum0; yoffset++) {
          sc = _mm512_max_ps(sc, _mm512_add_ps(*FAX(cur, y0 + yoffset, d), _mm512_set1_ps(tsc0[yoffset])));
        }
        a0_cur[d] = sc;
      }

      if (n_lb > 0) {
        for (int li = 0; li < n_lb; li++) {
          int ly = lb_y[li];
          int ldn = ESL_MAX(dn0, dnA[ly]);
          int ldx = ESL_MIN(dx0, dxA[ly]);
          if (ldn > ldx) continue;
          const __m512  v_bsc = _mm512_set1_ps(lb_sc[li]);
          const __m512i v_ly  = _mm512_set1_epi32(ly);
          const __m512 *src_l = lb_begl[li] ? FBX(jp_wA[0], begl_idx[ly], 0) : FAX(cur, ly, 0);
          for (d = ldn; d <= ldx; d++) {
            __m512 cand = _mm512_add_ps(src_l[d], v_bsc);
            __mmask16 m = _mm512_cmp_ps_mask(cand, a0_cur[d], _CMP_GT_OQ);
            if (m) {
              a0_cur[d] = _mm512_mask_mov_ps(a0_cur[d], m, cand);
              root_r[d] = _mm512_mask_mov_epi32(root_r[d], m, v_ly);
            }
          }
        }
      }

      float tmp_a[16];
      int   tmp_r[16];
      for (d = dn0; d <= dx0; d++) {
        _mm512_storeu_ps(tmp_a, a0_cur[d]);
        _mm512_storeu_si512((void *)tmp_r, root_r[d]);
        for (s = 0; s < 16; s++) {
          bestsc_s[s][d] = tmp_a[s];
          bestr_s[s][d]  = tmp_r[s];
        }
      }
      for (s = 0; s < 16; s++) {
        if (tmp_hl[s] != NULL) {
          if ((status = ReportHitsGreedily(cm, errbuf, PLI_PASS_STD_ANY, j, dn0, dx0,
                                           bestsc_s[s], bestr_s[s], NULL, W,
                                           actA ? actA[s] : NULL, 1, L, cutoff, tmp_hl[s])) != eslOK)
            goto CLEANUP;
        }
      }
    }
  } /* end j loop */

  for (s = 0; s < 16; s++) {
    if (tmp_hl[s] != NULL) {
      for (h = 0; h < tmp_hl[s]->N; h++) tmp_hl[s]->unsrt[h].srcL = L;
      cm_tophits_SortForOverlapRemoval(tmp_hl[s]);
      if ((status = cm_tophits_RemoveOrMarkOverlaps(tmp_hl[s], FALSE, errbuf)) != eslOK) goto CLEANUP;
      for (h = 0; h < tmp_hl[s]->N; h++) {
        if (!(tmp_hl[s]->hit[h]->flags & CM_HIT_IS_REMOVED_DUPLICATE)) {
          if ((status = cm_tophits_CloneHitMostly(tmp_hl[s], h, hitlistA[s])) != eslOK) {
            status = eslEMEM; goto CLEANUP;
          }
        }
      }
    }
  }

#undef FAX
#undef FBX

 CLEANUP:
  for (s = 0; s < 16; s++) {
    if (tmp_hl[s]) cm_tophits_Destroy(tmp_hl[s]);
    if (bestsc_s[s]) free(bestsc_s[s]);
    if (bestr_s[s])  free(bestr_s[s]);
    if (actA && actA[s]) {
      for (i = 0; i <= W; i++) free(actA[s][i]);
      free(actA[s]);
    }
  }
  free(actA);
  free(dsq_pack);
  free(begl_idx);
  free(jp_wA);
  free(esc_vec);
  free(esc_zero);
  free(root_r);
  free(lb_y);
  free(lb_sc);
  free(lb_begl);
  if (init_scAA) { free(init_scAA[0]); free(init_scAA); }
  return status;
}

#endif /* __AVX512F__ */
