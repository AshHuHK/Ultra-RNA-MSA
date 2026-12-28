/* Forward/Backward algorithms; generic (non-SIMD) versions.
 * 
 * Contents:
 *   1. Forward, Backward, Hybrid implementations.  
 *   2. Benchmark driver.
 *   3. Unit tests.
 *   4. Test driver.
 *   5. Example.
 */
#include "p7_config.h"

#include "easel.h"
#include "esl_alphabet.h"

#include "hmmer.h"
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__)
#include <immintrin.h>

#define QCM_P7_MAXM   2048
#define QCM_P7_MAXKP  32
#define QCM_P7_SLOTS  8
#define QCM_P7_PAD    16

typedef struct {
  const P7_PROFILE *gm;
  int   M;
  int   Kp;
  int   mode;
  float k0, k1, k2, k3;
  int   bm_gt1_all_ninf;
  /* Forward-indexed [0..M] with QCM_P7_PAD (-inf) before 0 and >=32 (-inf) after M */
  float *tMM, *tIM, *tDM, *tBM, *tMI, *tII, *tMD, *tDD;
  float *msc[QCM_P7_MAXKP];
  float *isc[QCM_P7_MAXKP];
  /* Reversed-indexed: rev[M + 16 - k] == fwd[k], for contiguous antidiagonal forward loads */
  float *tMM_r, *tIM_r, *tDM_r, *tBM_r, *tMI_r, *tII_r, *tMD_r, *tDD_r;
  float *msc_r[QCM_P7_MAXKP];
  float *isc_r[QCM_P7_MAXKP];
  float *slab;
  int    slab_cap;
  float *snapshot;
} QCM_P7_SOA;

static __thread QCM_P7_SOA qcm_p7_slots[QCM_P7_SLOTS];
static __thread int        qcm_p7_next_slot = 0;

static inline const QCM_P7_SOA *qcm_get_p7_soa(const P7_PROFILE *gm) {
  int M = gm->M;
  int Kp = gm->abc ? gm->abc->Kp : 0;
  if (M < 16 || M > QCM_P7_MAXM || Kp <= 0 || Kp > QCM_P7_MAXKP) return NULL;
  const float *tsc = gm->tsc;
  const size_t nt = (size_t)M * p7P_NTRANS;
  const size_t nr = (size_t)M * p7P_NR;
  float k0 = tsc[p7P_BM];
  float k1 = tsc[p7P_NTRANS + p7P_BM];
  float k2 = tsc[(M - 1) * p7P_NTRANS + p7P_DD];
  float k3 = gm->rsc[0][p7P_NR + p7P_MSC];

  for (int s = 0; s < QCM_P7_SLOTS; s++) {
    QCM_P7_SOA *e = &qcm_p7_slots[s];
    if (e->gm == gm && e->M == M && e->Kp == Kp && e->mode == gm->mode &&
        e->k0 == k0 && e->k1 == k1 && e->k2 == k2 && e->k3 == k3) {
      const float *v = e->snapshot;
      if (memcmp(v, tsc, nt * sizeof(float)) != 0) continue;
      int a;
      for (a = 0; a < Kp; ++a)
        if (memcmp(v + nt + (size_t)a * nr, gm->rsc[a] + p7P_NR, nr * sizeof(float)) != 0) break;
      if (a == Kp) return e;
    }
  }
  int slot = qcm_p7_next_slot;
  qcm_p7_next_slot = (qcm_p7_next_slot + 1) & (QCM_P7_SLOTS - 1);
  QCM_P7_SOA *e = &qcm_p7_slots[slot];

  int stride = ((M + 64 + 15) & ~15);
  const int vecneed = 2 * (8 + 2 * Kp) * stride;
  int need = vecneed + (int)(nt + (size_t)Kp * nr);
  if (e->slab_cap < need) {
    float *nb = NULL;
    if (posix_memalign((void **)&nb, 64, (size_t)need * sizeof(float)) != 0) return NULL;
    free(e->slab);
    e->slab = nb;
    e->slab_cap = need;
  }
  e->snapshot = e->slab + vecneed;
  memcpy(e->snapshot, tsc, nt * sizeof(float));
  for (int a = 0; a < Kp; a++)
    memcpy(e->snapshot + nt + (size_t)a * nr, gm->rsc[a] + p7P_NR, nr * sizeof(float));
  for (int i = 0; i < vecneed; i++) e->slab[i] = -eslINFINITY;

  float *p = e->slab;
  e->tMM = p + QCM_P7_PAD; p += stride;
  e->tIM = p + QCM_P7_PAD; p += stride;
  e->tDM = p + QCM_P7_PAD; p += stride;
  e->tBM = p + QCM_P7_PAD; p += stride;
  e->tMI = p + QCM_P7_PAD; p += stride;
  e->tII = p + QCM_P7_PAD; p += stride;
  e->tMD = p + QCM_P7_PAD; p += stride;
  e->tDD = p + QCM_P7_PAD; p += stride;
  for (int a = 0; a < Kp; a++) { e->msc[a] = p + QCM_P7_PAD; p += stride; }
  for (int a = 0; a < Kp; a++) { e->isc[a] = p + QCM_P7_PAD; p += stride; }

  e->tMM_r = p; p += stride;
  e->tIM_r = p; p += stride;
  e->tDM_r = p; p += stride;
  e->tBM_r = p; p += stride;
  e->tMI_r = p; p += stride;
  e->tII_r = p; p += stride;
  e->tMD_r = p; p += stride;
  e->tDD_r = p; p += stride;
  for (int a = 0; a < Kp; a++) { e->msc_r[a] = p; p += stride; }
  for (int a = 0; a < Kp; a++) { e->isc_r[a] = p; p += stride; }

  const int base = M + QCM_P7_PAD;
  int bm_all_ninf = 1;
  for (int k = 0; k < M; k++) {
    const float *tk = tsc + k * p7P_NTRANS;
    int rk = base - k;
    e->tMM[k] = e->tMM_r[rk] = tk[p7P_MM];
    e->tIM[k] = e->tIM_r[rk] = tk[p7P_IM];
    e->tDM[k] = e->tDM_r[rk] = tk[p7P_DM];
    e->tBM[k] = e->tBM_r[rk] = tk[p7P_BM];
    e->tMD[k] = e->tMD_r[rk] = tk[p7P_MD];
    e->tDD[k] = e->tDD_r[rk] = tk[p7P_DD];
    if (k >= 1) {
      e->tMI[k] = e->tMI_r[rk] = tk[p7P_MI];
      e->tII[k] = e->tII_r[rk] = tk[p7P_II];
      if (tk[p7P_BM] != -eslINFINITY) bm_all_ninf = 0;
    }
  }
  for (int a = 0; a < Kp; a++) {
    const float *ra = gm->rsc[a];
    float *ma = e->msc[a], *ia = e->isc[a];
    float *mar = e->msc_r[a], *iar = e->isc_r[a];
    for (int k = 1; k <= M; k++) {
      float mv = ra[k * p7P_NR + p7P_MSC];
      ma[k] = mar[base - k] = mv;
      if (k < M) {
        float iv = ra[k * p7P_NR + p7P_ISC];
        ia[k] = iar[base - k] = iv;
      }
    }
  }
  e->gm = gm; e->M = M; e->Kp = Kp; e->mode = gm->mode;
  e->k0 = k0; e->k1 = k1; e->k2 = k2; e->k3 = k3;
  e->bm_gt1_all_ninf = bm_all_ninf;
  return e;
}

static inline __m512 qcm_p7_flogsum_v16(__m512 a, __m512 b, __m512 v_cut, __m512 v_scale) {
  __m512 mx   = _mm512_max_ps(a, b);
  __m512 mn   = _mm512_min_ps(a, b);
  __m512 diff = _mm512_sub_ps(mx, mn);
  __mmask16 m = _mm512_cmp_ps_mask(diff, v_cut, _CMP_LT_OQ);
  if (!m) return mx;
  __m512i idx = _mm512_maskz_mov_epi32(m, _mm512_cvttps_epi32(_mm512_mul_ps(diff, v_scale)));
  __m512  add = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, idx, p7_flogsum_lookup, 4);
  return _mm512_mask_add_ps(mx, m, mx, add);
}

static inline __m512 qcm_shift1_ps(__m512 v, float lane0) {
  __m512 b = _mm512_set1_ps(lane0);
  return _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(v), _mm512_castps_si512(b), 15));
}

/* Pack 16 (M, I, D) lanes into 48 contiguous AoS floats [M0,I0,D0,...] */
static inline void qcm_pack_mid_aos16(float *dst, __m512 vm, __m512 vi, __m512 vd) {
  const __m512i idx_mi0 = _mm512_setr_epi32( 0, 16,  0,  1, 17,  0,  2, 18,  0,  3, 19,  0,  4, 20,  0,  5);
  const __m512i idx_d0  = _mm512_setr_epi32( 0,  0,  0,  0,  0,  1,  0,  0,  2,  0,  0,  3,  0,  0,  4,  0);
  const __m512i idx_mi1 = _mm512_setr_epi32(21,  0,  6, 22,  0,  7, 23,  0,  8, 24,  0,  9, 25,  0, 10, 26);
  const __m512i idx_d1  = _mm512_setr_epi32( 0,  5,  0,  0,  6,  0,  0,  7,  0,  0,  8,  0,  0,  9,  0,  0);
  const __m512i idx_mi2 = _mm512_setr_epi32( 0, 11, 27,  0, 12, 28,  0, 13, 29,  0, 14, 30,  0, 15, 31,  0);
  const __m512i idx_d2  = _mm512_setr_epi32(10,  0,  0, 11,  0,  0, 12,  0,  0, 13,  0,  0, 14,  0,  0, 15);
  __m512 o0 = _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(vm, idx_mi0, vi), 0x4924u, idx_d0, vd);
  __m512 o1 = _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(vm, idx_mi1, vi), 0x2492u, idx_d1, vd);
  __m512 o2 = _mm512_mask_permutexvar_ps(_mm512_permutex2var_ps(vm, idx_mi2, vi), 0x9249u, idx_d2, vd);
  _mm512_store_ps(dst,      o0);
  _mm512_store_ps(dst + 16, o1);
  _mm512_store_ps(dst + 32, o2);
}

/* Exact scalar single-row Forward step into AoS dp[i] */
static inline void qcm_p7_gfwd_scalar_row(int i, int M, int is_local, const ESL_DSQ *dsq,
                                          const P7_PROFILE *gm, float **dp, float *xmx) {
  float const *tsc = gm->tsc;
  float const *rsc = gm->rsc[dsq[i]];
  const float *rp  = dp[i - 1];
  float       *rc  = dp[i];
  const float  xB_prv = xmx[(i - 1) * p7G_NXCELLS + p7G_B];
  float        mprev = -eslINFINITY;
  float        dprev = -eslINFINITY;
  float        xE    = -eslINFINITY;
  float        sc;
  int          k;

  rc[0] = rc[1] = rc[2] = -eslINFINITY;
  if (!is_local) {
    for (k = 1; k < M; k++) {
      const float *tp = tsc + (k - 1) * p7P_NTRANS;
      const float *tk = tsc + k * p7P_NTRANS;
      const float *pp = rp + (k - 1) * 3;
      const float *pk = rp + k * 3;
      float *ck = rc + k * 3;
      sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM], pp[p7G_I] + tp[p7P_IM]),
                      p7_FLogsum(xB_prv    + tp[p7P_BM], pp[p7G_D] + tp[p7P_DM]));
      float mk = sc + rsc[k * p7P_NR + p7P_MSC];
      ck[p7G_M] = mk;
      ck[p7G_I] = p7_FLogsum(pk[p7G_M] + tk[p7P_MI], pk[p7G_I] + tk[p7P_II]) + rsc[k * p7P_NR + p7P_ISC];
      dprev = p7_FLogsum(mprev + tp[p7P_MD], dprev + tp[p7P_DD]);
      ck[p7G_D] = dprev;
      mprev = mk;
    }
    {
      const float *tp = tsc + (M - 1) * p7P_NTRANS;
      const float *pp = rp + (M - 1) * 3;
      float *cM = rc + M * 3;
      sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM], pp[p7G_I] + tp[p7P_IM]),
                      p7_FLogsum(xB_prv    + tp[p7P_BM], pp[p7G_D] + tp[p7P_DM]));
      float mM = sc + rsc[M * p7P_NR + p7P_MSC];
      cM[p7G_M] = mM;
      cM[p7G_I] = -eslINFINITY;
      dprev = p7_FLogsum(mprev + tp[p7P_MD], dprev + tp[p7P_DD]);
      cM[p7G_D] = dprev;
      xE = p7_FLogsum(mM, dprev);
    }
  } else {
    for (k = 1; k < M; k++) {
      const float *tp = tsc + (k - 1) * p7P_NTRANS;
      const float *tk = tsc + k * p7P_NTRANS;
      const float *pp = rp + (k - 1) * 3;
      const float *pk = rp + k * 3;
      float *ck = rc + k * 3;
      sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM], pp[p7G_I] + tp[p7P_IM]),
                      p7_FLogsum(xB_prv    + tp[p7P_BM], pp[p7G_D] + tp[p7P_DM]));
      float mk = sc + rsc[k * p7P_NR + p7P_MSC];
      ck[p7G_M] = mk;
      ck[p7G_I] = p7_FLogsum(pk[p7G_M] + tk[p7P_MI], pk[p7G_I] + tk[p7P_II]) + rsc[k * p7P_NR + p7P_ISC];
      dprev = p7_FLogsum(mprev + tp[p7P_MD], dprev + tp[p7P_DD]);
      ck[p7G_D] = dprev;
      mprev = mk;
      xE = p7_FLogsum(p7_FLogsum(mk, dprev), xE);
    }
    {
      const float *tp = tsc + (M - 1) * p7P_NTRANS;
      const float *pp = rp + (M - 1) * 3;
      float *cM = rc + M * 3;
      sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM], pp[p7G_I] + tp[p7P_IM]),
                      p7_FLogsum(xB_prv    + tp[p7P_BM], pp[p7G_D] + tp[p7P_DM]));
      float mM = sc + rsc[M * p7P_NR + p7P_MSC];
      cM[p7G_M] = mM;
      cM[p7G_I] = -eslINFINITY;
      dprev = p7_FLogsum(mprev + tp[p7P_MD], dprev + tp[p7P_DD]);
      cM[p7G_D] = dprev;
      xE = p7_FLogsum(p7_FLogsum(mM, dprev), xE);
    }
  }
  xmx[i * p7G_NXCELLS + p7G_E] = xE;
  float xJ = p7_FLogsum(xmx[(i - 1) * p7G_NXCELLS + p7G_J] + gm->xsc[p7P_J][p7P_LOOP],
                        xE                                 + gm->xsc[p7P_E][p7P_LOOP]);
  xmx[i * p7G_NXCELLS + p7G_J] = xJ;
  xmx[i * p7G_NXCELLS + p7G_C] = p7_FLogsum(xmx[(i - 1) * p7G_NXCELLS + p7G_C] + gm->xsc[p7P_C][p7P_LOOP],
                                            xE                                 + gm->xsc[p7P_E][p7P_MOVE]);
  float xN = xmx[(i - 1) * p7G_NXCELLS + p7G_N] + gm->xsc[p7P_N][p7P_LOOP];
  xmx[i * p7G_NXCELLS + p7G_N] = xN;
  xmx[i * p7G_NXCELLS + p7G_B] = p7_FLogsum(xN + gm->xsc[p7P_N][p7P_MOVE],
                                            xJ + gm->xsc[p7P_J][p7P_MOVE]);
}

/* Exact scalar single-row Backward step into AoS dp[i] */
static inline void qcm_p7_gbck_scalar_row(int i, int M, int is_local, const ESL_DSQ *dsq,
                                          const P7_PROFILE *gm, float **dp, float *xmx) {
  float const *tsc = gm->tsc;
  float const *rsc = gm->rsc[dsq[i + 1]];
  const float *rn  = dp[i + 1];
  float       *rc  = dp[i];
  int          k;

  float xB = rn[3 + p7G_M] + tsc[p7P_BM] + rsc[p7P_NR + p7P_MSC];
  for (k = 2; k <= M; k++)
    xB = p7_FLogsum(xB, rn[k * 3 + p7G_M] + tsc[(k - 1) * p7P_NTRANS + p7P_BM] + rsc[k * p7P_NR + p7P_MSC]);
  xmx[i * p7G_NXCELLS + p7G_B] = xB;

  float xJ = p7_FLogsum(xmx[(i + 1) * p7G_NXCELLS + p7G_J] + gm->xsc[p7P_J][p7P_LOOP],
                        xB                                 + gm->xsc[p7P_J][p7P_MOVE]);
  xmx[i * p7G_NXCELLS + p7G_J] = xJ;
  float xC = xmx[(i + 1) * p7G_NXCELLS + p7G_C] + gm->xsc[p7P_C][p7P_LOOP];
  xmx[i * p7G_NXCELLS + p7G_C] = xC;
  float xE = p7_FLogsum(xJ + gm->xsc[p7P_E][p7P_LOOP],
                        xC + gm->xsc[p7P_E][p7P_MOVE]);
  xmx[i * p7G_NXCELLS + p7G_E] = xE;
  xmx[i * p7G_NXCELLS + p7G_N] = p7_FLogsum(xmx[(i + 1) * p7G_NXCELLS + p7G_N] + gm->xsc[p7P_N][p7P_LOOP],
                                            xB                                 + gm->xsc[p7P_N][p7P_MOVE]);

  rc[M * 3 + p7G_M] = rc[M * 3 + p7G_D] = xE;
  rc[M * 3 + p7G_I] = -eslINFINITY;
  float dnext = xE;

  if (!is_local) {
    for (k = M - 1; k >= 1; k--) {
      const float *tk  = tsc + k * p7P_NTRANS;
      const float  mn1 = rn[(k + 1) * 3 + p7G_M];
      const float  in0 = rn[k * 3       + p7G_I];
      const float  m1  = rsc[(k + 1) * p7P_NR + p7P_MSC];
      const float  i0  = rsc[k * p7P_NR       + p7P_ISC];
      float *ck = rc + k * 3;
      ck[p7G_M] = p7_FLogsum(p7_FLogsum(mn1 + tk[p7P_MM] + m1, in0 + tk[p7P_MI] + i0),
                             dnext + tk[p7P_MD]);
      ck[p7G_I] = p7_FLogsum(mn1 + tk[p7P_IM] + m1, in0 + tk[p7P_II] + i0);
      dnext     = p7_FLogsum(mn1 + tk[p7P_DM] + m1, dnext + tk[p7P_DD]);
      ck[p7G_D] = dnext;
    }
  } else {
    for (k = M - 1; k >= 1; k--) {
      const float *tk  = tsc + k * p7P_NTRANS;
      const float  mn1 = rn[(k + 1) * 3 + p7G_M];
      const float  in0 = rn[k * 3       + p7G_I];
      const float  m1  = rsc[(k + 1) * p7P_NR + p7P_MSC];
      const float  i0  = rsc[k * p7P_NR       + p7P_ISC];
      float *ck = rc + k * 3;
      ck[p7G_M] = p7_FLogsum(p7_FLogsum(mn1 + tk[p7P_MM] + m1, in0 + tk[p7P_MI] + i0),
                             p7_FLogsum(xE, dnext + tk[p7P_MD]));
      ck[p7G_I] = p7_FLogsum(mn1 + tk[p7P_IM] + m1, in0 + tk[p7P_II] + i0);
      dnext     = p7_FLogsum(mn1 + tk[p7P_DM] + m1, p7_FLogsum(dnext + tk[p7P_DD], xE));
      ck[p7G_D] = dnext;
    }
  }
}

/* Build distinct-symbol mask table for 16 residues (for RNA typically <=4 symbols) */
static inline int qcm_build_sym_masks(const uint8_t sym16[16], uint8_t usym[16], __mmask16 umask[16]) {
  int n = 0;
  for (int r = 0; r < 16; r++) {
    uint8_t a = sym16[r];
    int f = -1;
    for (int u = 0; u < n; u++) { if (usym[u] == a) { f = u; break; } }
    if (f >= 0) umask[f] |= (__mmask16)(1u << r);
    else { usym[n] = a; umask[n] = (__mmask16)(1u << r); n++; }
  }
  return n;
}
#endif

/*****************************************************************
 * 1. Forward, Backward, Hybrid implementations.
 *****************************************************************/

int
p7_GForward(const ESL_DSQ *dsq, int L, const P7_PROFILE *gm, P7_GMX *gx, float *opt_sc)
{
  float const *tsc  = gm->tsc;
  float      **dp   = gx->dp;
  float       *xmx  = gx->xmx;
  int          M    = gm->M;
  int          i, k;
  const int    is_local = p7_profile_IsLocal(gm) ? 1 : 0;

  p7_FLogsumInit();

  /* Initialization of the zero row. */
  XMX(0,p7G_N) = 0;
  XMX(0,p7G_B) = gm->xsc[p7P_N][p7P_MOVE];
  XMX(0,p7G_E) = XMX(0,p7G_C) = XMX(0,p7G_J) = -eslINFINITY;
  {
    float *r0 = dp[0];
    for (k = 0; k <= M; k++)
      r0[k*3 + p7G_M] = r0[k*3 + p7G_I] = r0[k*3 + p7G_D] = -eslINFINITY;
  }

#if defined(__AVX512F__)
  if (L >= 16) {
    const QCM_P7_SOA *soa = qcm_get_p7_soa(gm);
    if (soa != NULL) {
      float prev_m[QCM_P7_MAXM + 24] __attribute__((aligned(64)));
      float prev_i[QCM_P7_MAXM + 24] __attribute__((aligned(64)));
      float prev_d[QCM_P7_MAXM + 24] __attribute__((aligned(64)));
      float aos_tmp[48]              __attribute__((aligned(64)));
      const __m512 v_ninf  = _mm512_set1_ps(-eslINFINITY);
      const __m512 v_cut   = _mm512_set1_ps(15.7f);
      const __m512 v_scale = _mm512_set1_ps(1000.f);
      const int    base    = M + QCM_P7_PAD;
      const int    unihit  = (gm->xsc[p7P_E][p7P_LOOP] == -eslINFINITY) ? 1 : 0;

      for (k = 0; k <= M + 20; k++) prev_m[k] = prev_i[k] = prev_d[k] = -eslINFINITY;

      i = 1;
      for (; i + 15 <= L; i += 16) {
        const int i0 = i;
        float xB_pred[16] __attribute__((aligned(64)));
        float xE_arr[16]  __attribute__((aligned(64)));
        float m_end[16], d_end[16];
        {
          float xN_p = XMX(i0 - 1, p7G_N);
          float xJ_p = XMX(i0 - 1, p7G_J);
          xB_pred[0] = XMX(i0 - 1, p7G_B);
          for (int r = 1; r < 16; r++) {
            xN_p += gm->xsc[p7P_N][p7P_LOOP];
            if (unihit) {
              xB_pred[r] = xN_p + gm->xsc[p7P_N][p7P_MOVE];
            } else {
              xJ_p += gm->xsc[p7P_J][p7P_LOOP];
              xB_pred[r] = p7_FLogsum(xN_p + gm->xsc[p7P_N][p7P_MOVE],
                                      xJ_p + gm->xsc[p7P_J][p7P_MOVE]);
            }
          }
        }
        const __m512 v_xB = _mm512_load_ps(xB_pred);

        uint8_t sym16[16], usym[16];
        __mmask16 umask[16];
        for (int r = 0; r < 16; r++) {
          sym16[r] = dsq[i0 + r];
          float *rc = dp[i0 + r];
          rc[0] = rc[1] = rc[2] = -eslINFINITY;
        }
        const int nsym = qcm_build_sym_masks(sym16, usym, umask);
        const float *mp0 = soa->msc_r[usym[0]];
        const float *ip0 = soa->isc_r[usym[0]];
        const float *mp1 = (nsym > 1) ? soa->msc_r[usym[1]] : mp0;
        const float *ip1 = (nsym > 1) ? soa->isc_r[usym[1]] : ip0;
        const float *mp2 = (nsym > 2) ? soa->msc_r[usym[2]] : mp0;
        const float *ip2 = (nsym > 2) ? soa->isc_r[usym[2]] : ip0;
        const float *mp3 = (nsym > 3) ? soa->msc_r[usym[3]] : mp0;
        const float *ip3 = (nsym > 3) ? soa->isc_r[usym[3]] : ip0;
        const __mmask16 mk1 = (nsym > 1) ? umask[1] : 0;
        const __mmask16 mk2 = (nsym > 2) ? umask[2] : 0;
        const __mmask16 mk3 = (nsym > 3) ? umask[3] : 0;

        float *dp_ptr[16];
        for (int r = 0; r < 16; r++) dp_ptr[r] = dp[i0 + r] + 3;

        __m512 vM1 = v_ninf, vI1 = v_ninf, vD1 = v_ninf;
        __m512 vM2 = v_ninf, vI2 = v_ninf, vD2 = v_ninf;
        __m512 vXE = v_ninf;

        const int s_end = M + 15;
        for (int s = 1; s <= s_end; s++) {
          const int off_k   = base - s;
          const int off_km1 = off_k + 1;

          __m512 vmsc = _mm512_loadu_ps(mp0 + off_k);
          __m512 visc = _mm512_loadu_ps(ip0 + off_k);
          if (mk1) { vmsc = _mm512_mask_loadu_ps(vmsc, mk1, mp1 + off_k); visc = _mm512_mask_loadu_ps(visc, mk1, ip1 + off_k); }
          if (mk2) { vmsc = _mm512_mask_loadu_ps(vmsc, mk2, mp2 + off_k); visc = _mm512_mask_loadu_ps(visc, mk2, ip2 + off_k); }
          if (mk3) { vmsc = _mm512_mask_loadu_ps(vmsc, mk3, mp3 + off_k); visc = _mm512_mask_loadu_ps(visc, mk3, ip3 + off_k); }
          if (__builtin_expect(nsym > 4, 0)) {
            for (int u = 4; u < nsym; u++) {
              vmsc = _mm512_mask_loadu_ps(vmsc, umask[u], soa->msc_r[usym[u]] + off_k);
              visc = _mm512_mask_loadu_ps(visc, umask[u], soa->isc_r[usym[u]] + off_k);
            }
          }

          /* M(i, k): depends on (i-1, k-1) = shift1(v*2, prev_*[s-1]) */
          __m512 vMd = qcm_shift1_ps(vM2, prev_m[s - 1]);
          __m512 vId = qcm_shift1_ps(vI2, prev_i[s - 1]);
          __m512 vDd = qcm_shift1_ps(vD2, prev_d[s - 1]);
          __m512 vmm = _mm512_add_ps(vMd,  _mm512_loadu_ps(soa->tMM_r + off_km1));
          __m512 vim = _mm512_add_ps(vId,  _mm512_loadu_ps(soa->tIM_r + off_km1));
          __m512 vbm = _mm512_add_ps(v_xB, _mm512_loadu_ps(soa->tBM_r + off_km1));
          __m512 vdm = _mm512_add_ps(vDd,  _mm512_loadu_ps(soa->tDM_r + off_km1));
          __m512 vm  = _mm512_add_ps(
                         qcm_p7_flogsum_v16(qcm_p7_flogsum_v16(vmm, vim, v_cut, v_scale),
                                            qcm_p7_flogsum_v16(vbm, vdm, v_cut, v_scale), v_cut, v_scale),
                         vmsc);

          /* I(i, k): depends on (i-1, k) = shift1(v*1, prev_*[s]) */
          __m512 vMu = qcm_shift1_ps(vM1, prev_m[s]);
          __m512 vIu = qcm_shift1_ps(vI1, prev_i[s]);
          __m512 vi  = _mm512_add_ps(
                         qcm_p7_flogsum_v16(_mm512_add_ps(vMu, _mm512_loadu_ps(soa->tMI_r + off_k)),
                                            _mm512_add_ps(vIu, _mm512_loadu_ps(soa->tII_r + off_k)), v_cut, v_scale),
                         visc);

          /* D(i, k): depends on (i, k-1) = same lane in vM1, vD1 */
          __m512 vd  = qcm_p7_flogsum_v16(_mm512_add_ps(vM1, _mm512_loadu_ps(soa->tMD_r + off_km1)),
                                          _mm512_add_ps(vD1, _mm512_loadu_ps(soa->tDD_r + off_km1)), v_cut, v_scale);

          if (is_local) {
            vXE = qcm_p7_flogsum_v16(qcm_p7_flogsum_v16(vm, vd, v_cut, v_scale), vXE, v_cut, v_scale);
          }

          /* Store AoS [M, I, D] sequentially into the 16 rows */
          qcm_pack_mid_aos16(aos_tmp, vm, vi, vd);
          if (__builtin_expect(s >= 16 && s <= M, 1)) {
            for (int r = 0; r < 16; r++) {
              float *d = dp_ptr[r];
              d[0] = aos_tmp[r * 3 + 0];
              d[1] = aos_tmp[r * 3 + 1];
              d[2] = aos_tmp[r * 3 + 2];
              dp_ptr[r] = d + 3;
            }
          } else {
            int r_lo = (s > M) ? (s - M) : 0;
            int r_hi = (s < 16) ? (s - 1) : 15;
            for (int r = r_lo; r <= r_hi; r++) {
              float *d = dp_ptr[r];
              d[0] = aos_tmp[r * 3 + 0];
              d[1] = aos_tmp[r * 3 + 1];
              d[2] = aos_tmp[r * 3 + 2];
              dp_ptr[r] = d + 3;
            }
          }
          if (!is_local && s >= M) {
            int r = s - M;
            m_end[r] = aos_tmp[r * 3 + 0];
            d_end[r] = aos_tmp[r * 3 + 2];
          }

          vM2 = vM1; vI2 = vI1; vD2 = vD1;
          vM1 = vm;  vI1 = vi;  vD1 = vd;
        }

        if (is_local) {
          _mm512_store_ps(xE_arr, vXE);
        } else {
          for (int r = 0; r < 16; r++) xE_arr[r] = p7_FLogsum(m_end[r], d_end[r]);
        }

        /* Update XMX and verify exactness of speculative xB_pred */
        int bad_r = -1;
        for (int r = 0; r < 16; r++) {
          int ii = i0 + r;
          float xE = xE_arr[r];
          XMX(ii, p7G_E) = xE;
          float xJ = p7_FLogsum(XMX(ii - 1, p7G_J) + gm->xsc[p7P_J][p7P_LOOP],
                                xE                 + gm->xsc[p7P_E][p7P_LOOP]);
          XMX(ii, p7G_J) = xJ;
          XMX(ii, p7G_C) = p7_FLogsum(XMX(ii - 1, p7G_C) + gm->xsc[p7P_C][p7P_LOOP],
                                      xE                 + gm->xsc[p7P_E][p7P_MOVE]);
          float xN = XMX(ii - 1, p7G_N) + gm->xsc[p7P_N][p7P_LOOP];
          XMX(ii, p7G_N) = xN;
          float xB = p7_FLogsum(xN + gm->xsc[p7P_N][p7P_MOVE],
                                xJ + gm->xsc[p7P_J][p7P_MOVE]);
          XMX(ii, p7G_B) = xB;
          if (!unihit && r < 15 && xB != xB_pred[r + 1]) {
            bad_r = r + 1;
            break;
          }
        }
        if (__builtin_expect(bad_r >= 0, 0)) {
          int ii = i0 + bad_r;
          int lim = i0 + 15;
          for (; ii <= lim; ii++) {
            qcm_p7_gfwd_scalar_row(ii, M, is_local, dsq, gm, dp, xmx);
          }
          /* Adaptive cooldown: if xJ is still actively changing at end of strip,
             step 1 scalar row at a time until xB matches pure-decay prediction! */
          while (ii <= L) {
            float xN_p = XMX(ii - 1, p7G_N) + gm->xsc[p7P_N][p7P_LOOP];
            float xJ_p = XMX(ii - 1, p7G_J) + gm->xsc[p7P_J][p7P_LOOP];
            float xB_no_e = p7_FLogsum(xN_p + gm->xsc[p7P_N][p7P_MOVE],
                                       xJ_p + gm->xsc[p7P_J][p7P_MOVE]);
            qcm_p7_gfwd_scalar_row(ii, M, is_local, dsq, gm, dp, xmx);
            ii++;
            if (XMX(ii - 1, p7G_B) == xB_no_e) break;
          }
          i = ii - 16; /* for-loop will do i += 16 -> next strip starts at ii */
          if (ii + 15 <= L) {
            const float *rlast = dp[ii - 1];
            prev_m[0] = prev_i[0] = prev_d[0] = -eslINFINITY;
            for (k = 1; k <= M; k++) {
              prev_m[k] = rlast[k * 3 + p7G_M];
              prev_i[k] = rlast[k * 3 + p7G_I];
              prev_d[k] = rlast[k * 3 + p7G_D];
            }
          }
          continue;
        }

        /* Seed prev_m/prev_i/prev_d from row i0 + 15 for next strip */
        if (i0 + 31 <= L) {
          const float *rlast = dp[i0 + 15];
          prev_m[0] = prev_i[0] = prev_d[0] = -eslINFINITY;
          for (k = 1; k <= M; k++) {
            prev_m[k] = rlast[k * 3 + p7G_M];
            prev_i[k] = rlast[k * 3 + p7G_I];
            prev_d[k] = rlast[k * 3 + p7G_D];
          }
        }
      }

      /* Tail rows (< 16 remaining) via exact scalar */
      for (; i <= L; i++) {
        qcm_p7_gfwd_scalar_row(i, M, is_local, dsq, gm, dp, xmx);
      }

      if (opt_sc != NULL) *opt_sc = XMX(L, p7G_C) + gm->xsc[p7P_C][p7P_MOVE];
      gx->M = M;
      gx->L = L;
      return eslOK;
    }
  }
#endif

  for (i = 1; i <= L; i++) {
    float const *rsc = gm->rsc[dsq[i]];
    const float *rp  = dp[i - 1];
    float       *rc  = dp[i];
    const float  xB_prv = XMX(i - 1, p7G_B);
    float        mprev = -eslINFINITY;
    float        dprev = -eslINFINITY;
    float        xE    = -eslINFINITY;
    float        sc;

    rc[0] = rc[1] = rc[2] = -eslINFINITY;

    if (!is_local) {
      for (k = 1; k < M; k++) {
        const float *tp = tsc + (k - 1) * p7P_NTRANS;
        const float *tk = tsc + k * p7P_NTRANS;
        const float *pp = rp + (k - 1) * 3;
        const float *pk = rp + k * 3;
        float *ck = rc + k * 3;

        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mk = sc + rsc[k * p7P_NR + p7P_MSC];
        ck[p7G_M] = mk;

        sc = p7_FLogsum(pk[p7G_M] + tk[p7P_MI],
                        pk[p7G_I] + tk[p7P_II]);
        ck[p7G_I] = sc + rsc[k * p7P_NR + p7P_ISC];

        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        ck[p7G_D] = dprev;
        mprev = mk;
      }
      {
        const float *tp = tsc + (M - 1) * p7P_NTRANS;
        const float *pp = rp + (M - 1) * 3;
        float *cM = rc + M * 3;
        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mM = sc + rsc[M * p7P_NR + p7P_MSC];
        cM[p7G_M] = mM;
        cM[p7G_I] = -eslINFINITY;
        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        cM[p7G_D] = dprev;
        xE = p7_FLogsum(mM, dprev);
      }
    } else {
      for (k = 1; k < M; k++) {
        const float *tp = tsc + (k - 1) * p7P_NTRANS;
        const float *tk = tsc + k * p7P_NTRANS;
        const float *pp = rp + (k - 1) * 3;
        const float *pk = rp + k * 3;
        float *ck = rc + k * 3;

        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mk = sc + rsc[k * p7P_NR + p7P_MSC];
        ck[p7G_M] = mk;

        sc = p7_FLogsum(pk[p7G_M] + tk[p7P_MI],
                        pk[p7G_I] + tk[p7P_II]);
        ck[p7G_I] = sc + rsc[k * p7P_NR + p7P_ISC];

        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        ck[p7G_D] = dprev;
        mprev = mk;

        xE = p7_FLogsum(p7_FLogsum(mk, dprev), xE);
      }
      {
        const float *tp = tsc + (M - 1) * p7P_NTRANS;
        const float *pp = rp + (M - 1) * 3;
        float *cM = rc + M * 3;
        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mM = sc + rsc[M * p7P_NR + p7P_MSC];
        cM[p7G_M] = mM;
        cM[p7G_I] = -eslINFINITY;
        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        cM[p7G_D] = dprev;
        xE = p7_FLogsum(p7_FLogsum(mM, dprev), xE);
      }
    }

    XMX(i, p7G_E) = xE;
    float xJ = p7_FLogsum(XMX(i - 1, p7G_J) + gm->xsc[p7P_J][p7P_LOOP],
                          xE                + gm->xsc[p7P_E][p7P_LOOP]);
    XMX(i, p7G_J) = xJ;
    XMX(i, p7G_C) = p7_FLogsum(XMX(i - 1, p7G_C) + gm->xsc[p7P_C][p7P_LOOP],
                               xE                + gm->xsc[p7P_E][p7P_MOVE]);
    float xN = XMX(i - 1, p7G_N) + gm->xsc[p7P_N][p7P_LOOP];
    XMX(i, p7G_N) = xN;
    XMX(i, p7G_B) = p7_FLogsum(xN + gm->xsc[p7P_N][p7P_MOVE],
                               xJ + gm->xsc[p7P_J][p7P_MOVE]);
  }

  if (opt_sc != NULL) *opt_sc = XMX(L, p7G_C) + gm->xsc[p7P_C][p7P_MOVE];
  gx->M = M;
  gx->L = L;
  return eslOK;
}

int
p7_GForward_ScoreOnly(const ESL_DSQ *dsq, int L, const P7_PROFILE *gm, float *opt_sc)
{
  float const *tsc = gm->tsc;
  int          M   = gm->M;
  int          i, k;
  const int    is_local = p7_profile_IsLocal(gm) ? 1 : 0;
  float        stack_buf[2][3 * 2052];
  float       *heap_buf = NULL;
  float       *rp, *rc;

  p7_FLogsumInit();

#if defined(__AVX512F__)
  if (L >= 16 && gm->xsc[p7P_E][p7P_LOOP] == -eslINFINITY) {
    const QCM_P7_SOA *soa = qcm_get_p7_soa(gm);
    if (soa != NULL) {
      float m_buf[2][QCM_P7_MAXM + 24] __attribute__((aligned(64)));
      float i_buf[2][QCM_P7_MAXM + 24] __attribute__((aligned(64)));
      float d_buf[2][QCM_P7_MAXM + 24] __attribute__((aligned(64)));
      float tmp16[16]                  __attribute__((aligned(64)));
      const __m512 v_ninf  = _mm512_set1_ps(-eslINFINITY);
      const __m512 v_cut   = _mm512_set1_ps(15.7f);
      const __m512 v_scale = _mm512_set1_ps(1000.f);
      const int    base    = M + QCM_P7_PAD;

      float *prev_m = m_buf[0], *next_m = m_buf[1];
      float *prev_i = i_buf[0], *next_i = i_buf[1];
      float *prev_d = d_buf[0], *next_d = d_buf[1];
      for (k = 0; k <= M + 20; k++) {
        prev_m[k] = prev_i[k] = prev_d[k] = -eslINFINITY;
        next_m[k] = next_i[k] = next_d[k] = -eslINFINITY;
      }

      float xN = 0.0f;
      float xB = gm->xsc[p7P_N][p7P_MOVE];
      float xE = -eslINFINITY, xC = -eslINFINITY;

      i = 1;
      for (; i + 15 <= L; i += 16) {
        const int i0 = i;
        float xB_arr[16] __attribute__((aligned(64)));
        float xE_arr[16] __attribute__((aligned(64)));
        float m_end[16], d_end[16];
        xB_arr[0] = xB;
        float xN_tmp = xN;
        for (int r = 1; r < 16; r++) {
          xN_tmp += gm->xsc[p7P_N][p7P_LOOP];
          xB_arr[r] = xN_tmp + gm->xsc[p7P_N][p7P_MOVE];
        }
        const __m512 v_xB = _mm512_load_ps(xB_arr);

        uint8_t sym16[16], usym[16];
        __mmask16 umask[16];
        for (int r = 0; r < 16; r++) sym16[r] = dsq[i0 + r];
        const int nsym = qcm_build_sym_masks(sym16, usym, umask);
        const float *mp0 = soa->msc_r[usym[0]];
        const float *ip0 = soa->isc_r[usym[0]];
        const float *mp1 = (nsym > 1) ? soa->msc_r[usym[1]] : mp0;
        const float *ip1 = (nsym > 1) ? soa->isc_r[usym[1]] : ip0;
        const float *mp2 = (nsym > 2) ? soa->msc_r[usym[2]] : mp0;
        const float *ip2 = (nsym > 2) ? soa->isc_r[usym[2]] : ip0;
        const float *mp3 = (nsym > 3) ? soa->msc_r[usym[3]] : mp0;
        const float *ip3 = (nsym > 3) ? soa->isc_r[usym[3]] : ip0;
        const __mmask16 mk1 = (nsym > 1) ? umask[1] : 0;
        const __mmask16 mk2 = (nsym > 2) ? umask[2] : 0;
        const __mmask16 mk3 = (nsym > 3) ? umask[3] : 0;

        __m512 vM1 = v_ninf, vI1 = v_ninf, vD1 = v_ninf;
        __m512 vM2 = v_ninf, vI2 = v_ninf, vD2 = v_ninf;
        __m512 vXE = v_ninf;

        const int s_end = M + 15;
        for (int s = 1; s <= s_end; s++) {
          const int off_k   = base - s;
          const int off_km1 = off_k + 1;

          __m512 vmsc = _mm512_loadu_ps(mp0 + off_k);
          __m512 visc = _mm512_loadu_ps(ip0 + off_k);
          if (mk1) { vmsc = _mm512_mask_loadu_ps(vmsc, mk1, mp1 + off_k); visc = _mm512_mask_loadu_ps(visc, mk1, ip1 + off_k); }
          if (mk2) { vmsc = _mm512_mask_loadu_ps(vmsc, mk2, mp2 + off_k); visc = _mm512_mask_loadu_ps(visc, mk2, ip2 + off_k); }
          if (mk3) { vmsc = _mm512_mask_loadu_ps(vmsc, mk3, mp3 + off_k); visc = _mm512_mask_loadu_ps(visc, mk3, ip3 + off_k); }
          if (__builtin_expect(nsym > 4, 0)) {
            for (int u = 4; u < nsym; u++) {
              vmsc = _mm512_mask_loadu_ps(vmsc, umask[u], soa->msc_r[usym[u]] + off_k);
              visc = _mm512_mask_loadu_ps(visc, umask[u], soa->isc_r[usym[u]] + off_k);
            }
          }

          __m512 vMd = qcm_shift1_ps(vM2, prev_m[s - 1]);
          __m512 vId = qcm_shift1_ps(vI2, prev_i[s - 1]);
          __m512 vDd = qcm_shift1_ps(vD2, prev_d[s - 1]);
          __m512 vmm = _mm512_add_ps(vMd,  _mm512_loadu_ps(soa->tMM_r + off_km1));
          __m512 vim = _mm512_add_ps(vId,  _mm512_loadu_ps(soa->tIM_r + off_km1));
          __m512 vbm = _mm512_add_ps(v_xB, _mm512_loadu_ps(soa->tBM_r + off_km1));
          __m512 vdm = _mm512_add_ps(vDd,  _mm512_loadu_ps(soa->tDM_r + off_km1));
          __m512 vm  = _mm512_add_ps(
                         qcm_p7_flogsum_v16(qcm_p7_flogsum_v16(vmm, vim, v_cut, v_scale),
                                            qcm_p7_flogsum_v16(vbm, vdm, v_cut, v_scale), v_cut, v_scale),
                         vmsc);

          __m512 vMu = qcm_shift1_ps(vM1, prev_m[s]);
          __m512 vIu = qcm_shift1_ps(vI1, prev_i[s]);
          __m512 vi  = _mm512_add_ps(
                         qcm_p7_flogsum_v16(_mm512_add_ps(vMu, _mm512_loadu_ps(soa->tMI_r + off_k)),
                                            _mm512_add_ps(vIu, _mm512_loadu_ps(soa->tII_r + off_k)), v_cut, v_scale),
                         visc);

          __m512 vd  = qcm_p7_flogsum_v16(_mm512_add_ps(vM1, _mm512_loadu_ps(soa->tMD_r + off_km1)),
                                          _mm512_add_ps(vD1, _mm512_loadu_ps(soa->tDD_r + off_km1)), v_cut, v_scale);

          if (is_local) {
            vXE = qcm_p7_flogsum_v16(qcm_p7_flogsum_v16(vm, vd, v_cut, v_scale), vXE, v_cut, v_scale);
          }

          /* Extract lane 15 (row i0+15) for next strip */
          if (s >= 16) {
            int k15 = s - 15;
            next_m[k15] = _mm_cvtss_f32(_mm_shuffle_ps(_mm512_extractf32x4_ps(vm, 3), _mm512_extractf32x4_ps(vm, 3), 0xFF));
            next_i[k15] = _mm_cvtss_f32(_mm_shuffle_ps(_mm512_extractf32x4_ps(vi, 3), _mm512_extractf32x4_ps(vi, 3), 0xFF));
            next_d[k15] = _mm_cvtss_f32(_mm_shuffle_ps(_mm512_extractf32x4_ps(vd, 3), _mm512_extractf32x4_ps(vd, 3), 0xFF));
          }
          if (!is_local && s >= M) {
            int r = s - M;
            _mm512_store_ps(tmp16, vm); m_end[r] = tmp16[r];
            _mm512_store_ps(tmp16, vd); d_end[r] = tmp16[r];
          }

          vM2 = vM1; vI2 = vI1; vD2 = vD1;
          vM1 = vm;  vI1 = vi;  vD1 = vd;
        }

        if (is_local) {
          _mm512_store_ps(xE_arr, vXE);
        } else {
          for (int r = 0; r < 16; r++) xE_arr[r] = p7_FLogsum(m_end[r], d_end[r]);
        }

        for (int r = 0; r < 16; r++) {
          xE = xE_arr[r];
          xC = p7_FLogsum(xC + gm->xsc[p7P_C][p7P_LOOP], xE + gm->xsc[p7P_E][p7P_MOVE]);
          xN = xN + gm->xsc[p7P_N][p7P_LOOP];
          xB = xN + gm->xsc[p7P_N][p7P_MOVE];
        }

        float *t;
        t = prev_m; prev_m = next_m; next_m = t;
        t = prev_i; prev_i = next_i; next_i = t;
        t = prev_d; prev_d = next_d; next_d = t;
      }

      /* Tail rows (< 16) via scalar using prev_m/i/d */
      for (; i <= L; i++) {
        float const *rsc = gm->rsc[dsq[i]];
        const float xB_prv = xB;
        float mprev = -eslINFINITY, dprev = -eslINFINITY;
        xE = -eslINFINITY;
        next_m[0] = next_i[0] = next_d[0] = -eslINFINITY;
        for (k = 1; k < M; k++) {
          const float *tp = tsc + (k - 1) * p7P_NTRANS;
          const float *tk = tsc + k * p7P_NTRANS;
          float sc = p7_FLogsum(p7_FLogsum(prev_m[k - 1] + tp[p7P_MM], prev_i[k - 1] + tp[p7P_IM]),
                                p7_FLogsum(xB_prv        + tp[p7P_BM], prev_d[k - 1] + tp[p7P_DM]));
          float mk = sc + rsc[k * p7P_NR + p7P_MSC];
          next_m[k] = mk;
          next_i[k] = p7_FLogsum(prev_m[k] + tk[p7P_MI], prev_i[k] + tk[p7P_II]) + rsc[k * p7P_NR + p7P_ISC];
          dprev = p7_FLogsum(mprev + tp[p7P_MD], dprev + tp[p7P_DD]);
          next_d[k] = dprev;
          mprev = mk;
          if (is_local) xE = p7_FLogsum(p7_FLogsum(mk, dprev), xE);
        }
        {
          const float *tp = tsc + (M - 1) * p7P_NTRANS;
          float sc = p7_FLogsum(p7_FLogsum(prev_m[M - 1] + tp[p7P_MM], prev_i[M - 1] + tp[p7P_IM]),
                                p7_FLogsum(xB_prv        + tp[p7P_BM], prev_d[M - 1] + tp[p7P_DM]));
          float mM = sc + rsc[M * p7P_NR + p7P_MSC];
          next_m[M] = mM;
          next_i[M] = -eslINFINITY;
          dprev = p7_FLogsum(mprev + tp[p7P_MD], dprev + tp[p7P_DD]);
          next_d[M] = dprev;
          if (!is_local) xE = p7_FLogsum(mM, dprev);
          else           xE = p7_FLogsum(p7_FLogsum(mM, dprev), xE);
        }
        xC = p7_FLogsum(xC + gm->xsc[p7P_C][p7P_LOOP], xE + gm->xsc[p7P_E][p7P_MOVE]);
        xN = xN + gm->xsc[p7P_N][p7P_LOOP];
        xB = xN + gm->xsc[p7P_N][p7P_MOVE];
        float *t;
        t = prev_m; prev_m = next_m; next_m = t;
        t = prev_i; prev_i = next_i; next_i = t;
        t = prev_d; prev_d = next_d; next_d = t;
      }

      if (opt_sc != NULL) *opt_sc = xC + gm->xsc[p7P_C][p7P_MOVE];
      return eslOK;
    }
  }
#endif

  if (M <= 2050) {
    rp = stack_buf[0];
    rc = stack_buf[1];
  } else {
    heap_buf = (float *)malloc((size_t)2 * (size_t)(M + 1) * 3 * sizeof(float));
    if (!heap_buf) return eslEMEM;
    rp = heap_buf;
    rc = heap_buf + (size_t)(M + 1) * 3;
  }

  float xN = 0.0f;
  float xB = gm->xsc[p7P_N][p7P_MOVE];
  float xE = -eslINFINITY, xC = -eslINFINITY, xJ = -eslINFINITY;
  for (k = 0; k <= M; k++)
    rp[k*3 + p7G_M] = rp[k*3 + p7G_I] = rp[k*3 + p7G_D] = -eslINFINITY;

  for (i = 1; i <= L; i++) {
    float const *rsc = gm->rsc[dsq[i]];
    const float  xB_prv = xB;
    float        mprev = -eslINFINITY;
    float        dprev = -eslINFINITY;
    float        sc;
    xE = -eslINFINITY;

    rc[0] = rc[1] = rc[2] = -eslINFINITY;

    if (!is_local) {
      for (k = 1; k < M; k++) {
        const float *tp = tsc + (k - 1) * p7P_NTRANS;
        const float *tk = tsc + k * p7P_NTRANS;
        const float *pp = rp + (k - 1) * 3;
        const float *pk = rp + k * 3;
        float *ck = rc + k * 3;

        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mk = sc + rsc[k * p7P_NR + p7P_MSC];
        ck[p7G_M] = mk;

        sc = p7_FLogsum(pk[p7G_M] + tk[p7P_MI],
                        pk[p7G_I] + tk[p7P_II]);
        ck[p7G_I] = sc + rsc[k * p7P_NR + p7P_ISC];

        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        ck[p7G_D] = dprev;
        mprev = mk;
      }
      {
        const float *tp = tsc + (M - 1) * p7P_NTRANS;
        const float *pp = rp + (M - 1) * 3;
        float *cM = rc + M * 3;
        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mM = sc + rsc[M * p7P_NR + p7P_MSC];
        cM[p7G_M] = mM;
        cM[p7G_I] = -eslINFINITY;
        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        cM[p7G_D] = dprev;
        xE = p7_FLogsum(mM, dprev);
      }
    } else {
      for (k = 1; k < M; k++) {
        const float *tp = tsc + (k - 1) * p7P_NTRANS;
        const float *tk = tsc + k * p7P_NTRANS;
        const float *pp = rp + (k - 1) * 3;
        const float *pk = rp + k * 3;
        float *ck = rc + k * 3;

        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mk = sc + rsc[k * p7P_NR + p7P_MSC];
        ck[p7G_M] = mk;

        sc = p7_FLogsum(pk[p7G_M] + tk[p7P_MI],
                        pk[p7G_I] + tk[p7P_II]);
        ck[p7G_I] = sc + rsc[k * p7P_NR + p7P_ISC];

        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        ck[p7G_D] = dprev;
        mprev = mk;

        xE = p7_FLogsum(p7_FLogsum(mk, dprev), xE);
      }
      {
        const float *tp = tsc + (M - 1) * p7P_NTRANS;
        const float *pp = rp + (M - 1) * 3;
        float *cM = rc + M * 3;
        sc = p7_FLogsum(p7_FLogsum(pp[p7G_M] + tp[p7P_MM],
                                   pp[p7G_I] + tp[p7P_IM]),
                        p7_FLogsum(xB_prv    + tp[p7P_BM],
                                   pp[p7G_D] + tp[p7P_DM]));
        float mM = sc + rsc[M * p7P_NR + p7P_MSC];
        cM[p7G_M] = mM;
        cM[p7G_I] = -eslINFINITY;
        dprev = p7_FLogsum(mprev + tp[p7P_MD],
                           dprev + tp[p7P_DD]);
        cM[p7G_D] = dprev;
        xE = p7_FLogsum(p7_FLogsum(mM, dprev), xE);
      }
    }

    xJ = p7_FLogsum(xJ + gm->xsc[p7P_J][p7P_LOOP], xE + gm->xsc[p7P_E][p7P_LOOP]);
    xC = p7_FLogsum(xC + gm->xsc[p7P_C][p7P_LOOP], xE + gm->xsc[p7P_E][p7P_MOVE]);
    xN = xN + gm->xsc[p7P_N][p7P_LOOP];
    xB = p7_FLogsum(xN + gm->xsc[p7P_N][p7P_MOVE], xJ + gm->xsc[p7P_J][p7P_MOVE]);

    float *tmp = rp; rp = rc; rc = tmp;
  }

  if (opt_sc != NULL) *opt_sc = xC + gm->xsc[p7P_C][p7P_MOVE];
  free(heap_buf);
  return eslOK;
}

int
p7_GBackward(const ESL_DSQ *dsq, int L, const P7_PROFILE *gm, P7_GMX *gx, float *opt_sc)
{
  float const *tsc  = gm->tsc;
  float const *rsc  = NULL;
  float      **dp   = gx->dp;
  float       *xmx  = gx->xmx;
  int          M    = gm->M;
  int          i, k;
  const int    is_local = p7_profile_IsLocal(gm) ? 1 : 0;

  p7_FLogsumInit();

  /* Initialize the L row. */
  XMX(L,p7G_J) = XMX(L,p7G_B) = XMX(L,p7G_N) = -eslINFINITY;
  XMX(L,p7G_C) = gm->xsc[p7P_C][p7P_MOVE];
  float xE_L   = XMX(L,p7G_C) + gm->xsc[p7P_E][p7P_MOVE];
  XMX(L,p7G_E) = xE_L;

#if defined(__AVX512F__)
  if (L >= 17) {
    const QCM_P7_SOA *soa = qcm_get_p7_soa(gm);
    if (soa != NULL) {
      float prev_m_raw[QCM_P7_MAXM + 40] __attribute__((aligned(64)));
      float prev_i_raw[QCM_P7_MAXM + 40] __attribute__((aligned(64)));
      float aos_tmp[48]                  __attribute__((aligned(64)));
      float *prev_m = prev_m_raw + 16;
      float *prev_i = prev_i_raw + 16;
      const __m512 v_ninf  = _mm512_set1_ps(-eslINFINITY);
      const __m512 v_cut   = _mm512_set1_ps(15.7f);
      const __m512 v_scale = _mm512_set1_ps(1000.f);
      const int    unihit  = (gm->xsc[p7P_E][p7P_LOOP] == -eslINFINITY) ? 1 : 0;
      const int    bm_skip = soa->bm_gt1_all_ninf;

      for (k = -16; k <= M + 20; k++) prev_m[k] = prev_i[k] = -eslINFINITY;
      {
        float *rL = dp[L];
        rL[M * 3 + p7G_M] = rL[M * 3 + p7G_D] = xE_L;
        rL[M * 3 + p7G_I] = -eslINFINITY;
        prev_m[M] = xE_L;
        prev_i[M] = -eslINFINITY;
        float dnext = xE_L;
        if (!is_local) {
          for (k = M - 1; k >= 1; k--) {
            float mk = dnext + soa->tMD[k];
            dnext    = dnext + soa->tDD[k];
            prev_m[k] = rL[k * 3 + p7G_M] = mk;
            rL[k * 3 + p7G_D] = dnext;
            prev_i[k] = rL[k * 3 + p7G_I] = -eslINFINITY;
          }
        } else {
          for (k = M - 1; k >= 1; k--) {
            float mk = p7_FLogsum(xE_L, dnext + soa->tMD[k]);
            dnext    = p7_FLogsum(xE_L, dnext + soa->tDD[k]);
            prev_m[k] = rL[k * 3 + p7G_M] = mk;
            rL[k * 3 + p7G_D] = dnext;
            prev_i[k] = rL[k * 3 + p7G_I] = -eslINFINITY;
          }
        }
      }

      i = L - 1;
      for (; i >= 16; i -= 16) {
        const int i0 = i; /* lanes r=0..15 process rows i0 - r */
        float xE_pred[16] __attribute__((aligned(64)));
        float xB_arr[16]  __attribute__((aligned(64)));
        {
          float xC_p = XMX(i0 + 1, p7G_C);
          float xJ_p = XMX(i0 + 1, p7G_J);
          for (int r = 0; r < 16; r++) {
            xC_p += gm->xsc[p7P_C][p7P_LOOP];
            if (unihit) {
              xE_pred[r] = xC_p + gm->xsc[p7P_E][p7P_MOVE];
            } else {
              xJ_p += gm->xsc[p7P_J][p7P_LOOP];
              xE_pred[r] = p7_FLogsum(xJ_p + gm->xsc[p7P_E][p7P_LOOP],
                                      xC_p + gm->xsc[p7P_E][p7P_MOVE]);
            }
          }
        }
        const __m512 v_xE = _mm512_load_ps(xE_pred);

        uint8_t sym16[16], usym[16];
        __mmask16 umask[16];
        for (int r = 0; r < 16; r++) sym16[r] = dsq[i0 + 1 - r];
        const int nsym = qcm_build_sym_masks(sym16, usym, umask);
        const float *mp0 = soa->msc[usym[0]];
        const float *ip0 = soa->isc[usym[0]];
        const float *mp1 = (nsym > 1) ? soa->msc[usym[1]] : mp0;
        const float *ip1 = (nsym > 1) ? soa->isc[usym[1]] : ip0;
        const float *mp2 = (nsym > 2) ? soa->msc[usym[2]] : mp0;
        const float *ip2 = (nsym > 2) ? soa->isc[usym[2]] : ip0;
        const float *mp3 = (nsym > 3) ? soa->msc[usym[3]] : mp0;
        const float *ip3 = (nsym > 3) ? soa->isc[usym[3]] : ip0;
        const __mmask16 mk1 = (nsym > 1) ? umask[1] : 0;
        const __mmask16 mk2 = (nsym > 2) ? umask[2] : 0;
        const __mmask16 mk3 = (nsym > 3) ? umask[3] : 0;

        float *dp_ptr[16];
        for (int r = 0; r < 16; r++) dp_ptr[r] = dp[i0 - r] + M * 3;

        __m512 vM1 = v_ninf, vI1 = v_ninf, vD1 = v_ninf;
        __m512 vM2 = v_ninf, vI2 = v_ninf, vD2 = v_ninf;

        /* s = 0 .. M + 14; lane r computes k = M - s + r */
        const int s_end = M + 14;
        for (int s = 0; s <= s_end; s++) {
          const int k0 = M - s;
          __m512 vm, vi, vd;

          if (__builtin_expect(s == 0, 0)) {
            vm = _mm512_mask_mov_ps(v_ninf, 0x0001u, v_xE);
            vd = vm;
            vi = v_ninf;
          } else {
            __m512 vmsc1 = _mm512_loadu_ps(mp0 + k0 + 1);
            __m512 visc0 = _mm512_loadu_ps(ip0 + k0);
            if (mk1) { vmsc1 = _mm512_mask_loadu_ps(vmsc1, mk1, mp1 + k0 + 1); visc0 = _mm512_mask_loadu_ps(visc0, mk1, ip1 + k0); }
            if (mk2) { vmsc1 = _mm512_mask_loadu_ps(vmsc1, mk2, mp2 + k0 + 1); visc0 = _mm512_mask_loadu_ps(visc0, mk2, ip2 + k0); }
            if (mk3) { vmsc1 = _mm512_mask_loadu_ps(vmsc1, mk3, mp3 + k0 + 1); visc0 = _mm512_mask_loadu_ps(visc0, mk3, ip3 + k0); }
            if (__builtin_expect(nsym > 4, 0)) {
              for (int u = 4; u < nsym; u++) {
                vmsc1 = _mm512_mask_loadu_ps(vmsc1, umask[u], soa->msc[usym[u]] + k0 + 1);
                visc0 = _mm512_mask_loadu_ps(visc0, umask[u], soa->isc[usym[u]] + k0);
              }
            }

            /* M[i+1, k+1] = shift1(vM2, prev_m[k0 + 1]); I[i+1, k] = shift1(vI1, prev_i[k0]) */
            __m512 vMn1 = qcm_shift1_ps(vM2, prev_m[k0 + 1]);
            __m512 vIn0 = qcm_shift1_ps(vI1, prev_i[k0]);

            __m512 t_mm = _mm512_add_ps(_mm512_add_ps(vMn1, _mm512_loadu_ps(soa->tMM + k0)), vmsc1);
            __m512 t_mi = _mm512_add_ps(_mm512_add_ps(vIn0, _mm512_loadu_ps(soa->tMI + k0)), visc0);
            __m512 t_im = _mm512_add_ps(_mm512_add_ps(vMn1, _mm512_loadu_ps(soa->tIM + k0)), vmsc1);
            __m512 t_ii = _mm512_add_ps(_mm512_add_ps(vIn0, _mm512_loadu_ps(soa->tII + k0)), visc0);
            __m512 t_dm = _mm512_add_ps(_mm512_add_ps(vMn1, _mm512_loadu_ps(soa->tDM + k0)), vmsc1);

            __m512 t_md = _mm512_add_ps(vD1, _mm512_loadu_ps(soa->tMD + k0));
            __m512 t_dd = _mm512_add_ps(vD1, _mm512_loadu_ps(soa->tDD + k0));

            if (!is_local) {
              vm = qcm_p7_flogsum_v16(qcm_p7_flogsum_v16(t_mm, t_mi, v_cut, v_scale), t_md, v_cut, v_scale);
              vd = qcm_p7_flogsum_v16(t_dm, t_dd, v_cut, v_scale);
            } else {
              vm = qcm_p7_flogsum_v16(qcm_p7_flogsum_v16(t_mm, t_mi, v_cut, v_scale),
                                      qcm_p7_flogsum_v16(v_xE, t_md, v_cut, v_scale), v_cut, v_scale);
              vd = qcm_p7_flogsum_v16(t_dm, qcm_p7_flogsum_v16(t_dd, v_xE, v_cut, v_scale), v_cut, v_scale);
            }
            vi = qcm_p7_flogsum_v16(t_im, t_ii, v_cut, v_scale);

            if (__builtin_expect(s < 16, 0)) {
              __mmask16 m_atM = (__mmask16)(1u << s);
              __mmask16 m_ltM = (__mmask16)((1u << s) - 1u);
              vm = _mm512_mask_mov_ps(_mm512_mask_mov_ps(v_ninf, m_ltM, vm), m_atM, v_xE);
              vd = _mm512_mask_mov_ps(_mm512_mask_mov_ps(v_ninf, m_ltM, vd), m_atM, v_xE);
              vi = _mm512_mask_mov_ps(v_ninf, m_ltM, vi);
            }
          }

          /* Store AoS [M, I, D] sequentially downwards into the 16 rows */
          qcm_pack_mid_aos16(aos_tmp, vm, vi, vd);
          if (__builtin_expect(s >= 15 && s <= M - 1, 1)) {
            for (int r = 0; r < 16; r++) {
              float *d = dp_ptr[r];
              d[0] = aos_tmp[r * 3 + 0];
              d[1] = aos_tmp[r * 3 + 1];
              d[2] = aos_tmp[r * 3 + 2];
              dp_ptr[r] = d - 3;
            }
          } else {
            int r_lo = (s >= M) ? (s - M + 1) : 0;
            int r_hi = (s < 15) ? s : 15;
            for (int r = r_lo; r <= r_hi; r++) {
              float *d = dp_ptr[r];
              d[0] = aos_tmp[r * 3 + 0];
              d[1] = aos_tmp[r * 3 + 1];
              d[2] = aos_tmp[r * 3 + 2];
              dp_ptr[r] = d - 3;
            }
          }

          vM2 = vM1; vI2 = vI1; vD2 = vD1;
          vM1 = vm;  vI1 = vi;  vD1 = vd;
        }

        /* Compute exact xB[i0 - r] for all 16 rows in 16-wide AVX-512 (exact ascending k=1..M!) */
        if (bm_skip) {
          const float tBM0 = soa->tBM[0];
          for (int r = 0; r < 16; r++) {
            xB_arr[r] = (dp[i0 + 1 - r][3 + p7G_M] + tBM0) + soa->msc[sym16[r]][1];
          }
        } else {
          float mcol[16] __attribute__((aligned(64)));
          const float *m_src[16];
          for (int r = 0; r < 16; r++) m_src[r] = dp[i0 + 1 - r] + 3 + p7G_M;
          for (int r = 0; r < 16; r++) { mcol[r] = m_src[r][0]; m_src[r] += 3; }
          __m512 vmsc = _mm512_set1_ps(mp0[1]);
          if (mk1) vmsc = _mm512_mask_mov_ps(vmsc, mk1, _mm512_set1_ps(mp1[1]));
          if (mk2) vmsc = _mm512_mask_mov_ps(vmsc, mk2, _mm512_set1_ps(mp2[1]));
          if (mk3) vmsc = _mm512_mask_mov_ps(vmsc, mk3, _mm512_set1_ps(mp3[1]));
          if (__builtin_expect(nsym > 4, 0)) {
            for (int u = 4; u < nsym; u++) vmsc = _mm512_mask_mov_ps(vmsc, umask[u], _mm512_set1_ps(soa->msc[usym[u]][1]));
          }
          __m512 vXB = _mm512_add_ps(_mm512_add_ps(_mm512_load_ps(mcol), _mm512_set1_ps(soa->tBM[0])), vmsc);
          for (k = 2; k <= M; k++) {
            for (int r = 0; r < 16; r++) { mcol[r] = m_src[r][0]; m_src[r] += 3; }
            vmsc = _mm512_set1_ps(mp0[k]);
            if (mk1) vmsc = _mm512_mask_mov_ps(vmsc, mk1, _mm512_set1_ps(mp1[k]));
            if (mk2) vmsc = _mm512_mask_mov_ps(vmsc, mk2, _mm512_set1_ps(mp2[k]));
            if (mk3) vmsc = _mm512_mask_mov_ps(vmsc, mk3, _mm512_set1_ps(mp3[k]));
            if (__builtin_expect(nsym > 4, 0)) {
              for (int u = 4; u < nsym; u++) vmsc = _mm512_mask_mov_ps(vmsc, umask[u], _mm512_set1_ps(soa->msc[usym[u]][k]));
            }
            __m512 vterm = _mm512_add_ps(_mm512_add_ps(_mm512_load_ps(mcol), _mm512_set1_ps(soa->tBM[k - 1])), vmsc);
            vXB = qcm_p7_flogsum_v16(vXB, vterm, v_cut, v_scale);
          }
          _mm512_store_ps(xB_arr, vXB);
        }

        /* Update XMX and verify exactness of speculative xE_pred */
        int bad_r = -1;
        for (int r = 0; r < 16; r++) {
          int ii = i0 - r;
          float xB = xB_arr[r];
          float xJ = p7_FLogsum(XMX(ii + 1, p7G_J) + gm->xsc[p7P_J][p7P_LOOP],
                                xB                 + gm->xsc[p7P_J][p7P_MOVE]);
          float xC = XMX(ii + 1, p7G_C) + gm->xsc[p7P_C][p7P_LOOP];
          float xE = p7_FLogsum(xJ + gm->xsc[p7P_E][p7P_LOOP],
                                xC + gm->xsc[p7P_E][p7P_MOVE]);
          if (!unihit && xE != xE_pred[r]) {
            bad_r = r;
            break;
          }
          XMX(ii, p7G_B) = xB;
          XMX(ii, p7G_J) = xJ;
          XMX(ii, p7G_C) = xC;
          XMX(ii, p7G_E) = xE;
          XMX(ii, p7G_N) = p7_FLogsum(XMX(ii + 1, p7G_N) + gm->xsc[p7P_N][p7P_LOOP],
                                      xB                 + gm->xsc[p7P_N][p7P_MOVE]);
        }
        if (__builtin_expect(bad_r >= 0, 0)) {
          int ii = i0 - bad_r;
          int lim = i0 - 15;
          for (; ii >= lim; ii--) {
            qcm_p7_gbck_scalar_row(ii, M, is_local, dsq, gm, dp, xmx);
          }
          /* Adaptive cooldown: step 1 scalar row at a time until xE matches pure-decay prediction */
          while (ii >= 16) {
            float xC_p = XMX(ii + 1, p7G_C) + gm->xsc[p7P_C][p7P_LOOP];
            float xJ_p = XMX(ii + 1, p7G_J) + gm->xsc[p7P_J][p7P_LOOP];
            float xE_no_b = p7_FLogsum(xJ_p + gm->xsc[p7P_E][p7P_LOOP],
                                       xC_p + gm->xsc[p7P_E][p7P_MOVE]);
            qcm_p7_gbck_scalar_row(ii, M, is_local, dsq, gm, dp, xmx);
            ii--;
            if (XMX(ii + 1, p7G_E) == xE_no_b) break;
          }
          i = ii + 16; /* for-loop will do i -= 16 -> next strip starts at ii */
          if (ii >= 16) {
            const float *rlast = dp[ii + 1];
            for (k = 1; k <= M; k++) {
              prev_m[k] = rlast[k * 3 + p7G_M];
              prev_i[k] = rlast[k * 3 + p7G_I];
            }
          }
          continue;
        }

        /* Seed prev_m/prev_i from row i0 - 15 for next backward strip */
        if (i0 - 16 >= 16) {
          const float *rlast = dp[i0 - 15];
          for (k = 1; k <= M; k++) {
            prev_m[k] = rlast[k * 3 + p7G_M];
            prev_i[k] = rlast[k * 3 + p7G_I];
          }
        }
      }

      /* Tail rows (i down to 1) via exact scalar */
      for (; i >= 1; i--) {
        qcm_p7_gbck_scalar_row(i, M, is_local, dsq, gm, dp, xmx);
      }

      /* At i=0, only N,B states are reachable. */
      rsc = gm->rsc[dsq[1]];
      {
        const float *r1 = dp[1];
        float xB = r1[3 + p7G_M] + tsc[p7P_BM] + rsc[p7P_NR + p7P_MSC];
        for (k = 2; k <= M; k++)
          xB = p7_FLogsum(xB, r1[k * 3 + p7G_M] + tsc[(k - 1) * p7P_NTRANS + p7P_BM] + rsc[k * p7P_NR + p7P_MSC]);
        XMX(0, p7G_B) = xB;
        XMX(0, p7G_J) = -eslINFINITY;
        XMX(0, p7G_C) = -eslINFINITY;
        XMX(0, p7G_E) = -eslINFINITY;
        XMX(0, p7G_N) = p7_FLogsum(XMX(1, p7G_N) + gm->xsc[p7P_N][p7P_LOOP],
                                   xB            + gm->xsc[p7P_N][p7P_MOVE]);
        float *r0 = dp[0];
        for (k = M; k >= 1; k--)
          r0[k * 3 + p7G_M] = r0[k * 3 + p7G_I] = r0[k * 3 + p7G_D] = -eslINFINITY;
      }

      if (opt_sc != NULL) *opt_sc = XMX(0, p7G_N);
      gx->M = M;
      gx->L = L;
      return eslOK;
    }
  }
#endif

  {
    float *rL = dp[L];
    rL[M*3 + p7G_M] = rL[M*3 + p7G_D] = xE_L;
    rL[M*3 + p7G_I] = -eslINFINITY;
    float dnext = xE_L;
    if (!is_local) {
      for (k = M - 1; k >= 1; k--) {
        const float *tk = tsc + k * p7P_NTRANS;
        float *ck = rL + k * 3;
        ck[p7G_M] = dnext + tk[p7P_MD];
        dnext     = dnext + tk[p7P_DD];
        ck[p7G_D] = dnext;
        ck[p7G_I] = -eslINFINITY;
      }
    } else {
      for (k = M - 1; k >= 1; k--) {
        const float *tk = tsc + k * p7P_NTRANS;
        float *ck = rL + k * 3;
        ck[p7G_M] = p7_FLogsum(xE_L, dnext + tk[p7P_MD]);
        dnext     = p7_FLogsum(xE_L, dnext + tk[p7P_DD]);
        ck[p7G_D] = dnext;
        ck[p7G_I] = -eslINFINITY;
      }
    }
  }

  /* Main recursion */
  for (i = L - 1; i >= 1; i--) {
    rsc = gm->rsc[dsq[i + 1]];
    const float *rn = dp[i + 1];
    float       *rc = dp[i];

    float xB = rn[3 + p7G_M] + tsc[p7P_BM] + rsc[p7P_NR + p7P_MSC];
    for (k = 2; k <= M; k++)
      xB = p7_FLogsum(xB, rn[k*3 + p7G_M] + tsc[(k - 1)*p7P_NTRANS + p7P_BM] + rsc[k*p7P_NR + p7P_MSC]);
    XMX(i, p7G_B) = xB;

    float xJ = p7_FLogsum(XMX(i + 1, p7G_J) + gm->xsc[p7P_J][p7P_LOOP],
                          xB                + gm->xsc[p7P_J][p7P_MOVE]);
    XMX(i, p7G_J) = xJ;
    float xC = XMX(i + 1, p7G_C) + gm->xsc[p7P_C][p7P_LOOP];
    XMX(i, p7G_C) = xC;
    float xE = p7_FLogsum(xJ + gm->xsc[p7P_E][p7P_LOOP],
                          xC + gm->xsc[p7P_E][p7P_MOVE]);
    XMX(i, p7G_E) = xE;
    XMX(i, p7G_N) = p7_FLogsum(XMX(i + 1, p7G_N) + gm->xsc[p7P_N][p7P_LOOP],
                               xB                + gm->xsc[p7P_N][p7P_MOVE]);

    rc[M*3 + p7G_M] = rc[M*3 + p7G_D] = xE;
    rc[M*3 + p7G_I] = -eslINFINITY;
    float dnext = xE;

    if (!is_local) {
      for (k = M - 1; k >= 1; k--) {
        const float *tk = tsc + k * p7P_NTRANS;
        const float  mn1 = rn[(k + 1)*3 + p7G_M];
        const float  in0 = rn[k*3       + p7G_I];
        const float  m1  = rsc[(k + 1)*p7P_NR + p7P_MSC];
        const float  i0  = rsc[k*p7P_NR       + p7P_ISC];
        float *ck = rc + k * 3;

        ck[p7G_M] = p7_FLogsum(p7_FLogsum(mn1 + tk[p7P_MM] + m1,
                                          in0 + tk[p7P_MI] + i0),
                               dnext + tk[p7P_MD]);
        ck[p7G_I] = p7_FLogsum(mn1 + tk[p7P_IM] + m1,
                               in0 + tk[p7P_II] + i0);
        dnext     = p7_FLogsum(mn1 + tk[p7P_DM] + m1,
                               dnext + tk[p7P_DD]);
        ck[p7G_D] = dnext;
      }
    } else {
      for (k = M - 1; k >= 1; k--) {
        const float *tk = tsc + k * p7P_NTRANS;
        const float  mn1 = rn[(k + 1)*3 + p7G_M];
        const float  in0 = rn[k*3       + p7G_I];
        const float  m1  = rsc[(k + 1)*p7P_NR + p7P_MSC];
        const float  i0  = rsc[k*p7P_NR       + p7P_ISC];
        float *ck = rc + k * 3;

        ck[p7G_M] = p7_FLogsum(p7_FLogsum(mn1 + tk[p7P_MM] + m1,
                                          in0 + tk[p7P_MI] + i0),
                               p7_FLogsum(xE, dnext + tk[p7P_MD]));
        ck[p7G_I] = p7_FLogsum(mn1 + tk[p7P_IM] + m1,
                               in0 + tk[p7P_II] + i0);
        dnext     = p7_FLogsum(mn1 + tk[p7P_DM] + m1,
                               p7_FLogsum(dnext + tk[p7P_DD], xE));
        ck[p7G_D] = dnext;
      }
    }
  }

  /* At i=0, only N,B states are reachable. */
  rsc = gm->rsc[dsq[1]];
  {
    const float *r1 = dp[1];
    float xB = r1[3 + p7G_M] + tsc[p7P_BM] + rsc[p7P_NR + p7P_MSC];
    for (k = 2; k <= M; k++)
      xB = p7_FLogsum(xB, r1[k*3 + p7G_M] + tsc[(k - 1)*p7P_NTRANS + p7P_BM] + rsc[k*p7P_NR + p7P_MSC]);
    XMX(0, p7G_B) = xB;
    XMX(0, p7G_J) = -eslINFINITY;
    XMX(0, p7G_C) = -eslINFINITY;
    XMX(0, p7G_E) = -eslINFINITY;
    XMX(0, p7G_N) = p7_FLogsum(XMX(1, p7G_N) + gm->xsc[p7P_N][p7P_LOOP],
                               xB            + gm->xsc[p7P_N][p7P_MOVE]);
    float *r0 = dp[0];
    for (k = M; k >= 1; k--)
      r0[k*3 + p7G_M] = r0[k*3 + p7G_I] = r0[k*3 + p7G_D] = -eslINFINITY;
  }

  if (opt_sc != NULL) *opt_sc = XMX(0, p7G_N);
  gx->M = M;
  gx->L = L;
  return eslOK;
}

/* Function:  p7_GHybrid()
 * Synopsis:  The "hybrid" algorithm.
 *
 * Purpose:   The profile HMM version of the Hwa "hybrid" alignment
 *            algorithm \citep{YuHwa02}. The "hybrid" score is the
 *            maximum score in the Forward matrix. 
 *            
 *            Given a digital sequence <dsq> of length <L>, a profile
 *            <gm>, and DP matrix <mx> allocated for at least <gm->M>
 *            by <L> cells; calculate the probability of the sequence
 *            given the model using the Forward algorithm; return
 *            the calculated Forward matrix in <mx>, and optionally
 *            return the Forward score in <opt_fwdscore> and/or the
 *            Hybrid score in <opt_hybscore>.
 *           
 *            This is implemented as a wrapper around <p7_GForward()>.
 *            The Forward matrix and the Forward score obtained from
 *            this routine are identical to what <p7_GForward()> would
 *            return.
 *           
 *            The scores are returned in lod form.  To convert to a
 *            bitscore, the caller needs to subtract a null model lod
 *            score, then convert to bits.
 *           
 * Args:      dsq          - sequence in digitized form, 1..L
 *            L            - length of dsq
 *            gm           - profile. 
 *            gx           - DP matrix with room for an MxL alignment
 *            opt_fwdscore - optRETURN: Forward lod score in nats.
 *            opt_hybscore - optRETURN: Hybrid lod score in nats.
 *
 * Returns:   <eslOK> on success, and results are in <mx>, <opt_fwdscore>,
 *            and <opt_hybscore>.
 */
int
p7_GHybrid(const ESL_DSQ *dsq, int L, const P7_PROFILE *gm, P7_GMX *gx, float *opt_fwdscore, float *opt_hybscore)
{
  float   F    = -eslINFINITY;
  float   H    = -eslINFINITY;
  float **dp   = gx->dp;
  int     i,k;
  int     status;

  if ((status = p7_GForward(dsq, L, gm, gx, &F)) != eslOK)  goto ERROR;
  for (i = 1; i <= L; i++)
    for (k = 1 ; k <= gm->M; k++)
      H = ESL_MAX(H, MMX(i,k));
  
  gx->M = gm->M;
  gx->L = L;
  if (opt_fwdscore != NULL) *opt_fwdscore = F;
  if (opt_hybscore != NULL) *opt_hybscore = H;
  return eslOK;

 ERROR:
  if (opt_fwdscore != NULL) *opt_fwdscore = 0;
  if (opt_hybscore != NULL) *opt_hybscore = 0;
  return status;
}
/*------------- end: forward, backward, hybrid ------------------*/




/*****************************************************************
 * 2. Benchmark driver.
 *****************************************************************/
#ifdef p7GENERIC_FWDBACK_BENCHMARK
/*
   gcc -g -O2      -o generic_fwdback_benchmark -I. -L. -I../easel -L../easel -Dp7GENERIC_FWDBACK_BENCHMARK generic_fwdback.c -lhmmer -leasel -lm
   icc -O3 -static -o generic_fwdback_benchmark -I. -L. -I../easel -L../easel -Dp7GENERIC_FWDBACK_BENCHMARK generic_fwdback.c -lhmmer -leasel -lm
   ./generic_fwdback_benchmark <hmmfile>
 */
/* As of Fri Dec 28 14:48:39 2007
 *    Viterbi  = 61.8 Mc/s
 *    Forward  =  8.6 Mc/s
 *   Backward  =  7.1 Mc/s
 *        MSV  = 55.9 Mc/s
 * (gcc -g -O2, 3.2GHz Xeon, N=50K, L=400, M=72 RRM_1 model)
 */
#include "p7_config.h"

#include "easel.h"
#include "esl_alphabet.h"
#include "esl_getopts.h"
#include "esl_random.h"
#include "esl_randomseq.h"
#include "esl_stopwatch.h"

#include "hmmer.h"

static ESL_OPTIONS options[] = {
  /* name           type      default  env  range toggles reqs incomp  help                                       docgroup*/
  { "-h",        eslARG_NONE,   FALSE, NULL, NULL,  NULL,  NULL, NULL, "show brief help on version and usage",           0 },
  { "-s",        eslARG_INT,     "42", NULL, NULL,  NULL,  NULL, NULL, "set random number seed to <n>",                  0 },
  { "-L",        eslARG_INT,    "400", NULL, "n>0", NULL,  NULL, NULL, "length of random target seqs",                   0 },
  { "-N",        eslARG_INT,   "2000", NULL, "n>0", NULL,  NULL, NULL, "number of random target seqs",                   0 },
  { "-B",        eslARG_NONE,   FALSE, NULL, NULL,  NULL,  NULL, NULL, "only benchmark GBackward()",                     0 },
  { "-F",        eslARG_NONE,   FALSE, NULL, NULL,  NULL,  NULL, NULL, "only benchmark GForward()",                      0 },
  {  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};
static char usage[]  = "[-options] <hmmfile>";
static char banner[] = "benchmark driver for generic Forward/Backward";

int 
main(int argc, char **argv)
{
  ESL_GETOPTS    *go      = p7_CreateDefaultApp(options, 1, argc, argv, banner, usage);
  char           *hmmfile = esl_opt_GetArg(go, 1);
  ESL_STOPWATCH  *w       = esl_stopwatch_Create();
  ESL_RANDOMNESS *r       = esl_randomness_CreateFast(esl_opt_GetInteger(go, "-s"));
  ESL_ALPHABET   *abc     = NULL;
  P7_HMMFILE     *hfp     = NULL;
  P7_HMM         *hmm     = NULL;
  P7_BG          *bg      = NULL;
  P7_PROFILE     *gm      = NULL;
  P7_GMX         *fwd     = NULL;
  P7_GMX         *bck     = NULL;
  int             L       = esl_opt_GetInteger(go, "-L");
  int             N       = esl_opt_GetInteger(go, "-N");
  ESL_DSQ        *dsq     = malloc(sizeof(ESL_DSQ) * (L+2));
  int             i;
  float           sc;
  double          base_time, bench_time, Mcs;

  if (p7_hmmfile_OpenE(hmmfile, NULL, &hfp, NULL) != eslOK) p7_Fail("Failed to open HMM file %s", hmmfile);
  if (p7_hmmfile_Read(hfp, &abc, &hmm)            != eslOK) p7_Fail("Failed to read HMM");

  bg = p7_bg_Create(abc);
  p7_bg_SetLength(bg, L);
  gm = p7_profile_Create(hmm->M, abc);
  p7_ProfileConfig(hmm, bg, gm, L, p7_UNILOCAL);
  fwd = p7_gmx_Create(gm->M, L);
  bck = p7_gmx_Create(gm->M, L);

  /* Baseline time. */
  esl_stopwatch_Start(w);
  for (i = 0; i < N; i++) esl_rsq_xfIID(r, bg->f, abc->K, L, dsq);
  esl_stopwatch_Stop(w);
  base_time = w->user;

  /* Benchmark time. */
  esl_stopwatch_Start(w);
  for (i = 0; i < N; i++)
    {
      esl_rsq_xfIID(r, bg->f, abc->K, L, dsq);
      if (! esl_opt_GetBoolean(go, "-B"))  p7_GForward (dsq, L, gm, fwd, &sc);
      if (! esl_opt_GetBoolean(go, "-F"))  p7_GBackward(dsq, L, gm, bck, NULL);

      p7_gmx_Reuse(fwd);
      p7_gmx_Reuse(bck);
    }
  esl_stopwatch_Stop(w);
  bench_time = w->user - base_time;
  Mcs        = (double) N * (double) L * (double) gm->M * 1e-6 / (double) bench_time;
  esl_stopwatch_Display(stdout, w, "# CPU time: ");
  printf("# M    = %d\n",   gm->M);
  printf("# %.1f Mc/s\n", Mcs);

  free(dsq);
  p7_gmx_Destroy(bck);
  p7_gmx_Destroy(fwd);
  p7_profile_Destroy(gm);
  p7_bg_Destroy(bg);
  p7_hmm_Destroy(hmm);
  p7_hmmfile_Close(hfp);
  esl_alphabet_Destroy(abc);
  esl_stopwatch_Destroy(w);
  esl_randomness_Destroy(r);
  esl_getopts_Destroy(go);
  return 0;
}
#endif /*p7GENERIC_FWDBACK_BENCHMARK*/
/*----------------- end, benchmark ------------------------------*/




/*****************************************************************
 * 3. Unit tests
 *****************************************************************/
#ifdef p7GENERIC_FWDBACK_TESTDRIVE
#include <string.h>
#include "esl_getopts.h"
#include "esl_random.h"
#include "esl_randomseq.h"

/* Forward is hard to validate. 
 * We do know that the Forward score is >= Viterbi.
 * We also know that the expected score on random seqs is <= 0 (not
 * exactly - we'd have to sample the random length from the background
 * model too, not just use a fixed L - but it's close enough to
 * being true to be a useful test.)
 */
static void
utest_forward(ESL_GETOPTS *go, ESL_RANDOMNESS *r, ESL_ALPHABET *abc, P7_BG *bg, P7_PROFILE *gm, int nseq, int L)
{
  float     avg_sc;
  ESL_DSQ  *dsq  = NULL;
  P7_GMX   *fwd  = NULL;
  P7_GMX   *bck  = NULL;
  int       idx;
  float     fsc, bsc;
  float     vsc, nullsc;

  if ((dsq    = malloc(sizeof(ESL_DSQ) *(L+2))) == NULL)  esl_fatal("malloc failed");
  if ((fwd    = p7_gmx_Create(gm->M, L))        == NULL)  esl_fatal("matrix creation failed");
  if ((bck    = p7_gmx_Create(gm->M, L))        == NULL)  esl_fatal("matrix creation failed");

  avg_sc = 0.;
  for (idx = 0; idx < nseq; idx++)
    {
      if (esl_rsq_xfIID(r, bg->f, abc->K, L, dsq) != eslOK) esl_fatal("seq generation failed");
      if (p7_GViterbi(dsq, L, gm, fwd, &vsc)      != eslOK) esl_fatal("viterbi failed");
      if (p7_GForward(dsq, L, gm, fwd, &fsc)      != eslOK) esl_fatal("forward failed");
      if (p7_GBackward(dsq, L, gm, bck, &bsc)     != eslOK) esl_fatal("backward failed");

      if (fsc < vsc)             esl_fatal("Forward score can't be less than Viterbi score");
      if (fabs(fsc-bsc) > 0.001) esl_fatal("Forward/Backward failed: %f %f\n", fsc, bsc);

      if (p7_bg_NullOne(bg, dsq, L, &nullsc)      != eslOK) esl_fatal("null score failed");

      avg_sc += fsc - nullsc;

      if (esl_opt_GetBoolean(go, "--vv")) 
	printf("utest_forward: Forward score: %.4f (total so far: %.4f)\n", fsc, avg_sc);
    }

  avg_sc /= (float) nseq;
  if (avg_sc > 0.) esl_fatal("Forward scores have positive expectation (%f nats)", avg_sc);

  p7_gmx_Destroy(fwd);
  p7_gmx_Destroy(bck);
  free(dsq);
  return;
}

/* The "generation" test scores sequences generated by the same profile.
 * Each Viterbi and Forward score should be >= the trace score of the emitted seq.
 * The expectation of Forward scores should be positive.
 */
static void
utest_generation(ESL_GETOPTS *go, ESL_RANDOMNESS *r, ESL_ALPHABET *abc,
		 P7_PROFILE *gm, P7_HMM *hmm, P7_BG *bg, int nseq)
{
  ESL_SQ   *sq = esl_sq_CreateDigital(abc);
  P7_GMX   *gx = p7_gmx_Create(gm->M, 100);
  P7_TRACE *tr = p7_trace_Create();
  float     vsc, fsc, nullsc, tracesc;
  float     avg_fsc;
  int       idx;

  avg_fsc = 0.0;
  for (idx = 0; idx < nseq; idx++)
    {
      if (p7_ProfileEmit(r, hmm, gm, bg, sq, tr)     != eslOK) esl_fatal("profile emission failed");

      if (p7_gmx_GrowTo(gx, gm->M, sq->n)            != eslOK) esl_fatal("failed to reallocate gmx");
      if (p7_GViterbi(sq->dsq, sq->n, gm, gx, &vsc)  != eslOK) esl_fatal("viterbi failed");
      if (p7_GForward(sq->dsq, sq->n, gm, gx, &fsc)  != eslOK) esl_fatal("forward failed");
      if (p7_trace_Score(tr, sq->dsq, gm, &tracesc)  != eslOK) esl_fatal("trace score failed");
      if (p7_bg_NullOne(bg, sq->dsq, sq->n, &nullsc) != eslOK) esl_fatal("null score failed");

      if (vsc < tracesc) esl_fatal("viterbi score is less than trace");
      if (fsc < tracesc) esl_fatal("forward score is less than trace");
      if (vsc > fsc)     esl_fatal("viterbi score is greater than forward");

      if (esl_opt_GetBoolean(go, "--vv")) 
	printf("generated:  len=%d v=%8.4f  f=%8.4f  t=%8.4f\n", (int) sq->n, vsc, fsc, tracesc);
      
      avg_fsc += (fsc - nullsc);
    }
  
  avg_fsc /= (float) nseq;
  if (avg_fsc < 0.) esl_fatal("generation: Forward scores have negative expectation (%f nats)", avg_fsc);

  p7_gmx_Destroy(gx);
  p7_trace_Destroy(tr);
  esl_sq_Destroy(sq);
}


/* The "enumeration" test samples a random enumerable HMM (transitions to insert are 0,
 * so the generated seq space only includes seqs of L<=M). 
 *
 * The test scores all seqs of length <=M by both Viterbi and Forward, verifies that 
 * the two scores are identical, and verifies that the sum of all the probabilities is
 * 1.0. It also verifies that the score of a sequence of length M+1 is indeed -infinity.
 * 
 * Because this function is going to work in unscaled probabilities, adding them up,
 * all P(seq) terms must be >> DBL_EPSILON.  That means M must be small; on the order 
 * of <= 10. 
 */
static void
utest_enumeration(ESL_GETOPTS *go, ESL_RANDOMNESS *r, ESL_ALPHABET *abc, int M)
{
  char            errbuf[eslERRBUFSIZE];
  P7_HMM         *hmm  = NULL;
  P7_PROFILE     *gm   = NULL;
  P7_BG          *bg   = NULL;
  ESL_DSQ        *dsq  = NULL;
  P7_GMX         *gx   = NULL;
  float  vsc, fsc;
  float  bg_ll;   		/* log P(seq | bg) */
  double fp;	      	        /* P(seq | model) */
  int L;
  int i;
  double total_p;
  char   *seq;
    
  /* Sample an enumerable HMM & profile of length M.  */
  if (p7_hmm_SampleEnumerable(r, M, abc, &hmm)      != eslOK) esl_fatal("failed to sample an enumerable HMM");
  if ((bg = p7_bg_Create(abc))                      == NULL)  esl_fatal("failed to create null model");
  if ((gm = p7_profile_Create(hmm->M, abc))         == NULL)  esl_fatal("failed to create profile");
  if (p7_ProfileConfig(hmm, bg, gm, 0, p7_UNILOCAL) != eslOK) esl_fatal("failed to config profile");
  if (p7_hmm_Validate    (hmm, errbuf, 0.0001)      != eslOK) esl_fatal("whoops, HMM is bad!: %s", errbuf);
  if (p7_profile_Validate(gm, errbuf, 0.0001)       != eslOK) esl_fatal("whoops, profile is bad!: %s", errbuf);

  if (  (dsq = malloc(sizeof(ESL_DSQ) * (M+3)))     == NULL)  esl_fatal("allocation failed");
  if (  (seq = malloc(sizeof(char)    * (M+2)))     == NULL)  esl_fatal("allocation failed");
  if ((gx     = p7_gmx_Create(hmm->M, M+3))         == NULL)  esl_fatal("matrix creation failed");

  /* Enumerate all sequences of length L <= M
   */
  total_p = 0;
  for (L = 0; L <= M; L++)
    {
      /* Initialize dsq of length L at 0000... */
      dsq[0] = dsq[L+1] = eslDSQ_SENTINEL;
      for (i = 1; i <= L; i++) dsq[i] = 0;

      while (1) 		/* enumeration of seqs of length L*/
	{
	  if (p7_GViterbi(dsq, L, gm, gx, &vsc)  != eslOK) esl_fatal("viterbi failed");
	  if (p7_GForward(dsq, L, gm, gx, &fsc)  != eslOK) esl_fatal("forward failed");
 
	  /* calculate bg log likelihood component of the scores */
	  for (bg_ll = 0., i = 1; i <= L; i++)  bg_ll += log(bg->f[dsq[i]]);
	  
	  /* convert to probability, adding the bg LL back to the LLR */
	  fp =  exp(fsc + bg_ll);

	  if (esl_opt_GetBoolean(go, "--vv")) {
	    esl_abc_Textize(abc, dsq, L, seq);
	    printf("probability of sequence: %10s   %16g  (lod v=%8.4f f=%8.4f)\n", seq, fp, vsc, fsc);
	  }
	  total_p += fp;

	  /* Increment dsq like a reversed odometer */
	  for (i = 1; i <= L; i++) 
	    if (dsq[i] < abc->K-1) { dsq[i]++; break; } else { dsq[i] = 0; }
	  if (i > L) break;	/* we're done enumerating sequences */
	}
    }

  /* That sum is subject to significant numerical error because of
   * discretization error in FLogsum(); don't expect it to be too close.
   */
  if (total_p < 0.999 || total_p > 1.001) esl_fatal("Enumeration unit test failed: total Forward p isn't near 1.0 (%g)", total_p);
  if (esl_opt_GetBoolean(go, "-v")) {
    printf("enumeration test: total p is %g\n", total_p);
  }
  
  p7_gmx_Destroy(gx);
  p7_bg_Destroy(bg);
  p7_profile_Destroy(gm);
  p7_hmm_Destroy(hmm);
  free(dsq);
  free(seq);
}
#endif /*p7GENERIC_FWDBACK_TESTDRIVE*/
/*------------------------- end, unit tests ---------------------*/

/*****************************************************************
 * 4. Test driver.
 *****************************************************************/

/* gcc -g -Wall -Dp7GENERIC_FWDBACK_TESTDRIVE -I. -I../easel -L. -L../easel -o generic_fwdback_utest generic_fwdback.c -lhmmer -leasel -lm
 */
#ifdef p7GENERIC_FWDBACK_TESTDRIVE
#include "easel.h"
#include "esl_getopts.h"
#include "esl_msa.h"

#include "p7_config.h"
#include "hmmer.h"

static ESL_OPTIONS options[] = {
  /* name           type      default  env  range toggles reqs incomp  help                                       docgroup*/
  { "-h",        eslARG_NONE,   FALSE, NULL, NULL,  NULL,  NULL, NULL, "show brief help on version and usage",           0 },
  { "-s",        eslARG_INT,     "42", NULL, NULL,  NULL,  NULL, NULL, "set random number seed to <n>",                  0 },
  { "-v",        eslARG_NONE,   FALSE, NULL, NULL,  NULL,  NULL, NULL, "be verbose",                                     0 },
  { "--vv",      eslARG_NONE,   FALSE, NULL, NULL,  NULL,  NULL, NULL, "be very verbose",                                0 },
  {  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};
static char usage[]  = "[-options]";
static char banner[] = "unit test driver for the generic Forward/Backward implementation";

int
main(int argc, char **argv)
{
  ESL_GETOPTS    *go   = p7_CreateDefaultApp(options, 0, argc, argv, banner, usage);
  ESL_RANDOMNESS *r    = esl_randomness_CreateFast(esl_opt_GetInteger(go, "-s"));
  ESL_ALPHABET   *abc  = NULL;
  P7_HMM         *hmm  = NULL;
  P7_PROFILE     *gm   = NULL;
  P7_BG          *bg   = NULL;
  int             M    = 100;
  int             L    = 200;
  int             nseq = 20;
  char            errbuf[eslERRBUFSIZE];

  p7_FLogsumInit();

  if ((abc = esl_alphabet_Create(eslAMINO))         == NULL)  esl_fatal("failed to create alphabet");
  if (p7_hmm_Sample(r, M, abc, &hmm)                != eslOK) esl_fatal("failed to sample an HMM");
  if ((bg = p7_bg_Create(abc))                      == NULL)  esl_fatal("failed to create null model");
  if ((gm = p7_profile_Create(hmm->M, abc))         == NULL)  esl_fatal("failed to create profile");
  if (p7_ProfileConfig(hmm, bg, gm, L, p7_LOCAL)    != eslOK) esl_fatal("failed to config profile");
  if (p7_hmm_Validate    (hmm, errbuf, 0.0001)      != eslOK) esl_fatal("whoops, HMM is bad!: %s", errbuf);
  if (p7_profile_Validate(gm,  errbuf, 0.0001)      != eslOK) esl_fatal("whoops, profile is bad!: %s", errbuf);

  utest_forward    (go, r, abc, bg, gm, nseq, L);
  utest_generation (go, r, abc, gm, hmm, bg, nseq);
  utest_enumeration(go, r, abc, 4);	/* can't go much higher than 5; enumeration test is cpu-intensive. */

  p7_profile_Destroy(gm);
  p7_bg_Destroy(bg);
  p7_hmm_Destroy(hmm);
  esl_alphabet_Destroy(abc);
  esl_randomness_Destroy(r);
  esl_getopts_Destroy(go);
  return 0;
}
#endif /*p7GENERIC_FWDBACK_TESTDRIVE*/
/*-------------------- end, test driver -------------------------*/


/*****************************************************************
 * 5. Example
 *****************************************************************/
#ifdef p7GENERIC_FWDBACK_EXAMPLE
/* 
   gcc -g -O2 -o generic_fwdback_example -Dp7GENERIC_FWDBACK_EXAMPLE -I. -I../easel -L. -L../easel generic_fwdback.c -lhmmer -leasel -lm
 */
#include "p7_config.h"

#include "easel.h"
#include "esl_alphabet.h"
#include "esl_getopts.h"
#include "esl_sq.h"
#include "esl_sqio.h"

#include "hmmer.h"

#define STYLES     "--fs,--sw,--ls,--s"	               /* Exclusive choice for alignment mode     */

static ESL_OPTIONS options[] = {
  /* name           type      default  env  range  toggles reqs incomp  help                                       docgroup*/
  { "-h",        eslARG_NONE,   FALSE, NULL, NULL,   NULL,  NULL, NULL, "show brief help on version and usage",             0 },
  { "--fs",      eslARG_NONE,"default",NULL, NULL, STYLES,  NULL, NULL, "multihit local alignment",                         0 },
  { "--sw",      eslARG_NONE,   FALSE, NULL, NULL, STYLES,  NULL, NULL, "unihit local alignment",                           0 },
  { "--ls",      eslARG_NONE,   FALSE, NULL, NULL, STYLES,  NULL, NULL, "multihit glocal alignment",                        0 },
  { "--s",       eslARG_NONE,   FALSE, NULL, NULL, STYLES,  NULL, NULL, "unihit glocal alignment",                          0 },
  {  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};
static char usage[]  = "[-options] <hmmfile> <seqfile>";
static char banner[] = "example of Forward/Backward, generic implementation";

int 
main(int argc, char **argv)
{
  ESL_GETOPTS    *go      = p7_CreateDefaultApp(options, 2, argc, argv, banner, usage);
  char           *hmmfile = esl_opt_GetArg(go, 1);
  char           *seqfile = esl_opt_GetArg(go, 2);
  ESL_ALPHABET   *abc     = NULL;
  P7_HMMFILE     *hfp     = NULL;
  P7_HMM         *hmm     = NULL;
  P7_BG          *bg      = NULL;
  P7_PROFILE     *gm      = NULL;
  P7_GMX         *fwd     = NULL;
  P7_GMX         *bck     = NULL;
  ESL_SQ         *sq      = NULL;
  ESL_SQFILE     *sqfp    = NULL;
  int             format  = eslSQFILE_UNKNOWN;
  float           fsc, bsc;
  float           nullsc;
  int             status;

  /* Initialize log-sum calculator */
  p7_FLogsumInit();

  /* Read in one HMM */
  if (p7_hmmfile_OpenE(hmmfile, NULL, &hfp, NULL) != eslOK) p7_Fail("Failed to open HMM file %s", hmmfile);
  if (p7_hmmfile_Read(hfp, &abc, &hmm)            != eslOK) p7_Fail("Failed to read HMM");
  p7_hmmfile_Close(hfp);
 
  /* Read in one sequence */
  sq     = esl_sq_CreateDigital(abc);
  status = esl_sqfile_Open(seqfile, format, NULL, &sqfp);
  if      (status == eslENOTFOUND) p7_Fail("No such file.");
  else if (status == eslEFORMAT)   p7_Fail("Format unrecognized.");
  else if (status == eslEINVAL)    p7_Fail("Can't autodetect stdin or .gz.");
  else if (status != eslOK)        p7_Fail("Open failed, code %d.", status);
 
  /* Configure a profile from the HMM */
  bg = p7_bg_Create(abc);
  gm = p7_profile_Create(hmm->M, abc);

  /* Now reconfig the models however we were asked to */
  if      (esl_opt_GetBoolean(go, "--fs"))  p7_ProfileConfig(hmm, bg, gm, sq->n, p7_LOCAL);
  else if (esl_opt_GetBoolean(go, "--sw"))  p7_ProfileConfig(hmm, bg, gm, sq->n, p7_UNILOCAL);
  else if (esl_opt_GetBoolean(go, "--ls"))  p7_ProfileConfig(hmm, bg, gm, sq->n, p7_GLOCAL);
  else if (esl_opt_GetBoolean(go, "--s"))   p7_ProfileConfig(hmm, bg, gm, sq->n, p7_UNIGLOCAL);
  
  /* Allocate matrices */
  fwd = p7_gmx_Create(gm->M, sq->n);
  bck = p7_gmx_Create(gm->M, sq->n);

  printf("%-30s   %-10s %-10s   %-10s %-10s\n", "# seq name",      "fwd (raw)",   "bck (raw) ",  "fwd (bits)",  "bck (bits)");
  printf("%-30s   %10s %10s   %10s %10s\n",     "#--------------", "----------",  "----------",  "----------",  "----------");

  while ( (status = esl_sqio_Read(sqfp, sq)) != eslEOF)
    {
      if      (status == eslEFORMAT) p7_Fail("Parse failed (sequence file %s)\n%s\n", sqfp->filename, sqfp->get_error(sqfp));     
      else if (status != eslOK)      p7_Fail("Unexpected error %d reading sequence file %s", status, sqfp->filename);

      /* Resize the DP matrices if necessary */
      p7_gmx_GrowTo(fwd, gm->M, sq->n);
      p7_gmx_GrowTo(bck, gm->M, sq->n);

      /* Set the profile and null model's target length models */
      p7_bg_SetLength(bg,   sq->n);
      p7_ReconfigLength(gm, sq->n);

      /* Run Forward, Backward */
      p7_GForward (sq->dsq, sq->n, gm, fwd, &fsc);
      p7_GBackward(sq->dsq, sq->n, gm, bck, &bsc);

      p7_gmx_Dump(stdout, fwd, p7_DEFAULT);

      /* Those scores are partial log-odds likelihoods in nats.
       * Subtract off the rest of the null model, convert to bits.
       */
      p7_bg_NullOne(bg, sq->dsq, sq->n, &nullsc);

      printf("%-30s   %10.4f %10.4f   %10.4f %10.4f\n", 
	     sq->name, 
	     fsc, bsc, 
	     (fsc - nullsc) / eslCONST_LOG2, (bsc - nullsc) / eslCONST_LOG2);

      p7_gmx_Reuse(fwd);
      p7_gmx_Reuse(bck);
      esl_sq_Reuse(sq);
    }

  /* Cleanup */
  esl_sqfile_Close(sqfp);
  esl_sq_Destroy(sq);
  p7_gmx_Destroy(fwd);
  p7_gmx_Destroy(bck);
  p7_profile_Destroy(gm);
  p7_bg_Destroy(bg);
  p7_hmm_Destroy(hmm);
  esl_alphabet_Destroy(abc);
  esl_getopts_Destroy(go);
  return 0;
}
#endif /*p7GENERIC_FWDBACK_EXAMPLE*/
/*-------------------- end, example -----------------------------*/


