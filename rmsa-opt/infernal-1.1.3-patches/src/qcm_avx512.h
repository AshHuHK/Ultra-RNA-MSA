#ifndef QCM_AVX512_H
#define QCM_AVX512_H

#if defined(__AVX512F__)
#include <immintrin.h>

static inline __m512i qcm_ilogsum_avx512(__m512i a, __m512i b) {
    const __m512i v_ninf = _mm512_set1_epi32(-INFTY);
    const __m512i v_tbl  = _mm512_set1_epi32(cm_ilogsum_nz_end);
    __m512i mx   = _mm512_max_epi32(v_ninf, _mm512_max_epi32(a, b));
    __m512i mn   = _mm512_min_epi32(a, b);
    __m512i diff = _mm512_sub_epi32(mx, mn);
    __mmask16 m  = _mm512_cmpgt_epi32_mask(mn, v_ninf) & _mm512_cmplt_epi32_mask(diff, v_tbl);
    if (!m) return mx;
    __m512i idx  = _mm512_maskz_mov_epi32(m, diff);
    __m512i add  = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), m, idx, cm_ilogsum_lookup, 4);
    return _mm512_mask_add_epi32(mx, m, mx, add);
}

static inline __m512 qcm_flogsum_avx512(__m512 a, __m512 b) {
    const __m512 v_ninf  = _mm512_set1_ps(-eslINFINITY);
    const __m512 v_cut   = _mm512_set1_ps(23.f);
    const __m512 v_scale = _mm512_set1_ps((float)INTSCALE);
    __m512 mx   = _mm512_max_ps(a, b);
    __m512 mn   = _mm512_min_ps(a, b);
    __m512 diff = _mm512_sub_ps(mx, mn);
    __mmask16 m = _mm512_cmp_ps_mask(mn, v_ninf, _CMP_NEQ_OQ) & _mm512_cmp_ps_mask(diff, v_cut, _CMP_LT_OQ);
    if (!m) return mx;
    __m512i idx = _mm512_maskz_mov_epi32(m, _mm512_cvttps_epi32(_mm512_mul_ps(diff, v_scale)));
    __m512 add  = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, idx, cm_flogsum_lookup, 4);
    return _mm512_mask_add_ps(mx, m, mx, add);
}

static inline __m512 qcm_p7_flogsum_avx512(__m512 a, __m512 b) {
    const __m512 v_ninf  = _mm512_set1_ps(-eslINFINITY);
    const __m512 v_cut   = _mm512_set1_ps(15.7f);
    const __m512 v_scale = _mm512_set1_ps(1000.f);
    __m512 mx   = _mm512_max_ps(a, b);
    __m512 mn   = _mm512_min_ps(a, b);
    __m512 diff = _mm512_sub_ps(mx, mn);
    __mmask16 m = _mm512_cmp_ps_mask(mn, v_ninf, _CMP_NEQ_OQ) & _mm512_cmp_ps_mask(diff, v_cut, _CMP_LT_OQ);
    if (!m) return mx;
    __m512i idx = _mm512_maskz_mov_epi32(m, _mm512_cvttps_epi32(_mm512_mul_ps(diff, v_scale)));
    __m512 add  = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, idx, p7_flogsum_lookup, 4);
    return _mm512_mask_add_ps(mx, m, mx, add);
}

/* Vectorized inner loop helper: dst[0..n-1] = FLogsum(dst[0..n-1], src[0..n-1] + tsc) */
static inline void qcm_flogsum_add_const_vec(float * __restrict__ dst, const float * __restrict__ src, float tsc, int n) {
    int i = 0;
    const __m512 v_tsc = _mm512_set1_ps(tsc);
    for (; i + 16 <= n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_add_ps(_mm512_loadu_ps(src + i), v_tsc);
        _mm512_storeu_ps(dst + i, qcm_flogsum_avx512(vd, vs));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512 vd = _mm512_maskz_loadu_ps(km, dst + i);
        __m512 vs = _mm512_add_ps(_mm512_maskz_loadu_ps(km, src + i), v_tsc);
        _mm512_mask_storeu_ps(dst + i, km, qcm_flogsum_avx512(vd, vs));
    }
}

/* Exact left-to-right (src[i] + c1) + c2 order matching scalar C float addition! */
static inline void qcm_flogsum_add2_const_vec(float * __restrict__ dst, const float * __restrict__ src, float c1, float c2, int n) {
    int i = 0;
    const __m512 v_c1 = _mm512_set1_ps(c1);
    const __m512 v_c2 = _mm512_set1_ps(c2);
    for (; i + 16 <= n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(src + i), v_c1), v_c2);
        _mm512_storeu_ps(dst + i, qcm_flogsum_avx512(vd, vs));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512 vd = _mm512_maskz_loadu_ps(km, dst + i);
        __m512 vs = _mm512_add_ps(_mm512_add_ps(_mm512_maskz_loadu_ps(km, src + i), v_c1), v_c2);
        _mm512_mask_storeu_ps(dst + i, km, qcm_flogsum_avx512(vd, vs));
    }
}

/* Exact left-to-right (src[i] + c1) + esc[i] order for Outside EMITLEFT/EMITPAIR (d ascending = i descending) */
static inline void qcm_flogsum_add_tsc_escl_vec(
    float * __restrict__ dst, const float * __restrict__ src, float tsc,
    const float * __restrict__ esc_tbl, const unsigned char * __restrict__ dsq,
    int j_minus_dn, int stride_mul, int r_off, int n)
{
    const __m512 v_tsc = _mm512_set1_ps(tsc);
    float ebuf[16];
    for (int off = 0; off < n; off += 16) {
        int rem = n - off;
        int lim = (rem >= 16) ? 16 : rem;
        __mmask16 km = (rem >= 16) ? 0xFFFFu : (__mmask16)((1u << rem) - 1u);
        int base_pos = j_minus_dn - off;
        if (stride_mul == 1) {
            for (int t = 0; t < lim; t++) ebuf[t] = esc_tbl[dsq[base_pos - t]];
        } else {
            for (int t = 0; t < lim; t++) ebuf[t] = esc_tbl[(int)dsq[base_pos - t] * stride_mul + r_off];
        }
        __m512 vd = _mm512_maskz_loadu_ps(km, dst + off);
        __m512 vs = _mm512_add_ps(_mm512_add_ps(_mm512_maskz_loadu_ps(km, src + off), v_tsc), _mm512_maskz_loadu_ps(km, ebuf));
        _mm512_mask_storeu_ps(dst + off, km, qcm_flogsum_avx512(vd, vs));
    }
}

/* Vectorized inner loop helper: dst[0..n-1] = FLogsum(dst[0..n-1], src[0..n-1]) */
static inline void qcm_flogsum_vec(float * __restrict__ dst, const float * __restrict__ src, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, qcm_flogsum_avx512(vd, vs));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512 vd = _mm512_maskz_loadu_ps(km, dst + i);
        __m512 vs = _mm512_maskz_loadu_ps(km, src + i);
        _mm512_mask_storeu_ps(dst + i, km, qcm_flogsum_avx512(vd, vs));
    }
}

/* Vectorized clamp: dst[0..n-1] = max(dst[0..n-1], floor_val) */
static inline void qcm_fmax_const_vec(float * __restrict__ dst, float floor_val, int n) {
    int i = 0;
    const __m512 vf = _mm512_set1_ps(floor_val);
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_max_ps(_mm512_loadu_ps(dst + i), vf));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        _mm512_mask_storeu_ps(dst + i, km, _mm512_max_ps(_mm512_maskz_loadu_ps(km, dst + i), vf));
    }
}

/* Vectorized constant emission add + clamp: dst[0..n-1] = max(dst[0..n-1] + esc, floor_val) */
static inline void qcm_fadd_clamp_vec(float * __restrict__ dst, float esc, float floor_val, int n) {
    int i = 0;
    const __m512 ve = _mm512_set1_ps(esc);
    const __m512 vf = _mm512_set1_ps(floor_val);
    for (; i + 16 <= n; i += 16) {
        __m512 vd = _mm512_add_ps(_mm512_loadu_ps(dst + i), ve);
        _mm512_storeu_ps(dst + i, _mm512_max_ps(vd, vf));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512 vd = _mm512_add_ps(_mm512_maskz_loadu_ps(km, dst + i), ve);
        _mm512_mask_storeu_ps(dst + i, km, _mm512_max_ps(vd, vf));
    }
}

/* Vectorized Posterior: dst[i] = (a[i] + b[i]) - sc */
static inline void qcm_post_add_sub_vec(float * __restrict__ dst, const float * __restrict__ a, const float * __restrict__ b, float sc, int n) {
    int i = 0;
    const __m512 vsc = _mm512_set1_ps(sc);
    for (; i + 16 <= n; i += 16) {
        __m512 va = _mm512_loadu_ps(a + i);
        __m512 vb = _mm512_loadu_ps(b + i);
        _mm512_storeu_ps(dst + i, _mm512_sub_ps(_mm512_add_ps(va, vb), vsc));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512 va = _mm512_maskz_loadu_ps(km, a + i);
        __m512 vb = _mm512_maskz_loadu_ps(km, b + i);
        _mm512_mask_storeu_ps(dst + i, km, _mm512_sub_ps(_mm512_add_ps(va, vb), vsc));
    }
}

/* Vectorized OptAcc child max: if (src[i] > dst[i]) { dst[i] = src[i]; sh[i] = tag; } */
static inline void qcm_optacc_max_y_vec(float * __restrict__ dst, char * __restrict__ sh, const float * __restrict__ src, char tag, int n) {
    int i = 0;
#if defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m128i v_tag = _mm_set1_epi8(tag);
    for (; i + 16 <= n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_loadu_ps(src + i);
        __mmask16 m = _mm512_cmp_ps_mask(vs, vd, _CMP_GT_OQ);
        if (m) {
            _mm512_mask_storeu_ps(dst + i, m, vs);
            __m128i cur = _mm_loadu_si128((const __m128i *)(sh + i));
            _mm_storeu_si128((__m128i *)(sh + i), _mm_mask_mov_epi8(cur, m, v_tag));
        }
    }
#else
    for (; i + 16 <= n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_loadu_ps(src + i);
        __mmask16 m = _mm512_cmp_ps_mask(vs, vd, _CMP_GT_OQ);
        if (m) {
            _mm512_mask_storeu_ps(dst + i, m, vs);
            unsigned int mm = (unsigned int)m;
            while (mm) { int b = __builtin_ctz(mm); sh[i + b] = tag; mm &= mm - 1; }
        }
    }
#endif
    for (; i < n; i++) {
        float sc = src[i];
        if (sc > dst[i]) { dst[i] = sc; sh[i] = tag; }
    }
}

/* Vectorized OptAcc B_st (k outer, d inner) for J/L/R/T modes.
 * Caller already checked NOT_IMPOSSIBLE(val_z) || (!strict_T && k == 0). */
static inline void qcm_optacc_bif_k_vec(
    float * __restrict__ dst, int * __restrict__ ksh,
    const float * __restrict__ src_y, float val_z, int k, int d_lo, int n, int strict_T)
{
    int i = 0;
    const __m512 vz = _mm512_set1_ps(val_z);
    const __m512 vnimp = _mm512_set1_ps(-9.999e35f);
    const __m512i vk = _mm512_set1_epi32(k);
    for (; i + 16 <= n; i += 16) {
        __m512 vy = _mm512_loadu_ps(src_y + i);
        __mmask16 valid = _mm512_cmp_ps_mask(vy, vnimp, _CMP_GT_OQ);
        int rel = k - (d_lo + i);
        if ((unsigned)rel < 16u) {
            if (strict_T) valid &= (__mmask16)(~(1u << rel));
            else          valid |= (__mmask16)(1u << rel);
        }
        if (valid) {
            __m512 vsc = qcm_flogsum_avx512(vy, vz);
            __m512 vd  = _mm512_loadu_ps(dst + i);
            __mmask16 m = valid & _mm512_cmp_ps_mask(vsc, vd, _CMP_GT_OQ);
            if (m) {
                _mm512_mask_storeu_ps(dst + i, m, vsc);
                _mm512_mask_storeu_epi32(ksh + i, m, vk);
            }
        }
    }
    if (i < n) {
        int rem = n - i;
        __mmask16 km = (__mmask16)((1u << rem) - 1u);
        __m512 vy = _mm512_maskz_loadu_ps(km, src_y + i);
        __mmask16 valid = km & _mm512_cmp_ps_mask(vy, vnimp, _CMP_GT_OQ);
        int rel = k - (d_lo + i);
        if ((unsigned)rel < (unsigned)rem) {
            if (strict_T) valid &= (__mmask16)(~(1u << rel));
            else          valid |= (__mmask16)(1u << rel);
        }
        if (valid) {
            __m512 vsc = qcm_flogsum_avx512(vy, vz);
            __m512 vd  = _mm512_maskz_loadu_ps(km, dst + i);
            __mmask16 m = valid & _mm512_cmp_ps_mask(vsc, vd, _CMP_GT_OQ);
            if (m) {
                _mm512_mask_storeu_ps(dst + i, m, vsc);
                _mm512_mask_storeu_epi32(ksh + i, m, vk);
            }
        }
    }
}

/* FastCYKScan / FastIInsideScan AVX-512 helpers (0-ULP bit-exact for cmcalibrate & cmsearch) */
static inline void qcm_fmax_add_const_vec(float * __restrict__ dst, const float * __restrict__ src, float c, int n) {
    int i = 0;
    const __m512 vc = _mm512_set1_ps(c);
    for (; i + 16 <= n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_add_ps(_mm512_loadu_ps(src + i), vc);
        _mm512_storeu_ps(dst + i, _mm512_max_ps(vd, vs));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512 vd = _mm512_maskz_loadu_ps(km, dst + i);
        __m512 vs = _mm512_add_ps(_mm512_maskz_loadu_ps(km, src + i), vc);
        _mm512_mask_storeu_ps(dst + i, km, _mm512_max_ps(vd, vs));
    }
}

static inline void qcm_ilogsum_add_const_vec(int * __restrict__ dst, const int * __restrict__ src, int c, int n) {
    int i = 0;
    const __m512i vc = _mm512_set1_epi32(c);
    for (; i + 16 <= n; i += 16) {
        __m512i vd = _mm512_loadu_si512((const void *)(dst + i));
        __m512i vs = _mm512_add_epi32(_mm512_loadu_si512((const void *)(src + i)), vc);
        _mm512_storeu_si512((void *)(dst + i), qcm_ilogsum_avx512(vd, vs));
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512i vd = _mm512_maskz_loadu_epi32(km, dst + i);
        __m512i vs = _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, src + i), vc);
        _mm512_mask_storeu_epi32(dst + i, km, qcm_ilogsum_avx512(vd, vs));
    }
}

static inline void qcm_froot_local_begin_vec(float * __restrict__ a0, int * __restrict__ bestr, const float * __restrict__ src, float bsc, int y, int n) {
    int i = 0;
    const __m512 vb = _mm512_set1_ps(bsc);
    const __m512i vy = _mm512_set1_epi32(y);
    for (; i + 16 <= n; i += 16) {
        __m512 va = _mm512_loadu_ps(a0 + i);
        __m512 vc = _mm512_add_ps(_mm512_loadu_ps(src + i), vb);
        __mmask16 m = _mm512_cmp_ps_mask(vc, va, _CMP_GT_OQ);
        if (m) {
            _mm512_mask_storeu_ps(a0 + i, m, vc);
            _mm512_mask_storeu_epi32(bestr + i, m, vy);
        }
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512 va = _mm512_maskz_loadu_ps(km, a0 + i);
        __m512 vc = _mm512_add_ps(_mm512_maskz_loadu_ps(km, src + i), vb);
        __mmask16 m = km & _mm512_cmp_ps_mask(vc, va, _CMP_GT_OQ);
        if (m) {
            _mm512_mask_storeu_ps(a0 + i, m, vc);
            _mm512_mask_storeu_epi32(bestr + i, m, vy);
        }
    }
}

static inline void qcm_iroot_local_begin_vec(int * __restrict__ a0, int * __restrict__ bestr, const int * __restrict__ src, int bsc, int y, int n) {
    int i = 0;
    const __m512i vb = _mm512_set1_epi32(bsc);
    const __m512i vy = _mm512_set1_epi32(y);
    for (; i + 16 <= n; i += 16) {
        __m512i va = _mm512_loadu_si512((const void *)(a0 + i));
        __m512i vc = _mm512_add_epi32(_mm512_loadu_si512((const void *)(src + i)), vb);
        __mmask16 m = _mm512_cmpgt_epi32_mask(vc, va);
        if (m) {
            _mm512_mask_storeu_epi32(a0 + i, m, vc);
            _mm512_mask_storeu_epi32(bestr + i, m, vy);
        }
    }
    if (i < n) {
        __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
        __m512i va = _mm512_maskz_loadu_epi32(km, a0 + i);
        __m512i vc = _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, src + i), vb);
        __mmask16 m = km & _mm512_cmpgt_epi32_mask(vc, va);
        if (m) {
            _mm512_mask_storeu_epi32(a0 + i, m, vc);
            _mm512_mask_storeu_epi32(bestr + i, m, vy);
        }
    }
}

static inline void qcm_fcyk_cnum_vec(
    float * __restrict__ dst, const float * __restrict__ init_row,
    float * const *alpha_y, int y, const float *tsc,
    int cnum, int skip_a0, int dp_y, int n)
{
    int i = 0;
    const float *a0 = alpha_y[y]     + dp_y;
    const float *a1 = alpha_y[y + 1] + dp_y;
    const float *in = init_row       + dp_y;
    const __m512 t0 = _mm512_set1_ps(tsc[0]);
    const __m512 t1 = _mm512_set1_ps(tsc[1]);
    if (cnum == 3) {
        const float *a2 = alpha_y[y + 2] + dp_y;
        const __m512 t2 = _mm512_set1_ps(tsc[2]);
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a2 + i), t2),
                                     _mm512_add_ps(_mm512_loadu_ps(a1 + i), t1));
            v = _mm512_max_ps(v, _mm512_loadu_ps(in + i));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a0 + i), t0));
            _mm512_storeu_ps(dst + i, v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_maskz_loadu_ps(km, a2 + i), t2),
                                     _mm512_add_ps(_mm512_maskz_loadu_ps(km, a1 + i), t1));
            v = _mm512_max_ps(v, _mm512_maskz_loadu_ps(km, in + i));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a0 + i), t0));
            _mm512_mask_storeu_ps(dst + i, km, v);
        }
    } else if (cnum == 6) {
        const float *a2 = alpha_y[y + 2] + dp_y, *a3 = alpha_y[y + 3] + dp_y;
        const float *a4 = alpha_y[y + 4] + dp_y, *a5 = alpha_y[y + 5] + dp_y;
        const __m512 t2 = _mm512_set1_ps(tsc[2]), t3 = _mm512_set1_ps(tsc[3]);
        const __m512 t4 = _mm512_set1_ps(tsc[4]), t5 = _mm512_set1_ps(tsc[5]);
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a5 + i), t5), _mm512_loadu_ps(in + i));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a4 + i), t4));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a3 + i), t3));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a2 + i), t2));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a1 + i), t1));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a0 + i), t0));
            _mm512_storeu_ps(dst + i, v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_maskz_loadu_ps(km, a5 + i), t5), _mm512_maskz_loadu_ps(km, in + i));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a4 + i), t4));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a3 + i), t3));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a2 + i), t2));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a1 + i), t1));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a0 + i), t0));
            _mm512_mask_storeu_ps(dst + i, km, v);
        }
    } else if (cnum == 4) {
        const float *a2 = alpha_y[y + 2] + dp_y, *a3 = alpha_y[y + 3] + dp_y;
        const __m512 t2 = _mm512_set1_ps(tsc[2]), t3 = _mm512_set1_ps(tsc[3]);
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a3 + i), t3),
                                     _mm512_add_ps(_mm512_loadu_ps(a2 + i), t2));
            v = _mm512_max_ps(v, _mm512_loadu_ps(in + i));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a1 + i), t1));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a0 + i), t0));
            _mm512_storeu_ps(dst + i, v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_maskz_loadu_ps(km, a3 + i), t3),
                                     _mm512_add_ps(_mm512_maskz_loadu_ps(km, a2 + i), t2));
            v = _mm512_max_ps(v, _mm512_maskz_loadu_ps(km, in + i));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a1 + i), t1));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a0 + i), t0));
            _mm512_mask_storeu_ps(dst + i, km, v);
        }
    } else if (cnum == 5) {
        const float *a2 = alpha_y[y + 2] + dp_y, *a3 = alpha_y[y + 3] + dp_y, *a4 = alpha_y[y + 4] + dp_y;
        const __m512 t2 = _mm512_set1_ps(tsc[2]), t3 = _mm512_set1_ps(tsc[3]), t4 = _mm512_set1_ps(tsc[4]);
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a4 + i), t4),
                                     _mm512_add_ps(_mm512_loadu_ps(a3 + i), t3));
            v = _mm512_max_ps(v, _mm512_loadu_ps(in + i));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a1 + i), t1));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a2 + i), t2));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a0 + i), t0));
            _mm512_storeu_ps(dst + i, v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_maskz_loadu_ps(km, a4 + i), t4),
                                     _mm512_add_ps(_mm512_maskz_loadu_ps(km, a3 + i), t3));
            v = _mm512_max_ps(v, _mm512_maskz_loadu_ps(km, in + i));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a1 + i), t1));
            v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a2 + i), t2));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a0 + i), t0));
            _mm512_mask_storeu_ps(dst + i, km, v);
        }
    } else if (cnum == 2) {
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a1 + i), t1), _mm512_loadu_ps(in + i));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_loadu_ps(a0 + i), t0));
            _mm512_storeu_ps(dst + i, v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512 v = _mm512_max_ps(_mm512_add_ps(_mm512_maskz_loadu_ps(km, a1 + i), t1), _mm512_maskz_loadu_ps(km, in + i));
            if (!skip_a0) v = _mm512_max_ps(v, _mm512_add_ps(_mm512_maskz_loadu_ps(km, a0 + i), t0));
            _mm512_mask_storeu_ps(dst + i, km, v);
        }
    }
}

static inline void qcm_iins_cnum_vec(
    int * __restrict__ dst, const int * __restrict__ init_row,
    int * const *alpha_y, int y, const int *tsc,
    int cnum, int skip_a0, int dp_y, int n)
{
    int i = 0;
    const int *a0 = alpha_y[y]     + dp_y;
    const int *a1 = alpha_y[y + 1] + dp_y;
    const int *in = init_row       + dp_y;
    const __m512i t0 = _mm512_set1_epi32(tsc[0]);
    const __m512i t1 = _mm512_set1_epi32(tsc[1]);
    if (cnum == 3) {
        const int *a2 = alpha_y[y + 2] + dp_y;
        const __m512i t2 = _mm512_set1_epi32(tsc[2]);
        for (; i + 16 <= n; i += 16) {
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_loadu_si512((const void *)(a2 + i)), t2),
                                           _mm512_add_epi32(_mm512_loadu_si512((const void *)(a1 + i)), t1));
            v = qcm_ilogsum_avx512(v, _mm512_loadu_si512((const void *)(in + i)));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a0 + i)), t0));
            _mm512_storeu_si512((void *)(dst + i), v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a2 + i), t2),
                                           _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a1 + i), t1));
            v = qcm_ilogsum_avx512(v, _mm512_maskz_loadu_epi32(km, in + i));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a0 + i), t0));
            _mm512_mask_storeu_epi32(dst + i, km, v);
        }
    } else if (cnum == 6) {
        const int *a2 = alpha_y[y + 2] + dp_y, *a3 = alpha_y[y + 3] + dp_y;
        const int *a4 = alpha_y[y + 4] + dp_y, *a5 = alpha_y[y + 5] + dp_y;
        const __m512i t2 = _mm512_set1_epi32(tsc[2]), t3 = _mm512_set1_epi32(tsc[3]);
        const __m512i t4 = _mm512_set1_epi32(tsc[4]), t5 = _mm512_set1_epi32(tsc[5]);
        for (; i + 16 <= n; i += 16) {
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_loadu_si512((const void *)(a5 + i)), t5),
                                           _mm512_loadu_si512((const void *)(in + i)));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a4 + i)), t4));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a3 + i)), t3));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a2 + i)), t2));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a1 + i)), t1));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a0 + i)), t0));
            _mm512_storeu_si512((void *)(dst + i), v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a5 + i), t5),
                                           _mm512_maskz_loadu_epi32(km, in + i));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a4 + i), t4));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a3 + i), t3));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a2 + i), t2));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a1 + i), t1));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a0 + i), t0));
            _mm512_mask_storeu_epi32(dst + i, km, v);
        }
    } else if (cnum == 4) {
        const int *a2 = alpha_y[y + 2] + dp_y, *a3 = alpha_y[y + 3] + dp_y;
        const __m512i t2 = _mm512_set1_epi32(tsc[2]), t3 = _mm512_set1_epi32(tsc[3]);
        for (; i + 16 <= n; i += 16) {
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_loadu_si512((const void *)(a3 + i)), t3),
                                           _mm512_add_epi32(_mm512_loadu_si512((const void *)(a2 + i)), t2));
            v = qcm_ilogsum_avx512(v, _mm512_loadu_si512((const void *)(in + i)));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a1 + i)), t1));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a0 + i)), t0));
            _mm512_storeu_si512((void *)(dst + i), v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a3 + i), t3),
                                           _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a2 + i), t2));
            v = qcm_ilogsum_avx512(v, _mm512_maskz_loadu_epi32(km, in + i));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a1 + i), t1));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a0 + i), t0));
            _mm512_mask_storeu_epi32(dst + i, km, v);
        }
    } else if (cnum == 5) {
        const int *a2 = alpha_y[y + 2] + dp_y, *a3 = alpha_y[y + 3] + dp_y, *a4 = alpha_y[y + 4] + dp_y;
        const __m512i t2 = _mm512_set1_epi32(tsc[2]), t3 = _mm512_set1_epi32(tsc[3]), t4 = _mm512_set1_epi32(tsc[4]);
        for (; i + 16 <= n; i += 16) {
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_loadu_si512((const void *)(a4 + i)), t4),
                                           _mm512_add_epi32(_mm512_loadu_si512((const void *)(a3 + i)), t3));
            v = qcm_ilogsum_avx512(v, _mm512_loadu_si512((const void *)(in + i)));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a1 + i)), t1));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a2 + i)), t2));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a0 + i)), t0));
            _mm512_storeu_si512((void *)(dst + i), v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a4 + i), t4),
                                           _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a3 + i), t3));
            v = qcm_ilogsum_avx512(v, _mm512_maskz_loadu_epi32(km, in + i));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a1 + i), t1));
            v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a2 + i), t2));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a0 + i), t0));
            _mm512_mask_storeu_epi32(dst + i, km, v);
        }
    } else if (cnum == 2) {
        for (; i + 16 <= n; i += 16) {
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_loadu_si512((const void *)(a1 + i)), t1),
                                           _mm512_loadu_si512((const void *)(in + i)));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_loadu_si512((const void *)(a0 + i)), t0));
            _mm512_storeu_si512((void *)(dst + i), v);
        }
        if (i < n) {
            __mmask16 km = (__mmask16)((1u << (n - i)) - 1u);
            __m512i v = qcm_ilogsum_avx512(_mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a1 + i), t1),
                                           _mm512_maskz_loadu_epi32(km, in + i));
            if (!skip_a0) v = qcm_ilogsum_avx512(v, _mm512_add_epi32(_mm512_maskz_loadu_epi32(km, a0 + i), t0));
            _mm512_mask_storeu_epi32(dst + i, km, v);
        }
    }
}

#endif /* __AVX512F__ */
#endif /* QCM_AVX512_H */
