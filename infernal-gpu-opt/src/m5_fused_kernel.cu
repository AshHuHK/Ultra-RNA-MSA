/*
 * m5_fused_kernel.cu — Clean search-only LY=1 DP kernels for H800 (sm_90):
 *   1. __grid_constant__ M5CMDesc + __shared__ M5WinState (uniform window pointers in SMEM)
 *      eliminates register bloat -> <=64 regs, 0 spills on CYK 128 (8 blk/SM = 1,056 resident!).
 *   2. Node-level child-load fusion (GPU_M5FusedTask): groups up to 3 simple states
 *      ({MP,MR,IR} at Level 0, {ML,D} at Level > 0) sharing child-end and sdr. All
 *      member states read child values at the exact same dp = d - sd[s], cutting alpha
 *      loads by >2.0x with zero shuffles and 100% bit-exact child accumulation order.
 *   3. Exact A0 numerical parity for Inside (MAXPLUS=false):
 *      - No FMA contraction in init_sc: __fadd_rn(__fmul_rn(el_selfsc, dp), endsc)
 *      - Strict ascending k left-fold in B_st with 2x/4x d-tile ILP (hides SFU latency)
 *      - Exact 128-thread virtual group IL prefix scan (runs up to 4 IL states concurrently
 *        at bs=512 while matching A0 bs=128 reduction tree bit-for-bit).
 *   4. Zero-barrier warp-private IL scan for CYK (MAXPLUS=true).
 *   5. Intra-window SMEM s_root + s_right, zero __ldg() on mutable alpha/alpha_begl,
 *      strict __syncwarp() around all per-warp SMEM reuse for Hopper ITS safety.
 */

#include "gpu_types.h"
#include <math.h>
#include <stdint.h>

struct M5CMDesc {
    int M;
    int W;
    int abc_Kp;
    float el_selfsc;
    int has_local_begins;
    int n_begl;

    const int8_t *sttype;
    const int8_t *stid;
    const int    *cfirst;
    const int    *cnum;
    const int    *emitmode;
    const int    *sd;
    const int    *sdr;
    const float  *tsc;
    const float  *oesc;
    const int    *oesc_offset;
    const float  *beginsc;
    const float  *endsc;
    const int    *begl_map;
    const int    *dmin1;
    const int    *dmax1;
    const int    *begl_lo;
    const int    *begl_width;

    GPU_DPLayout ly;
    GPU_M5Sched  sched;
};

/* Uniform per-CTA window state in SMEM (saves 20+ live 64-bit pointer registers!). */
struct M5WinState {
    float         *alpha;
    float         *alpha_begl;
    float         *n3_act;
    const uint8_t *dsq;
    float         *alpha_cur;
    const float   *alpha_prv;
    int           *root_ord;
    int            win;
    int            i0;
    int            j0;
    int            dmin0;
    int            dmax0;
    int            dmin_j_cur;
};

__device__ __forceinline__ float m5_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float m5_log2f(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float m5_logsum(float a, float b) {
    float mx = fmaxf(a, b);
    float mn = fminf(a, b);
    if (mn < GPU_IMPOSSIBLE + 1.0f) return mx;
    float diff = mx - mn;
    if (diff >= 23.0f) return mx;
    return mx + __log2f(1.0f + __expf((mn - mx) * 0.6931472f));
}

template <bool MAXPLUS>
__device__ __forceinline__ float m5_combine(float a, float b) {
    return MAXPLUS ? fmaxf(a, b) : m5_logsum(a, b);
}

__device__ __forceinline__ int m5_imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int m5_imax(int a, int b) { return a > b ? a : b; }

/* Exact no-FMA init_sc matching host FCalcInitDPScores (el_selfsc * d + endsc). */
__device__ __forceinline__ float m5_init_sc(float endsc_v, float el_selfsc, int dp) {
    return GPU_NOT_IMPOSSIBLE(endsc_v)
        ? __fadd_rn(__fmul_rn(el_selfsc, (float)dp), endsc_v)
        : GPU_IMPOSSIBLE;
}

__device__ __forceinline__ int m5_float_to_ord(float v) {
    int i = __float_as_int(v);
    return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float m5_ord_to_float(int o) {
    return __int_as_float((o >= 0) ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ void m5_atomic_max_float(int *addr, float val) {
    if (!GPU_NOT_IMPOSSIBLE(val)) return;
    atomicMax(addr, m5_float_to_ord(val));
}

__device__ __forceinline__ float m5_warp_sum_scan(float v) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

template <bool MAXPLUS>
__device__ __forceinline__ float m5_warp_combine_scan(float v) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v = m5_combine<MAXPLUS>(prev, v);
    }
    return v;
}

__device__ __forceinline__ void m5_easel_count_rna(uint8_t c, float w[4]) {
    w[0] = w[1] = w[2] = w[3] = 0.0f;
    if (c < 4) { w[c] = 1.0f; return; }
    static const uint8_t mask[12] = { 0, 5, 10, 3, 12, 6, 9, 11, 14, 7, 13, 15 };
    if (c >= 16) return;
    uint8_t m = mask[c - 4];
    int n = __popc(m);
    if (!n) return;
    float p = 1.0f / (float)n;
    for (int a = 0; a < 4; a++) if (m & (1u << a)) w[a] = p;
}

__device__ __noinline__ float m5_null3_correction(
    const float *hi, const float *lo, int d, const GPU_Null3 n3)
{
    float c[4], tot = 0.0f;
    for (int a = 0; a < 4; a++) { c[a] = hi[a] - lo[a]; if (c[a] < 0.0f) c[a] = 0.0f; tot += c[a]; }
    float score = n3.log2_omega;
    for (int a = 0; a < 4; a++) {
        float comp = (tot > 0.0f) ? c[a] / tot : 0.25f;
        if (comp > 0.0f) score += (log2f(comp) - n3.log2_null[a]) * comp * (float)d;
    }
    float mx = fmaxf(0.0f, score), mn = fminf(0.0f, score);
    return (mx - mn >= 50.0f) ? mx : mx + log2f(1.0f + exp2f(mn - mx));
}

struct M5WarpCache {
    int   yoff[GPU_MAXCONNECT];
    int   ylo[GPU_MAXCONNECT];
    int   yhi[GPU_MAXCONNECT];
    float tv[3][GPU_MAXCONNECT];
    int   cstart[3];
    int   voff[3];
    int   dn[3];
    int   dx[3];
    int   sd[3];
    int   em[3];
    int   oesc_off[3];
    float endsc[3];
    float beginsc[3];
    float esc_const[3];
};

/* Inline warp-private IL for CYK (MAXPLUS=true): zero ABI spill, zero CTA barriers. */
__device__ __forceinline__ void m5_il_eval_warp_cyk(
    const M5CMDesc &cm, const M5WinState &ws, int v, int j, int dn, int dx,
    int use_il_zero_emissions, M5WarpCache &wc)
{
    if (dn > dx) return;
    int lane = threadIdx.x & 31;
    int first = __ldg(&cm.cfirst[v]);
    int cn = __ldg(&cm.cnum[v]);
    const float *tsc_v = cm.tsc + v * GPU_MAXCONNECT;
    float endsc_v = __ldg(&cm.endsc[v]);
    int oesc_off = __ldg(&cm.oesc_offset[v]);
    float beginsc_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
    bool fold = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beginsc_v);
    int yoff_self = -1;
    float t_self = GPU_IMPOSSIBLE;

    __syncwarp();
    if (lane < cn) {
        int yc = first + lane;
        wc.tv[0][lane] = __ldg(&tsc_v[lane]);
        int lo = __ldg(&cm.ly.a_lo[yc]);
        wc.ylo[lane] = lo;
        wc.yhi[lane] = __ldg(&cm.ly.a_hi[yc]);
        wc.yoff[lane] = __ldg(&cm.ly.a_off[yc]) - lo;
    }
    __syncwarp();
    for (int q = 0; q < cn; q++) {
        if (first + q == v) { yoff_self = q; t_self = wc.tv[0][q]; break; }
    }
    int v_adj = __ldg(&cm.ly.a_off[v]) - __ldg(&cm.ly.a_lo[v]);
    int len = dx - dn + 1;
    float *acur = ws.alpha_cur;
    const uint8_t *dsq = ws.dsq;

    if (yoff_self < 0 || !GPU_NOT_IMPOSSIBLE(t_self)) {
        for (int k = lane; k < len; k += 32) {
            int d = dn + k;
            int dp = d - 1;
            float sc = m5_init_sc(endsc_v, cm.el_selfsc, dp);
            for (int q = 0; q < cn; q++) {
                float cy = (dp < wc.ylo[q] || dp > wc.yhi[q]) ? GPU_IMPOSSIBLE : acur[wc.yoff[q] + dp];
                sc = fmaxf(sc, cy + wc.tv[0][q]);
            }
            float esc = (oesc_off >= 0 && !use_il_zero_emissions) ? __ldg(&cm.oesc[oesc_off + dsq[j - d + 1]]) : 0.0f;
            float val = sc + esc;
            acur[v_adj + d] = val;
            if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], val + beginsc_v);
        }
        return;
    }

    float carry_ce = 0.0f;
    float carry_pls = GPU_IMPOSSIBLE;
    for (int t_off = 0; t_off < len; t_off += 32) {
        int k = t_off + lane;
        int d = dn + k;
        bool act = (k < len);
        float esc = 0.0f;
        float gamma = GPU_IMPOSSIBLE;
        if (act) {
            int dp = d - 1;
            if (oesc_off >= 0 && !use_il_zero_emissions)
                esc = __ldg(&cm.oesc[oesc_off + dsq[j - d + 1]]);
            float sc = m5_init_sc(endsc_v, cm.el_selfsc, dp);
            for (int q = 0; q < cn; q++) {
                if (q == yoff_self) continue;
                float cy = (dp < wc.ylo[q] || dp > wc.yhi[q]) ? GPU_IMPOSSIBLE : acur[wc.yoff[q] + dp];
                sc = fmaxf(sc, cy + wc.tv[0][q]);
            }
            gamma = sc + esc;
        }
        float ce = 0.0f;
        if (!use_il_zero_emissions) {
            ce = carry_ce + m5_warp_sum_scan(act ? esc : 0.0f);
            carry_ce = __shfl_sync(0xFFFFFFFFu, ce, 31);
        }
        float b = __fmul_rn((float)k, t_self);
        float h = (act && GPU_NOT_IMPOSSIBLE(gamma)) ? __fsub_rn(__fsub_rn(gamma, ce), b) : GPU_IMPOSSIBLE;
        float pls = fmaxf(carry_pls, m5_warp_combine_scan<true>(h));
        carry_pls = __shfl_sync(0xFFFFFFFFu, pls, 31);
        if (act) {
            float val = GPU_NOT_IMPOSSIBLE(pls) ? __fadd_rn(__fadd_rn(ce, b), pls) : GPU_IMPOSSIBLE;
            acur[v_adj + d] = val;
            if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], val + beginsc_v);
        }
    }
}

/* Exact 128-thread virtual-group IL scan for Inside (MAXPLUS=false). */
template <int BS>
__device__ __forceinline__ void m5_il_level_inside_128grp(
    const M5CMDesc &cm, const M5WinState &ws, int il0, int il1, int j, int jp_g,
    int use_il_zero_emissions,
    float s_tails_sum[BS / 128][4], float s_tails_lsum[BS / 128][4],
    float s_carry_ce[BS / 128], float s_carry_pls[BS / 128], int s_grp_len[BS / 128])
{
    constexpr int NGRP = BS / 128;
    int tid = threadIdx.x;
    int grp = tid >> 7;
    int ltid = tid & 127;
    int lwarp = ltid >> 5;
    int lane = ltid & 31;
    float *acur = ws.alpha_cur;
    const uint8_t *dsq = ws.dsq;

    for (int q_base = il0; q_base < il1; q_base += NGRP) {
        int q = q_base + grp;
        bool grp_act = (q < il1);
        int v = grp_act ? cm.sched.il_state[q] : -1;
        int dn = grp_act ? __ldg(&cm.dmin1[v]) : 0;
        int dx = grp_act ? m5_imin(__ldg(&cm.dmax1[v]), jp_g) : -1;
        int len = (grp_act && dx >= dn) ? (dx - dn + 1) : 0;
        if (ltid == 0) {
            s_grp_len[grp] = len;
            s_carry_ce[grp] = 0.0f;
            s_carry_pls[grp] = GPU_IMPOSSIBLE;
        }
        __syncthreads();
        int max_len = 0;
        #pragma unroll
        for (int g = 0; g < NGRP; g++) max_len = m5_imax(max_len, s_grp_len[g]);
        if (max_len <= 0) continue;

        int first = 0, cn = 0, oesc_off = -1, yoff_self = -1, v_adj = 0;
        float endsc_v = GPU_IMPOSSIBLE, t_self = GPU_IMPOSSIBLE, beginsc_v = GPU_IMPOSSIBLE;
        bool fold = false;
        const float *tsc_v = NULL;
        if (len > 0) {
            first = __ldg(&cm.cfirst[v]);
            cn = __ldg(&cm.cnum[v]);
            tsc_v = cm.tsc + v * GPU_MAXCONNECT;
            endsc_v = __ldg(&cm.endsc[v]);
            oesc_off = __ldg(&cm.oesc_offset[v]);
            beginsc_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
            fold = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beginsc_v);
            v_adj = __ldg(&cm.ly.a_off[v]) - __ldg(&cm.ly.a_lo[v]);
            for (int c = 0; c < cn; c++) {
                if (first + c == v) { yoff_self = c; t_self = __ldg(&tsc_v[c]); break; }
            }
        }
        bool has_self = (len > 0 && yoff_self >= 0 && GPU_NOT_IMPOSSIBLE(t_self));

        if (len > 0 && !has_self) {
            for (int k = ltid; k < len; k += 128) {
                int d = dn + k;
                int dp = d - 1;
                float sc = m5_init_sc(endsc_v, cm.el_selfsc, dp);
                for (int c = 0; c < cn; c++) {
                    int yc = first + c;
                    float cy = (dp < __ldg(&cm.ly.a_lo[yc]) || dp > __ldg(&cm.ly.a_hi[yc]))
                        ? GPU_IMPOSSIBLE
                        : acur[__ldg(&cm.ly.a_off[yc]) - __ldg(&cm.ly.a_lo[yc]) + dp];
                    sc = m5_logsum(sc, cy + __ldg(&tsc_v[c]));
                }
                float esc = (oesc_off >= 0 && !use_il_zero_emissions) ? __ldg(&cm.oesc[oesc_off + dsq[j - d + 1]]) : 0.0f;
                float val = sc + esc;
                acur[v_adj + d] = val;
                if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                    m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], val + beginsc_v);
            }
        }

        for (int t_off = 0; t_off < max_len; t_off += 128) {
            int k = t_off + ltid;
            int d = dn + k;
            bool act = (has_self && k < len);
            float esc = 0.0f;
            float gamma = GPU_IMPOSSIBLE;
            if (act) {
                int dp = d - 1;
                if (oesc_off >= 0 && !use_il_zero_emissions)
                    esc = __ldg(&cm.oesc[oesc_off + dsq[j - d + 1]]);
                float sc = m5_init_sc(endsc_v, cm.el_selfsc, dp);
                for (int c = 0; c < cn; c++) {
                    if (c == yoff_self) continue;
                    int yc = first + c;
                    float cy = (dp < __ldg(&cm.ly.a_lo[yc]) || dp > __ldg(&cm.ly.a_hi[yc]))
                        ? GPU_IMPOSSIBLE
                        : acur[__ldg(&cm.ly.a_off[yc]) - __ldg(&cm.ly.a_lo[yc]) + dp];
                    sc = m5_logsum(sc, cy + __ldg(&tsc_v[c]));
                }
                gamma = sc + esc;
            }

            float ce_val = 0.0f;
            if (!use_il_zero_emissions) {
                float ws_scan = m5_warp_sum_scan(act ? esc : 0.0f);
                if (lane == 31) s_tails_sum[grp][lwarp] = ws_scan;
                __syncthreads();
                if (lwarp == 0) {
                    float t = (lane < 4) ? s_tails_sum[grp][lane] : 0.0f;
                    t = m5_warp_sum_scan(t);
                    if (lane < 4) s_tails_sum[grp][lane] = t;
                }
                __syncthreads();
                if (lwarp > 0) ws_scan += s_tails_sum[grp][lwarp - 1];
                ce_val = s_carry_ce[grp] + ws_scan;
            }

            float b = __fmul_rn((float)k, t_self);
            float h = (act && GPU_NOT_IMPOSSIBLE(gamma)) ? __fsub_rn(__fsub_rn(gamma, ce_val), b) : GPU_IMPOSSIBLE;

            float wl = m5_warp_combine_scan<false>(h);
            if (lane == 31) s_tails_lsum[grp][lwarp] = wl;
            __syncthreads();
            if (lwarp == 0) {
                float t = (lane < 4) ? s_tails_lsum[grp][lane] : GPU_IMPOSSIBLE;
                t = m5_warp_combine_scan<false>(t);
                if (lane < 4) s_tails_lsum[grp][lane] = t;
            }
            __syncthreads();
            if (lwarp > 0) wl = m5_logsum(wl, s_tails_lsum[grp][lwarp - 1]);
            float pls_val = m5_logsum(s_carry_pls[grp], wl);

            if (act) {
                float val = GPU_NOT_IMPOSSIBLE(pls_val) ? __fadd_rn(__fadd_rn(ce_val, b), pls_val) : GPU_IMPOSSIBLE;
                acur[v_adj + d] = val;
                if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                    m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], val + beginsc_v);
            }
            __syncthreads(); /* WAR barrier before ltid==127 overwrites s_carry */
            if (ltid == 127 && has_self) {
                if (!use_il_zero_emissions) s_carry_ce[grp] = ce_val;
                s_carry_pls[grp] = pls_val;
            }
            __syncthreads();
        }
    }
}

/* Helper to emit and store one fused state member (inlined, zero local arrays!). */
__device__ __forceinline__ void m5_store_member(
    const M5CMDesc &cm, const M5WinState &ws, const M5WarpCache &wc,
    int s, int dp, float sc_val, int j, int dsq_j_val)
{
    int d = dp + wc.sd[s];
    if (d >= wc.dn[s] && d <= wc.dx[s]) {
        int ems = wc.em[s];
        int offs = wc.oesc_off[s];
        float esc = wc.esc_const[s];
        if (ems == GPU_EMITLEFT)
            esc = (offs >= 0) ? __ldg(&cm.oesc[offs + ws.dsq[j - d + 1]]) : 0.0f;
        else if (ems == GPU_EMITPAIR)
            esc = (offs >= 0) ? __ldg(&cm.oesc[offs + ws.dsq[j - d + 1] * cm.abc_Kp + dsq_j_val]) : 0.0f;
        float val = sc_val + esc;
        ws.alpha_cur[wc.voff[s] + d] = val;
        float beg = wc.beginsc[s];
        if (cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beg) && d >= ws.dmin0 && d <= ws.dmax0)
            m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], val + beg);
    }
}

/* Dispatch helper for IL stage (avoids compiling Inside IL SMEM/loops into CYK). */
template <bool MAXPLUS, int BS>
struct M5ILRunner {
    static __device__ __forceinline__ void run(
        const M5CMDesc &cm, const M5WinState &ws, int il0, int il1, int j, int jp_g,
        int use_il_zero_emissions, M5WarpCache &wc)
    {
        constexpr int NWARPS = BS / 32;
        int tid = threadIdx.x;
        int warp_id = tid >> 5;
        int lane = tid & 31;
        int ni = il1 - il0;
        if (ni >= NWARPS || (cm.M > 0 && (cm.ly.a_width / cm.M) <= 128)) {
            for (int q = il0 + warp_id; q < il1; q += NWARPS) {
                int v = cm.sched.il_state[q];
                m5_il_eval_warp_cyk(cm, ws, v, j, __ldg(&cm.dmin1[v]), m5_imin(__ldg(&cm.dmax1[v]), jp_g),
                                    use_il_zero_emissions, wc);
            }
            return;
        }
        /* Wide IL states (avg width > 128, e.g. Intron_gpI, RNaseP): block-cooperative CYK IL scan! */
        __shared__ float s_wt_sum[NWARPS];
        __shared__ float s_wt_max[NWARPS];
        __shared__ float s_c_ce;
        __shared__ float s_c_pls;
        float *acur = ws.alpha_cur;
        const uint8_t *dsq = ws.dsq;
        for (int q = il0; q < il1; q++) {
            int v = cm.sched.il_state[q];
            int dn = __ldg(&cm.dmin1[v]);
            int dx = m5_imin(__ldg(&cm.dmax1[v]), jp_g);
            if (dn > dx) continue;
            int first = __ldg(&cm.cfirst[v]);
            int cn = __ldg(&cm.cnum[v]);
            const float *tsc_v = cm.tsc + v * GPU_MAXCONNECT;
            float endsc_v = __ldg(&cm.endsc[v]);
            int oesc_off = __ldg(&cm.oesc_offset[v]);
            float beginsc_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
            bool fold = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beginsc_v);
            int yoff_self = -1;
            float t_self = GPU_IMPOSSIBLE;
            __syncwarp();
            if (lane < cn) {
                int yc = first + lane;
                wc.tv[0][lane] = __ldg(&tsc_v[lane]);
                int lo = __ldg(&cm.ly.a_lo[yc]);
                wc.ylo[lane] = lo;
                wc.yhi[lane] = __ldg(&cm.ly.a_hi[yc]);
                wc.yoff[lane] = __ldg(&cm.ly.a_off[yc]) - lo;
            }
            __syncwarp();
            for (int c = 0; c < cn; c++) if (first + c == v) { yoff_self = c; t_self = wc.tv[0][c]; break; }
            int v_adj = __ldg(&cm.ly.a_off[v]) - __ldg(&cm.ly.a_lo[v]);
            int len = dx - dn + 1;
            if (yoff_self < 0 || !GPU_NOT_IMPOSSIBLE(t_self)) {
                for (int k = tid; k < len; k += BS) {
                    int d = dn + k, dp = d - 1;
                    float sc = m5_init_sc(endsc_v, cm.el_selfsc, dp);
                    for (int c = 0; c < cn; c++) {
                        float cy = (dp < wc.ylo[c] || dp > wc.yhi[c]) ? GPU_IMPOSSIBLE : acur[wc.yoff[c] + dp];
                        sc = fmaxf(sc, cy + wc.tv[0][c]);
                    }
                    float esc = (oesc_off >= 0 && !use_il_zero_emissions) ? __ldg(&cm.oesc[oesc_off + dsq[j - d + 1]]) : 0.0f;
                    float val = sc + esc;
                    acur[v_adj + d] = val;
                    if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                        m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], val + beginsc_v);
                }
                continue;
            }
            if (tid == 0) { s_c_ce = 0.0f; s_c_pls = GPU_IMPOSSIBLE; }
            __syncthreads();
            for (int t_off = 0; t_off < len; t_off += BS) {
                int k = t_off + tid, d = dn + k;
                bool act = (k < len);
                float esc = 0.0f, gamma = GPU_IMPOSSIBLE;
                if (act) {
                    int dp = d - 1;
                    if (oesc_off >= 0 && !use_il_zero_emissions)
                        esc = __ldg(&cm.oesc[oesc_off + dsq[j - d + 1]]);
                    float sc = m5_init_sc(endsc_v, cm.el_selfsc, dp);
                    for (int c = 0; c < cn; c++) {
                        if (c == yoff_self) continue;
                        float cy = (dp < wc.ylo[c] || dp > wc.yhi[c]) ? GPU_IMPOSSIBLE : acur[wc.yoff[c] + dp];
                        sc = fmaxf(sc, cy + wc.tv[0][c]);
                    }
                    gamma = sc + esc;
                }
                float ce = 0.0f;
                if (!use_il_zero_emissions) {
                    float ws_s = m5_warp_sum_scan(act ? esc : 0.0f);
                    if (lane == 31) s_wt_sum[warp_id] = ws_s;
                    __syncthreads();
                    if (warp_id == 0) {
                        float t = (lane < NWARPS) ? s_wt_sum[lane] : 0.0f;
                        t = m5_warp_sum_scan(t);
                        if (lane < NWARPS) s_wt_sum[lane] = t;
                    }
                    __syncthreads();
                    if (warp_id > 0) ws_s += s_wt_sum[warp_id - 1];
                    ce = s_c_ce + ws_s;
                }
                float b = __fmul_rn((float)k, t_self);
                float h = (act && GPU_NOT_IMPOSSIBLE(gamma)) ? __fsub_rn(__fsub_rn(gamma, ce), b) : GPU_IMPOSSIBLE;
                float wm = m5_warp_combine_scan<true>(h);
                if (lane == 31) s_wt_max[warp_id] = wm;
                __syncthreads();
                if (warp_id == 0) {
                    float t = (lane < NWARPS) ? s_wt_max[lane] : GPU_IMPOSSIBLE;
                    t = m5_warp_combine_scan<true>(t);
                    if (lane < NWARPS) s_wt_max[lane] = t;
                }
                __syncthreads();
                if (warp_id > 0) wm = fmaxf(wm, s_wt_max[warp_id - 1]);
                float pls = fmaxf(s_c_pls, wm);
                if (act) {
                    float val = GPU_NOT_IMPOSSIBLE(pls) ? __fadd_rn(__fadd_rn(ce, b), pls) : GPU_IMPOSSIBLE;
                    acur[v_adj + d] = val;
                    if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                        m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], val + beginsc_v);
                }
                if (t_off + BS < len) {
                    __syncthreads();
                    if (tid == BS - 1) {
                        if (!use_il_zero_emissions) s_c_ce = ce;
                        s_c_pls = pls;
                    }
                }
                __syncthreads();
            }
        }
    }
};

template <int BS>
struct M5ILRunner<false, BS> {
    static __device__ __forceinline__ void run(
        const M5CMDesc &cm, const M5WinState &ws, int il0, int il1, int j, int jp_g,
        int use_il_zero_emissions, M5WarpCache &)
    {
        constexpr int NGRP = BS / 128;
        __shared__ float s_tails_sum[NGRP][4];
        __shared__ float s_tails_lsum[NGRP][4];
        __shared__ float s_carry_ce[NGRP];
        __shared__ float s_carry_pls[NGRP];
        __shared__ int   s_grp_len[NGRP];
        m5_il_level_inside_128grp<BS>(cm, ws, il0, il1, j, jp_g, use_il_zero_emissions,
                                      s_tails_sum, s_tails_lsum, s_carry_ce, s_carry_pls, s_grp_len);
    }
};

template <bool MAXPLUS, int BS>
__device__ __forceinline__ void m5_dp_scan_body(
    const M5CMDesc &cm,
    const uint8_t *__restrict__ d_dsq_batch,
    const int64_t *__restrict__ d_dsq_offset,
    const int64_t *__restrict__ d_win_i0,
    const int64_t *__restrict__ d_win_j0,
    int n_windows,
    float *d_alpha,
    float *d_alpha_begl,
    float *d_vsc_root,
    float *d_bestsc_j,
    int perj_stride,
    int use_il_zero_emissions,
    float dmin_cut,
    int *d_dmin_j,
    GPU_Null3 n3,
    int *d_next_win,
    unsigned long long *d_prof)
{
    constexpr int NWARPS = BS / 32;
    int slot = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (!d_next_win && slot >= n_windows) return;

    extern __shared__ float s_dyn[];
    float *s_right = s_dyn;
    int *s_root = (cm.has_local_begins && cm.W + 1 <= 4096) ? reinterpret_cast<int *>(s_dyn + cm.sched.max_bif_y_len) : NULL;

    __shared__ M5WinState  ws;
    __shared__ M5WarpCache s_wc[NWARPS];
    __shared__ float       s_warp_max[NWARPS];

    M5WarpCache &wc = s_wc[warp_id];
    const int W1_max = cm.W + 1;

    if (tid == 0) {
        ws.alpha      = d_alpha      + (int64_t)slot * (int64_t)2 * cm.ly.a_width;
        ws.alpha_begl = d_alpha_begl + (int64_t)slot * cm.ly.begl_floats;
        ws.n3_act     = n3.enabled ? (n3.act + (int64_t)slot * W1_max * 4) : NULL;
        ws.dmin0      = cm.dmin1[0];
        ws.dmax0      = cm.dmax1[0];
    }
    __syncthreads();

#ifdef GPU_CLOCK_PROF_BUILD
    unsigned long long p_init = 0, p_simple = 0, p_il = 0, p_bif = 0, p_root = 0;
#else
    (void)d_prof;
#endif

    for (;;) {
        if (tid == 0) {
            int w = d_next_win ? atomicAdd(d_next_win, 1) : slot;
            ws.win = w;
            if (w < n_windows) {
                ws.i0  = (int)d_win_i0[w];
                ws.j0  = (int)d_win_j0[w];
                ws.dsq = d_dsq_batch + d_dsq_offset[w];
                ws.dmin_j_cur = 0x7fffffff;
            }
        }
        __syncthreads();
        if (ws.win >= n_windows) break;

#ifdef GPU_CLOCK_PROF_BUILD
        unsigned long long c0 = (d_prof && tid == 0) ? clock64() : 0ULL;
#endif
        {
            int64_t a_tot = (int64_t)2 * cm.ly.a_width;
            for (int64_t i = tid; i < a_tot; i += BS) ws.alpha[i] = GPU_IMPOSSIBLE;
            int L = ws.j0 - ws.i0 + 1;
            if (ws.i0 == 1 && (L + 1) < W1_max) {
                int L1 = L + 1;
                for (int b = 0; b < cm.n_begl; b++) {
                    int r_use = m5_imin(cm.ly.b_ring[b], L1);
                    int64_t cnt = (int64_t)r_use * cm.begl_width[b];
                    float *dst = ws.alpha_begl + cm.ly.b_base[b];
                    for (int64_t idx = tid; idx < cnt; idx += BS) dst[idx] = GPU_IMPOSSIBLE;
                }
            } else {
                for (int64_t i = tid; i < cm.ly.begl_floats; i += BS) ws.alpha_begl[i] = GPU_IMPOSSIBLE;
            }
            __syncthreads();

            for (int v = tid; v < cm.M; v += BS) {
                if (cm.sttype[v] == GPU_E_st) {
                    int off = cm.ly.a_off[v] - cm.ly.a_lo[v];
                    ws.alpha[off] = 0.0f;
                    ws.alpha[cm.ly.a_width + off] = 0.0f;
                }
            }
            if (ws.n3_act && tid < 4) ws.n3_act[tid] = 0.0f;
            __syncthreads();
        }
#ifdef GPU_CLOCK_PROF_BUILD
        if (d_prof && tid == 0) p_init += clock64() - c0;
#endif

        float vsc_root = GPU_IMPOSSIBLE;

        for (int j = ws.i0; j <= ws.j0; j++) {
            int jp_g = j - ws.i0 + 1;
            int dsq_j_val = ws.dsq[j];
            if (tid == 0) {
                int cur = j & 1;
                ws.alpha_cur = ws.alpha + (int64_t)cur * cm.ly.a_width;
                ws.alpha_prv = ws.alpha + (int64_t)(cur ^ 1) * cm.ly.a_width;
                ws.root_ord = s_root ? s_root : reinterpret_cast<int *>(ws.alpha_cur + cm.ly.a_off[0]);
                if (ws.n3_act) {
                    float w[4];
                    m5_easel_count_rna((uint8_t)dsq_j_val, w);
                    const float *prev = ws.n3_act + ((uint32_t)(jp_g - 1) % (uint32_t)W1_max) * 4;
                    float *curc = ws.n3_act + ((uint32_t)jp_g % (uint32_t)W1_max) * 4;
                    for (int a = 0; a < 4; a++) curc[a] = prev[a] + w[a];
                }
            }
            __syncthreads();

            if (cm.has_local_begins) {
                int dx0_r = m5_imin(ws.dmax0, jp_g);
                int imp_ord = m5_float_to_ord(GPU_IMPOSSIBLE);
                for (int d = ws.dmin0 + tid; d <= dx0_r; d += BS)
                    ws.root_ord[d - ws.dmin0] = imp_ord;
                __syncthreads();
            }

            for (int l = 0; l < cm.sched.n_levels; l++) {
                if (jp_g < cm.sched.lvl_min_d[l]) continue;
#ifdef GPU_CLOCK_PROF_BUILD
                unsigned long long ct0 = (d_prof && tid == 0) ? clock64() : 0ULL;
#endif

                /* ── 1. M5 Node-Fused Simple Tasks ── */
                int t0 = cm.sched.lvl_ftask_begin[l];
                int t1 = cm.sched.lvl_ftask_begin[l + 1];
                int nt = t1 - t0;
                auto exec_ftask = [&](int tk, int dp_start, int dp_step) {
                    GPU_M5FusedTask task = cm.sched.fused_tasks[tk];
                    int dp_lo = (int)task.dp_lo;
                    if (dp_lo > jp_g) return;
                    int dp_hi = m5_imin((int)task.dp_hi, jp_g);
                    int cfirst_min = task.cfirst_min;
                    int cspan = (int)task.cspan;
                    int ns = (int)task.ns;
                    const float *ay_row = task.sdr ? ws.alpha_prv : ws.alpha_cur;

                    __syncwarp();
                    if (lane < cspan) {
                        int yc = cfirst_min + lane;
                        int lo = __ldg(&cm.ly.a_lo[yc]);
                        wc.ylo[lane] = lo;
                        wc.yhi[lane] = __ldg(&cm.ly.a_hi[yc]);
                        wc.yoff[lane] = __ldg(&cm.ly.a_off[yc]) - lo;
                    }
                    if (lane < ns) {
                        int vs = task.v[lane];
                        int cfs = __ldg(&cm.cfirst[vs]);
                        int cns = __ldg(&cm.cnum[vs]);
                        int cs = cfs - cfirst_min;
                        wc.cstart[lane] = cs;
                        const float *tsc_s = cm.tsc + vs * GPU_MAXCONNECT;
                        for (int c = 0; c < cns; c++) wc.tv[lane][cs + c] = __ldg(&tsc_s[c]);
                        wc.voff[lane] = __ldg(&cm.ly.a_off[vs]) - __ldg(&cm.ly.a_lo[vs]);
                        wc.dn[lane] = __ldg(&cm.dmin1[vs]);
                        wc.dx[lane] = m5_imin(__ldg(&cm.dmax1[vs]), jp_g);
                        wc.sd[lane] = __ldg(&cm.sd[vs]);
                        wc.endsc[lane] = __ldg(&cm.endsc[vs]);
                        int ems = __ldg(&cm.emitmode[vs]);
                        int offs = __ldg(&cm.oesc_offset[vs]);
                        wc.em[lane] = ems;
                        wc.oesc_off[lane] = offs;
                        wc.esc_const[lane] = (ems == GPU_EMITRIGHT)
                            ? ((offs >= 0) ? __ldg(&cm.oesc[offs + dsq_j_val]) : GPU_IMPOSSIBLE)
                            : 0.0f;
                        wc.beginsc[lane] = cm.has_local_begins ? __ldg(&cm.beginsc[vs]) : GPU_IMPOSSIBLE;
                    }
                    __syncwarp();

                    if (task.is_begl) {
                        int bv = __ldg(&cm.begl_map[task.v[0]]);
                        int slot_v = (int)((uint32_t)j % (uint32_t)__ldg(&cm.ly.b_ring[bv]));
                        float *begl_adj = ws.alpha_begl + __ldg(&cm.ly.b_base[bv])
                                        + (int64_t)slot_v * __ldg(&cm.begl_width[bv]) - __ldg(&cm.begl_lo[bv]);
                        for (int dp = dp_lo + dp_start; dp <= dp_hi; dp += dp_step) {
                            int d = dp + wc.sd[0];
                            if (d < wc.dn[0] || d > wc.dx[0]) continue;
                            float sc = m5_init_sc(wc.endsc[0], cm.el_selfsc, dp);
                            for (int c = 0; c < cspan; c++) {
                                float cy = (dp < wc.ylo[c] || dp > wc.yhi[c]) ? GPU_IMPOSSIBLE : ay_row[wc.yoff[c] + dp];
                                sc = m5_combine<MAXPLUS>(sc, cy + wc.tv[0][c]);
                            }
                            begl_adj[d] = sc;
                            float beg = wc.beginsc[0];
                            if (cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beg) && d >= ws.dmin0 && d <= ws.dmax0)
                                m5_atomic_max_float(&ws.root_ord[d - ws.dmin0], sc + beg);
                        }
                    } else if (ns == 1) {
                        for (int dp = dp_lo + dp_start; dp <= dp_hi; dp += dp_step) {
                            float sc0 = m5_init_sc(wc.endsc[0], cm.el_selfsc, dp);
                            for (int c = 0; c < cspan; c++) {
                                float cy = (dp < wc.ylo[c] || dp > wc.yhi[c]) ? GPU_IMPOSSIBLE : ay_row[wc.yoff[c] + dp];
                                sc0 = m5_combine<MAXPLUS>(sc0, cy + wc.tv[0][c]);
                            }
                            m5_store_member(cm, ws, wc, 0, dp, sc0, j, dsq_j_val);
                        }
                    } else if (ns == 2) {
                        int cs0 = wc.cstart[0], cs1 = wc.cstart[1];
                        for (int dp = dp_lo + dp_start; dp <= dp_hi; dp += dp_step) {
                            float sc0 = m5_init_sc(wc.endsc[0], cm.el_selfsc, dp);
                            float sc1 = m5_init_sc(wc.endsc[1], cm.el_selfsc, dp);
                            for (int c = 0; c < cspan; c++) {
                                float cy = (dp < wc.ylo[c] || dp > wc.yhi[c]) ? GPU_IMPOSSIBLE : ay_row[wc.yoff[c] + dp];
                                if (c >= cs0) sc0 = m5_combine<MAXPLUS>(sc0, cy + wc.tv[0][c]);
                                if (c >= cs1) sc1 = m5_combine<MAXPLUS>(sc1, cy + wc.tv[1][c]);
                            }
                            m5_store_member(cm, ws, wc, 0, dp, sc0, j, dsq_j_val);
                            m5_store_member(cm, ws, wc, 1, dp, sc1, j, dsq_j_val);
                        }
                    } else {
                        int cs0 = wc.cstart[0], cs1 = wc.cstart[1], cs2 = wc.cstart[2];
                        for (int dp = dp_lo + dp_start; dp <= dp_hi; dp += dp_step) {
                            float sc0 = m5_init_sc(wc.endsc[0], cm.el_selfsc, dp);
                            float sc1 = m5_init_sc(wc.endsc[1], cm.el_selfsc, dp);
                            float sc2 = m5_init_sc(wc.endsc[2], cm.el_selfsc, dp);
                            for (int c = 0; c < cspan; c++) {
                                float cy = (dp < wc.ylo[c] || dp > wc.yhi[c]) ? GPU_IMPOSSIBLE : ay_row[wc.yoff[c] + dp];
                                if (c >= cs0) sc0 = m5_combine<MAXPLUS>(sc0, cy + wc.tv[0][c]);
                                if (c >= cs1) sc1 = m5_combine<MAXPLUS>(sc1, cy + wc.tv[1][c]);
                                if (c >= cs2) sc2 = m5_combine<MAXPLUS>(sc2, cy + wc.tv[2][c]);
                            }
                            m5_store_member(cm, ws, wc, 0, dp, sc0, j, dsq_j_val);
                            m5_store_member(cm, ws, wc, 1, dp, sc1, j, dsq_j_val);
                            m5_store_member(cm, ws, wc, 2, dp, sc2, j, dsq_j_val);
                        }
                    }
                };
                if (nt == 1) {
                    exec_ftask(t0, tid, BS);
                } else if (nt > 1 && nt < NWARPS) {
                    int wpg = NWARPS / nt;
                    int ti = warp_id / wpg;
                    if (ti < nt) {
                        int sub_tid = (warp_id - ti * wpg) * 32 + lane;
                        exec_ftask(t0 + ti, sub_tid, wpg * 32);
                    }
                } else {
                    for (int tk = t0 + warp_id; tk < t1; tk += NWARPS)
                        exec_ftask(tk, lane, 32);
                }
#ifdef GPU_CLOCK_PROF_BUILD
                unsigned long long ct1 = (d_prof && tid == 0) ? clock64() : 0ULL;
                if (d_prof && tid == 0) p_simple += ct1 - ct0;
#endif

                /* ── 2. IL states ── */
                int il0 = cm.sched.lvl_il_begin[l];
                int il1 = cm.sched.lvl_il_begin[l + 1];
                if (il0 < il1) {
                    M5ILRunner<MAXPLUS, BS>::run(cm, ws, il0, il1, j, jp_g, use_il_zero_emissions, wc);
                }
#ifdef GPU_CLOCK_PROF_BUILD
                unsigned long long ct2 = (d_prof && tid == 0) ? clock64() : 0ULL;
                if (d_prof && tid == 0) p_il += ct2 - ct1;
#endif

                /* ── 3. Bifurcation (B_st) states ── */
                int b0 = cm.sched.lvl_bif_begin[l];
                int b1 = cm.sched.lvl_bif_begin[l + 1];
                for (int qb = b0; qb < b1; qb++) {
                    int v = cm.sched.bif_state[qb];
                    int dn = __ldg(&cm.dmin1[v]);
                    int dx = m5_imin(__ldg(&cm.dmax1[v]), jp_g);
                    if (dn > dx) continue;
                    int w = __ldg(&cm.cfirst[v]);
                    int y = __ldg(&cm.cnum[v]);
                    int begl_w = __ldg(&cm.begl_map[w]);
                    int dmin_w = __ldg(&cm.dmin1[w]);
                    int dmax_w = m5_imin(__ldg(&cm.dmax1[w]), cm.W);
                    int dmin_y = __ldg(&cm.dmin1[y]);
                    int dmax_y = m5_imin(__ldg(&cm.dmax1[y]), jp_g);
                    int y_len = dmax_y - dmin_y + 1;
                    bool use_smem = (y_len > 0 && y_len <= cm.sched.max_bif_y_len);
                    int y_adj = __ldg(&cm.ly.a_off[y]) - __ldg(&cm.ly.a_lo[y]);
                    if (use_smem) {
                        const float *y_src = ws.alpha_cur + y_adj + dmin_y;
                        for (int idx = tid; idx < y_len; idx += BS) s_right[idx] = y_src[idx];
                        __syncthreads();
                    }
                    int ring_w = __ldg(&cm.ly.b_ring[begl_w]);
                    int j_slot_w = (int)((uint32_t)j % (uint32_t)ring_w);
                    int b_lo = __ldg(&cm.begl_lo[begl_w]);
                    int b_width = __ldg(&cm.begl_width[begl_w]);
                    const float *b_base_ptr = ws.alpha_begl + __ldg(&cm.ly.b_base[begl_w]);
                    int v_adj = __ldg(&cm.ly.a_off[v]) - __ldg(&cm.ly.a_lo[v]);
                    float endsc_v = __ldg(&cm.endsc[v]);
                    float beginsc_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
                    bool fold_root = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beginsc_v);

                    if (!MAXPLUS && BS >= 256) {
                        for (int d_base = dn + warp_id * 128; d_base <= dx; d_base += NWARPS * 128) {
                            int d0 = d_base + lane;
                            int d1 = d0 + 32, d2 = d0 + 64, d3 = d0 + 96;
                            bool act0 = (d0 <= dx), act1 = (d1 <= dx), act2 = (d2 <= dx), act3 = (d3 <= dx);
                            int d_tile_hi = m5_imin(dx, d_base + 127);
                            int k_lo = m5_imax(dmin_y, d_base - dmax_w);
                            int k_hi = m5_imin(dmax_y, d_tile_hi - dmin_w);
                            float a0 = act0 ? m5_init_sc(endsc_v, cm.el_selfsc, d0) : GPU_IMPOSSIBLE;
                            float a1 = act1 ? m5_init_sc(endsc_v, cm.el_selfsc, d1) : GPU_IMPOSSIBLE;
                            float a2 = act2 ? m5_init_sc(endsc_v, cm.el_selfsc, d2) : GPU_IMPOSSIBLE;
                            float a3 = act3 ? m5_init_sc(endsc_v, cm.el_selfsc, d3) : GPU_IMPOSSIBLE;
                            if (dmin_w <= dmax_w && dmin_y <= dmax_y && k_lo <= k_hi) {
                                int k_in_lo = m5_imax(k_lo, d_tile_hi - dmax_w);
                                int k_in_hi = m5_imin(k_hi, d_base - dmin_w);
                                int kk = k_lo;
                                int k_pre = m5_imin(k_hi, k_in_lo - 1);
                                for (; kk <= k_pre; kk++) {
                                    float r = use_smem ? s_right[kk - dmin_y] : ws.alpha_cur[y_adj + kk];
                                    if (!GPU_NOT_IMPOSSIBLE(r)) continue;
                                    int jp_wk = j_slot_w - kk; if (jp_wk < 0) jp_wk += ring_w;
                                    const float *row_p = b_base_ptr + (int64_t)jp_wk * b_width;
                                    int dl0 = d0 - kk; if (act0 && dl0 >= dmin_w && dl0 <= dmax_w) a0 = m5_logsum(a0, row_p[dl0 - b_lo] + r);
                                    int dl1 = d1 - kk; if (act1 && dl1 >= dmin_w && dl1 <= dmax_w) a1 = m5_logsum(a1, row_p[dl1 - b_lo] + r);
                                    int dl2 = d2 - kk; if (act2 && dl2 >= dmin_w && dl2 <= dmax_w) a2 = m5_logsum(a2, row_p[dl2 - b_lo] + r);
                                    int dl3 = d3 - kk; if (act3 && dl3 >= dmin_w && dl3 <= dmax_w) a3 = m5_logsum(a3, row_p[dl3 - b_lo] + r);
                                }
                                for (; kk <= k_in_hi; kk++) {
                                    float r = use_smem ? s_right[kk - dmin_y] : ws.alpha_cur[y_adj + kk];
                                    if (!GPU_NOT_IMPOSSIBLE(r)) continue;
                                    int jp_wk = j_slot_w - kk; if (jp_wk < 0) jp_wk += ring_w;
                                    const float *p = b_base_ptr + (int64_t)jp_wk * b_width + (d0 - kk - b_lo);
                                    if (act0) a0 = m5_logsum(a0, p[0]  + r);
                                    if (act1) a1 = m5_logsum(a1, p[32] + r);
                                    if (act2) a2 = m5_logsum(a2, p[64] + r);
                                    if (act3) a3 = m5_logsum(a3, p[96] + r);
                                }
                                for (; kk <= k_hi; kk++) {
                                    float r = use_smem ? s_right[kk - dmin_y] : ws.alpha_cur[y_adj + kk];
                                    if (!GPU_NOT_IMPOSSIBLE(r)) continue;
                                    int jp_wk = j_slot_w - kk; if (jp_wk < 0) jp_wk += ring_w;
                                    const float *row_p = b_base_ptr + (int64_t)jp_wk * b_width;
                                    int dl0 = d0 - kk; if (act0 && dl0 >= dmin_w && dl0 <= dmax_w) a0 = m5_logsum(a0, row_p[dl0 - b_lo] + r);
                                    int dl1 = d1 - kk; if (act1 && dl1 >= dmin_w && dl1 <= dmax_w) a1 = m5_logsum(a1, row_p[dl1 - b_lo] + r);
                                    int dl2 = d2 - kk; if (act2 && dl2 >= dmin_w && dl2 <= dmax_w) a2 = m5_logsum(a2, row_p[dl2 - b_lo] + r);
                                    int dl3 = d3 - kk; if (act3 && dl3 >= dmin_w && dl3 <= dmax_w) a3 = m5_logsum(a3, row_p[dl3 - b_lo] + r);
                                }
                            }
                            if (act0) { ws.alpha_cur[v_adj + d0] = a0; if (fold_root && d0 >= ws.dmin0 && d0 <= ws.dmax0) m5_atomic_max_float(&ws.root_ord[d0 - ws.dmin0], a0 + beginsc_v); }
                            if (act1) { ws.alpha_cur[v_adj + d1] = a1; if (fold_root && d1 >= ws.dmin0 && d1 <= ws.dmax0) m5_atomic_max_float(&ws.root_ord[d1 - ws.dmin0], a1 + beginsc_v); }
                            if (act2) { ws.alpha_cur[v_adj + d2] = a2; if (fold_root && d2 >= ws.dmin0 && d2 <= ws.dmax0) m5_atomic_max_float(&ws.root_ord[d2 - ws.dmin0], a2 + beginsc_v); }
                            if (act3) { ws.alpha_cur[v_adj + d3] = a3; if (fold_root && d3 >= ws.dmin0 && d3 <= ws.dmax0) m5_atomic_max_float(&ws.root_ord[d3 - ws.dmin0], a3 + beginsc_v); }
                        }
                    } else {
                        /* Compact 2x d-tile (64 d/warp): low register pressure for <=64 regs & 0 spills! */
                        for (int d_base = dn + warp_id * 64; d_base <= dx; d_base += NWARPS * 64) {
                            int d0 = d_base + lane;
                            int d1 = d0 + 32;
                            bool act0 = (d0 <= dx), act1 = (d1 <= dx);
                            int d_tile_hi = m5_imin(dx, d_base + 63);
                            int k_lo = m5_imax(dmin_y, d_base - dmax_w);
                            int k_hi = m5_imin(dmax_y, d_tile_hi - dmin_w);
                            float a0 = act0 ? m5_init_sc(endsc_v, cm.el_selfsc, d0) : GPU_IMPOSSIBLE;
                            float a1 = act1 ? m5_init_sc(endsc_v, cm.el_selfsc, d1) : GPU_IMPOSSIBLE;
                            if (dmin_w <= dmax_w && dmin_y <= dmax_y && k_lo <= k_hi) {
                                int k_in_lo = m5_imax(k_lo, d_tile_hi - dmax_w);
                                int k_in_hi = m5_imin(k_hi, d_base - dmin_w);
                                int kk = k_lo;
                                int k_pre = m5_imin(k_hi, k_in_lo - 1);
                                for (; kk <= k_pre; kk++) {
                                    float r = use_smem ? s_right[kk - dmin_y] : ws.alpha_cur[y_adj + kk];
                                    if (!GPU_NOT_IMPOSSIBLE(r)) continue;
                                    int jp_wk = j_slot_w - kk; if (jp_wk < 0) jp_wk += ring_w;
                                    const float *row_p = b_base_ptr + (int64_t)jp_wk * b_width;
                                    int dl0 = d0 - kk; if (act0 && dl0 >= dmin_w && dl0 <= dmax_w) a0 = m5_combine<MAXPLUS>(a0, row_p[dl0 - b_lo] + r);
                                    int dl1 = d1 - kk; if (act1 && dl1 >= dmin_w && dl1 <= dmax_w) a1 = m5_combine<MAXPLUS>(a1, row_p[dl1 - b_lo] + r);
                                }
                                for (; kk <= k_in_hi; kk++) {
                                    float r = use_smem ? s_right[kk - dmin_y] : ws.alpha_cur[y_adj + kk];
                                    if (!GPU_NOT_IMPOSSIBLE(r)) continue;
                                    int jp_wk = j_slot_w - kk; if (jp_wk < 0) jp_wk += ring_w;
                                    const float *p = b_base_ptr + (int64_t)jp_wk * b_width + (d0 - kk - b_lo);
                                    if (act0) a0 = m5_combine<MAXPLUS>(a0, p[0]  + r);
                                    if (act1) a1 = m5_combine<MAXPLUS>(a1, p[32] + r);
                                }
                                for (; kk <= k_hi; kk++) {
                                    float r = use_smem ? s_right[kk - dmin_y] : ws.alpha_cur[y_adj + kk];
                                    if (!GPU_NOT_IMPOSSIBLE(r)) continue;
                                    int jp_wk = j_slot_w - kk; if (jp_wk < 0) jp_wk += ring_w;
                                    const float *row_p = b_base_ptr + (int64_t)jp_wk * b_width;
                                    int dl0 = d0 - kk; if (act0 && dl0 >= dmin_w && dl0 <= dmax_w) a0 = m5_combine<MAXPLUS>(a0, row_p[dl0 - b_lo] + r);
                                    int dl1 = d1 - kk; if (act1 && dl1 >= dmin_w && dl1 <= dmax_w) a1 = m5_combine<MAXPLUS>(a1, row_p[dl1 - b_lo] + r);
                                }
                            }
                            if (act0) { ws.alpha_cur[v_adj + d0] = a0; if (fold_root && d0 >= ws.dmin0 && d0 <= ws.dmax0) m5_atomic_max_float(&ws.root_ord[d0 - ws.dmin0], a0 + beginsc_v); }
                            if (act1) { ws.alpha_cur[v_adj + d1] = a1; if (fold_root && d1 >= ws.dmin0 && d1 <= ws.dmax0) m5_atomic_max_float(&ws.root_ord[d1 - ws.dmin0], a1 + beginsc_v); }
                        }
                    }
                    if (use_smem && (qb + 1 < b1)) __syncthreads();
                }
                __syncthreads();
#ifdef GPU_CLOCK_PROF_BUILD
                if (d_prof && tid == 0) p_bif += clock64() - ct2;
#endif
            } /* end level loop */

            /* ── 4. ROOT (v=0) + NULL3 gate + per-j outputs ── */
#ifdef GPU_CLOCK_PROF_BUILD
            unsigned long long cr0 = (d_prof && tid == 0) ? clock64() : 0ULL;
#endif
            {
                const float *tsc_0 = cm.tsc;
                int y0 = __ldg(&cm.cfirst[0]);
                int cn0 = __ldg(&cm.cnum[0]);
                int dx0 = m5_imin(ws.dmax0, jp_g);
                float local_max = GPU_IMPOSSIBLE;
#ifdef CALIB_RECORDS
                if (n3.cells != NULL && n3.cell_records) {
                    __shared__ float s_wmax_cal[32];
                    __shared__ float s_carry_cal;
                    if (tid == 0) s_carry_cal = GPU_IMPOSSIBLE;
                    __syncthreads();
                    for (int base = ws.dmin0; base <= dx0; base += BS) {
                        const int d = base + tid;
                        float sc = GPU_IMPOSSIBLE, c = GPU_IMPOSSIBLE;
                        if (d <= dx0) {
                            for (int yoff = 0; yoff < cn0; yoff++) {
                                int yc = y0 + yoff;
                                float cy = (d < __ldg(&cm.ly.a_lo[yc]) || d > __ldg(&cm.ly.a_hi[yc]))
                                    ? GPU_IMPOSSIBLE
                                    : ws.alpha_cur[__ldg(&cm.ly.a_off[yc]) - __ldg(&cm.ly.a_lo[yc]) + d];
                                sc = m5_combine<MAXPLUS>(sc, cy + __ldg(&tsc_0[yoff]));
                            }
                            if (cm.has_local_begins) sc = fmaxf(sc, m5_ord_to_float(ws.root_ord[d - ws.dmin0]));
                            c = sc;
                            if (ws.n3_act && GPU_NOT_IMPOSSIBLE(sc))
                                c = sc - m5_null3_correction(ws.n3_act + (jp_g % W1_max) * 4,
                                                             ws.n3_act + ((jp_g - d) % W1_max) * 4, d, n3);
                            if (d < 1) c = GPU_IMPOSSIBLE;
                            local_max = fmaxf(local_max, c);
                        }
                        float v = c;
                        for (int o = 1; o < 32; o <<= 1) {
                            float t = __shfl_up_sync(0xffffffffu, v, o);
                            if (lane >= o) v = fmaxf(v, t);
                        }
                        const float prev_lane = __shfl_up_sync(0xffffffffu, v, 1);
                        if (lane == 31) s_wmax_cal[warp_id] = v;
                        __syncthreads();
                        float excl = s_carry_cal;
                        for (int w = 0; w < warp_id; w++) excl = fmaxf(excl, s_wmax_cal[w]);
                        if (lane > 0) excl = fmaxf(excl, prev_lane);
                        if (d <= dx0 && GPU_NOT_IMPOSSIBLE(c) && c > excl - n3.cell_margin && sc >= n3.cell_cut) {
                            int cslot = atomicAdd(n3.cell_count, 1);
                            if (cslot < n3.cell_room) {
                                int *cell = n3.cells + 4 * (int64_t)cslot;
                                cell[0] = n3.cell_win_base + ws.win;
                                cell[1] = (int)(j - ws.i0);
                                cell[2] = d;
                                cell[3] = __float_as_int(sc);
                            }
                        }
                        __syncthreads();
                        if (tid == 0) {
                            float t = s_carry_cal;
                            for (int w = 0; w < NWARPS; w++) t = fmaxf(t, s_wmax_cal[w]);
                            s_carry_cal = t;
                        }
                        __syncthreads();
                    }
                } else
#endif
                for (int d = ws.dmin0 + tid; d <= dx0; d += BS) {
                    float sc = GPU_IMPOSSIBLE;
                    for (int yoff = 0; yoff < cn0; yoff++) {
                        int yc = y0 + yoff;
                        float cy = (d < __ldg(&cm.ly.a_lo[yc]) || d > __ldg(&cm.ly.a_hi[yc]))
                            ? GPU_IMPOSSIBLE
                            : ws.alpha_cur[__ldg(&cm.ly.a_off[yc]) - __ldg(&cm.ly.a_lo[yc]) + d];
                        sc = m5_combine<MAXPLUS>(sc, cy + __ldg(&tsc_0[yoff]));
                    }
                    if (cm.has_local_begins) sc = fmaxf(sc, m5_ord_to_float(ws.root_ord[d - ws.dmin0]));
                    float gate = sc;
                    if (ws.n3_act && sc >= n3.min_raw)
                        gate = sc - m5_null3_correction(ws.n3_act + (jp_g % W1_max) * 4,
                                                        ws.n3_act + ((jp_g - d) % W1_max) * 4, d, n3);
                    local_max = fmaxf(local_max, gate);
                    if (d_dmin_j != NULL && gate >= dmin_cut) atomicMin(&ws.dmin_j_cur, d);
#ifdef CALIB_RECORDS
                    if (n3.cells != NULL && sc >= n3.cell_cut) {
                        int cslot = atomicAdd(n3.cell_count, 1);
                        if (cslot < n3.cell_room) {
                            int *cell = n3.cells + 4 * (int64_t)cslot;
                            cell[0] = n3.cell_win_base + ws.win;
                            cell[1] = (int)(j - ws.i0);
                            cell[2] = d;
                            cell[3] = __float_as_int(sc);
                        }
                    }
#endif
                }
                for (int off = 16; off > 0; off >>= 1)
                    local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
                if (lane == 0) s_warp_max[warp_id] = local_max;
                __syncthreads();
                if (tid == 0) {
                    float bmax = GPU_IMPOSSIBLE;
                    #pragma unroll
                    for (int w = 0; w < NWARPS; w++) bmax = fmaxf(bmax, s_warp_max[w]);
                    vsc_root = fmaxf(vsc_root, bmax);
                    int jp0 = j - ws.i0;
                    if (d_bestsc_j != NULL && jp0 < perj_stride)
                        d_bestsc_j[(int64_t)ws.win * perj_stride + jp0] = bmax;
                    if (d_dmin_j != NULL && jp0 < perj_stride) {
                        d_dmin_j[(int64_t)ws.win * perj_stride + jp0] = ws.dmin_j_cur;
                        ws.dmin_j_cur = 0x7fffffff;
                    }
                }
                __syncthreads();
            }
#ifdef GPU_CLOCK_PROF_BUILD
            if (d_prof && tid == 0) p_root += clock64() - cr0;
#endif
        } /* end j loop */

        if (tid == 0) d_vsc_root[ws.win] = vsc_root;
        if (!d_next_win) break;
        __syncthreads();
    }

#ifdef GPU_CLOCK_PROF_BUILD
    if (d_prof && tid == 0) {
        atomicAdd(&d_prof[0], p_init);
        atomicAdd(&d_prof[1], p_simple);
        atomicAdd(&d_prof[2], p_il);
        atomicAdd(&d_prof[3], p_bif);
        atomicAdd(&d_prof[4], p_root);
    }
#endif
}

#define M5_KERNEL_PARAMS \
    const __grid_constant__ M5CMDesc cm, \
    const uint8_t *__restrict__ d_dsq_batch, \
    const int64_t *__restrict__ d_dsq_offset, \
    const int64_t *__restrict__ d_win_i0, \
    const int64_t *__restrict__ d_win_j0, \
    int n_windows, \
    float *d_alpha, float *d_alpha_begl, \
    float *d_vsc_root, float *d_bestsc_j, int perj_stride, \
    int use_il_zero_emissions, float dmin_cut, int *d_dmin_j, \
    GPU_Null3 n3, int *d_next_win, unsigned long long *d_prof

#define M5_KERNEL_ARGS \
    cm, d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0, n_windows, \
    d_alpha, d_alpha_begl, d_vsc_root, d_bestsc_j, perj_stride, \
    use_il_zero_emissions, dmin_cut, d_dmin_j, n3, d_next_win, d_prof

/* Zero-spill launch bounds: CYK 128 targets <=64 regs (8 blk/SM = 1,056 resident!),
 * Inside 128 targets <=80 regs (6 blk/SM = 792 resident), Inside 256/512 keep 0 spills. */
__global__ void __launch_bounds__(128, 8) m5_cyk_kernel_128(M5_KERNEL_PARAMS) {
    m5_dp_scan_body<true, 128>(M5_KERNEL_ARGS);
}
__global__ void __launch_bounds__(256, 4) m5_cyk_kernel_256(M5_KERNEL_PARAMS) {
    m5_dp_scan_body<true, 256>(M5_KERNEL_ARGS);
}
__global__ void __launch_bounds__(512, 2) m5_cyk_kernel_512(M5_KERNEL_PARAMS) {
    m5_dp_scan_body<true, 512>(M5_KERNEL_ARGS);
}
__global__ void __launch_bounds__(128, 6) m5_inside_kernel_128(M5_KERNEL_PARAMS) {
    m5_dp_scan_body<false, 128>(M5_KERNEL_ARGS);
}
__global__ void __launch_bounds__(256, 3) m5_inside_kernel_256(M5_KERNEL_PARAMS) {
    m5_dp_scan_body<false, 256>(M5_KERNEL_ARGS);
}
__global__ void __launch_bounds__(512, 1) m5_inside_kernel_512(M5_KERNEL_PARAMS) {
    m5_dp_scan_body<false, 512>(M5_KERNEL_ARGS);
}

static M5CMDesc make_m5_desc(const GPU_CM_Device *dev) {
    M5CMDesc cm = {};
    cm.M = dev->M;
    cm.W = dev->W;
    cm.abc_Kp = dev->abc_Kp;
    cm.el_selfsc = dev->el_selfsc;
    cm.has_local_begins = dev->has_local_begins;
    cm.n_begl = dev->n_begl;
    cm.sttype = dev->d_sttype;
    cm.stid = dev->d_stid;
    cm.cfirst = dev->d_cfirst;
    cm.cnum = dev->d_cnum;
    cm.emitmode = dev->d_emitmode;
    cm.sd = dev->d_sd;
    cm.sdr = dev->d_sdr;
    cm.tsc = dev->d_tsc;
    cm.oesc = dev->d_oesc;
    cm.oesc_offset = dev->d_oesc_offset;
    cm.beginsc = dev->d_beginsc;
    cm.endsc = dev->d_endsc;
    cm.begl_map = dev->d_begl_map;
    cm.dmin1 = dev->d_dmin1;
    cm.dmax1 = dev->d_dmax1;
    cm.begl_lo = dev->d_begl_lo;
    cm.begl_width = dev->d_begl_width;
    cm.ly = dev->full_layout;
    cm.sched.n_levels = dev->sched_n_levels;
    cm.sched.lvl_ftask_begin = dev->d_m5_lvl_ftask_begin;
    cm.sched.fused_tasks = dev->d_m5_fused_tasks;
    cm.sched.lvl_il_begin = dev->d_lvl_il_begin;
    cm.sched.il_state = dev->d_il_state;
    cm.sched.lvl_bif_begin = dev->d_lvl_bif_begin;
    cm.sched.bif_state = dev->d_bif_state;
    cm.sched.lvl_min_d = dev->d_lvl_min_d;
    cm.sched.max_bif_y_len = dev->sched_max_bif_y_len <= 4096 ? dev->sched_max_bif_y_len : 0;
    return cm;
}

static size_t m5_smem_bytes(const GPU_CM_Device *dev) {
    int y = (dev->sched_max_bif_y_len > 0 && dev->sched_max_bif_y_len <= 4096) ? dev->sched_max_bif_y_len : 0;
    int r = (dev->has_local_begins && dev->W + 1 <= 4096) ? (dev->W + 1) : 0;
    return (size_t)(y + r) * sizeof(float);
}

static void m5_configure_carveout_once(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    const void *ks[6] = {
        (const void *)m5_cyk_kernel_128, (const void *)m5_cyk_kernel_256, (const void *)m5_cyk_kernel_512,
        (const void *)m5_inside_kernel_128, (const void *)m5_inside_kernel_256, (const void *)m5_inside_kernel_512
    };
    for (int i = 0; i < 6; i++) {
        cudaFuncSetAttribute(ks[i], cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
}

extern "C" int gpu_m5_enabled(void) {
    const char *e = getenv("GPU_DISABLE_M5");
    return (!e || strcmp(e, "1") != 0);
}

extern "C" int gpu_m5_resident_blocks(const GPU_CM_Device *dev, int is_cyk, int bs) {
    m5_configure_carveout_once();
    int dev_id = 0, per_sm = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev_id) != cudaSuccess || cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess)
        return 0;
    const void *k = NULL;
    if (is_cyk) {
        if (bs >= 512) k = (const void *)m5_cyk_kernel_512;
        else if (bs >= 256) k = (const void *)m5_cyk_kernel_256;
        else k = (const void *)m5_cyk_kernel_128;
    } else {
        if (bs >= 512) k = (const void *)m5_inside_kernel_512;
        else if (bs >= 256) k = (const void *)m5_inside_kernel_256;
        else k = (const void *)m5_inside_kernel_128;
    }
    size_t smem = dev ? m5_smem_bytes(dev) : 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, bs, smem) != cudaSuccess)
        return 0;
    return per_sm * prop.multiProcessorCount;
}

extern "C" cudaError_t gpu_m5_launch(
    const GPU_CM_Device *dev, int is_cyk, int grid, int bs,
    const uint8_t *d_dsq_batch, const int64_t *d_dsq_offset,
    const int64_t *d_win_i0, const int64_t *d_win_j0, int n_windows,
    float *d_alpha, float *d_alpha_begl,
    float *d_vsc_root, float *d_bestsc_j, int perj_stride,
    int use_il_zero_emissions, float dmin_cut, int *d_dmin_j,
    GPU_Null3 n3, int *d_next_win, unsigned long long *d_prof,
    float *out_kernel_ms)
{
    m5_configure_carveout_once();
    M5CMDesc cm = make_m5_desc(dev);
    size_t smem = m5_smem_bytes(dev);
    cudaEvent_t ev0 = NULL, ev1 = NULL;
    if (out_kernel_ms) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0);
    }
    if (is_cyk) {
        if (bs >= 512)
            m5_cyk_kernel_512<<<grid, 512, smem>>>(M5_KERNEL_ARGS);
        else if (bs >= 256)
            m5_cyk_kernel_256<<<grid, 256, smem>>>(M5_KERNEL_ARGS);
        else
            m5_cyk_kernel_128<<<grid, 128, smem>>>(M5_KERNEL_ARGS);
    } else {
        if (bs >= 512)
            m5_inside_kernel_512<<<grid, 512, smem>>>(M5_KERNEL_ARGS);
        else if (bs >= 256)
            m5_inside_kernel_256<<<grid, 256, smem>>>(M5_KERNEL_ARGS);
        else
            m5_inside_kernel_128<<<grid, 128, smem>>>(M5_KERNEL_ARGS);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (out_kernel_ms) {
        cudaEventRecord(ev1);
        err = cudaEventSynchronize(ev1);
        if (err == cudaSuccess) cudaEventElapsedTime(out_kernel_ms, ev0, ev1);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    } else {
        err = cudaDeviceSynchronize();
    }
    return err;
}
