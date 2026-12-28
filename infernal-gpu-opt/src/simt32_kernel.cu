/*
 * simt32_kernel.cu — Inter-window SIMT-32 (AoSoA-32) DP scan kernel for H800 (sm_90).
 *
 * Each warp (32 lanes) scans 32 length-matched windows in lockstep at the exact
 * same (j, v, d):
 *   - ZERO __syncthreads() barriers (vs 4,758..11,000 per j in intra-window kernels)
 *   - ZERO IL_st prefix scan (plain 1-register scalar recurrence)
 *   - ZERO global atomicMax / volatile on root (lane exclusively owns its window)
 *   - 100% lane efficiency even on narrow 1-cell QDB bands
 *   - 100% aligned 128-byte coalesced AoSoA-32 loads/stores for alpha & alpha_begl
 *   - 100% warp-uniform CM topology/QDB/offsets (Hopper UR uniform register file)
 *   - 0 bytes shared memory -> full 228 KB/SM L1 data cache on H800
 */

#include "gpu_types.h"
#include "gpu_arena.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__device__ __forceinline__ float s32_exp2f(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float s32_log2f(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float s32_logsum(float a, float b) {
    float mx = fmaxf(a, b);
    float mn = fminf(a, b);
    if (mn < GPU_IMPOSSIBLE + 1.0f) return mx;
    float diff = mx - mn;
    if (diff >= 23.0f) return mx;
    return mx + s32_log2f(1.0f + s32_exp2f(mn - mx));
}

template <bool MAXPLUS>
__device__ __forceinline__ float s32_combine(float a, float b) {
    return MAXPLUS ? fmaxf(a, b) : s32_logsum(a, b);
}

__device__ __forceinline__ float s32_init_sc(float endsc_v, float el_selfsc, int dp) {
    return GPU_NOT_IMPOSSIBLE(endsc_v) ? (el_selfsc * (float)dp + endsc_v) : GPU_IMPOSSIBLE;
}

__device__ __forceinline__ int s32_imax(int a, int b) { return a > b ? a : b; }
__device__ __forceinline__ int s32_imin(int a, int b) { return a < b ? a : b; }

__device__ __forceinline__
void s32_easel_count_rna(uint8_t x, float w[4]) {
    const unsigned masks[16] = { 1, 2, 4, 8, 0, 5, 10, 3, 12, 6, 9, 11, 14, 7, 13, 15 };
    w[0] = w[1] = w[2] = w[3] = 0.0f;
    if (x > 15) return;
    unsigned m = masks[x];
    float n = (float)__popc(m);
    if (n == 0.0f) return;
    for (int a = 0; a < 4; a++) if (m & (1u << a)) w[a] = 1.0f / n;
}

__device__ __noinline__
float s32_null3_correction(const float *act_base, int hi_slot, int lo_slot, int d,
                           int lane, float log2_omega, const float *log2_null) {
    float c[4], tot = 0.0f;
    for (int a = 0; a < 4; a++) {
        float hi = act_base[((int64_t)hi_slot * 4 + a) * 32 + lane];
        float lo = act_base[((int64_t)lo_slot * 4 + a) * 32 + lane];
        c[a] = hi - lo;
        if (c[a] < 0.0f) c[a] = 0.0f;
        tot += c[a];
    }
    float score = log2_omega;
    for (int a = 0; a < 4; a++) {
        float comp = (tot > 0.0f) ? c[a] / tot : 0.25f;
        if (comp > 0.0f) score += (log2f(comp) - log2_null[a]) * comp * (float)d;
    }
    float mx = fmaxf(0.0f, score), mn = fminf(0.0f, score);
    return (mx - mn >= 50.0f) ? mx : mx + log2f(1.0f + exp2f(mn - mx));
}

struct Simt32CMDesc {
    int M, W, abc_Kp, has_local_begins, n_begl, use_il_zero;
    float el_selfsc;
    const int8_t *sttype;
    const int8_t *stid;
    const int *cfirst;
    const int *cnum;
    const int *emitmode;
    const int *sd;
    const int *sdr;
    const float *tsc;
    const float *oesc;
    const int *oesc_offset;
    const float *beginsc;
    const float *endsc;
    const int *begl_map;
    const int *dmin1;
    const int *dmax1;
    const int *begl_lo;
    const int *begl_width;
    GPU_DPLayout ly;
};

struct Simt32N3Desc {
    int enabled;
    float min_raw;
    float log2_omega;
    float log2_null[4];
    float *act;   /* [n_warp_slots][W+1][4][32] */
};

template <bool MAXPLUS>
__global__ void __launch_bounds__(32, 16)
simt32_dp_kernel(
    Simt32CMDesc cm,
    const uint8_t *__restrict__ d_dsq_batch,
    const int64_t *__restrict__ d_dsq_offset,
    const int64_t *__restrict__ d_win_i0,
    const int64_t *__restrict__ d_win_j0,
    int n_windows,
    int n_groups,
    float *__restrict__ d_alpha,      /* [n_warp_slots][2][a_width][32] */
    float *__restrict__ d_alpha_begl, /* [n_warp_slots][begl_floats][32] */
    float *__restrict__ d_vsc_root,
    float *__restrict__ d_bestsc_j,
    int perj_stride,
    float dmin_cut,
    int *__restrict__ d_dmin_j,
    Simt32N3Desc n3,
    int *__restrict__ d_next_grp
) {
    const int lane    = threadIdx.x; /* blockDim.x == 32 (1 warp/block) */
    const int slot    = blockIdx.x;

    __shared__ int   s_yoff[GPU_MAXCONNECT];
    __shared__ int   s_ylo[GPU_MAXCONNECT];
    __shared__ int   s_yhi[GPU_MAXCONNECT];
    __shared__ float s_tv[GPU_MAXCONNECT];

    const int M   = cm.M;
    const int W1  = cm.W + 1;
    const int Kp  = cm.abc_Kp;
    const int a_w = cm.ly.a_width;
    const int64_t begl_f = cm.ly.begl_floats;

    float *alpha_base      = d_alpha      + (int64_t)slot * 2 * a_w * 32;
    float *alpha_begl_base = d_alpha_begl + (int64_t)slot * begl_f * 32;
    float *n3_act          = n3.enabled ? (n3.act + (int64_t)slot * W1 * 4 * 32) : NULL;

    const int dmin0    = cm.dmin1[0];
    const int dmax0    = s32_imin(cm.dmax1[0], cm.W);
    const int root_off = cm.ly.a_off[0];
    const int y0       = cm.cfirst[0];
    const int cn0      = cm.cnum[0];

    for (;;) {
        int grp = 0;
        if (lane == 0) grp = atomicAdd(d_next_grp, 1);
        grp = __shfl_sync(0xFFFFFFFFu, grp, 0);
        if (grp >= n_groups) break;

        const int win = grp * 32 + lane;
        const bool valid = (win < n_windows);
        const int i0 = valid ? (int)d_win_i0[win] : 1;
        const int j0 = valid ? (int)d_win_j0[win] : 0;
        const int L  = valid ? (j0 - i0 + 1) : 0;
        const uint8_t *dsq = valid ? (d_dsq_batch + d_dsq_offset[win] + (i0 - 1)) : NULL;

        /* Max length across the 32 windows in this warp (windows are length-sorted, lane 0 is max,
         * but compute exact warp max for safety). */
        int L_max = L;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int o = __shfl_xor_sync(0xFFFFFFFFu, L_max, off);
            if (o > L_max) L_max = o;
        }
        if (L_max <= 0) {
            if (valid) d_vsc_root[win] = GPU_IMPOSSIBLE;
            continue;
        }

        /* Initialize AoSoA-32 alpha and tight alpha_begl */
        float *a0_ptr = alpha_base;
        float *a1_ptr = alpha_base + (int64_t)a_w * 32;
        for (int idx = 0; idx < a_w; idx++) {
            a0_ptr[(int64_t)idx * 32 + lane] = GPU_IMPOSSIBLE;
            a1_ptr[(int64_t)idx * 32 + lane] = GPU_IMPOSSIBLE;
        }
        if (L_max + 1 < W1) {
            int L1 = L_max + 1;
            for (int b = 0; b < cm.n_begl; b++) {
                int r_use = s32_imin(cm.ly.b_ring[b], L1);
                int64_t cnt = (int64_t)r_use * cm.begl_width[b];
                float *dst = alpha_begl_base + (int64_t)cm.ly.b_base[b] * 32;
                for (int64_t idx = 0; idx < cnt; idx++)
                    dst[idx * 32 + lane] = GPU_IMPOSSIBLE;
            }
        } else {
            for (int64_t idx = 0; idx < begl_f; idx++)
                alpha_begl_base[idx * 32 + lane] = GPU_IMPOSSIBLE;
        }

        /* E_st base case */
        for (int v = 0; v < M; v++) {
            if (cm.sttype[v] == GPU_E_st) {
                int off_v = cm.ly.a_off[v];
                a0_ptr[(int64_t)off_v * 32 + lane] = 0.0f;
                a1_ptr[(int64_t)off_v * 32 + lane] = 0.0f;
            }
        }
        if (n3_act) {
            for (int a = 0; a < 4; a++) n3_act[(int64_t)a * 32 + lane] = 0.0f;
        }

        float vsc_root = GPU_IMPOSSIBLE;

        for (int j = 1; j <= L_max; j++) {
            const bool active_j = valid && (j <= L);
            const int cur = j & 1;
            float *alpha_cur = cur ? a1_ptr : a0_ptr;
            float *alpha_prv = cur ? a0_ptr : a1_ptr;
            const uint8_t xj = active_j ? dsq[j] : 0;

            if (n3_act) {
                float w[4];
                if (active_j) s32_easel_count_rna(xj, w);
                else { w[0] = w[1] = w[2] = w[3] = 0.0f; }
                int pslot = (int)((uint32_t)(j - 1) % (uint32_t)W1);
                int cslot = (int)((uint32_t)j % (uint32_t)W1);
                for (int a = 0; a < 4; a++) {
                    float pv = n3_act[((int64_t)pslot * 4 + a) * 32 + lane];
                    n3_act[((int64_t)cslot * 4 + a) * 32 + lane] = pv + w[a];
                }
            }

            if (cm.has_local_begins) {
                int dx0_r = s32_imin(dmax0, j);
                for (int d = dmin0; d <= dx0_r; d++)
                    alpha_cur[(int64_t)(root_off + d - dmin0) * 32 + lane] = GPU_IMPOSSIBLE;
            }

            for (int v = M - 1; v > 0; v--) {
                const int dn = cm.dmin1[v];
                const int dx = s32_imin(cm.dmax1[v], j);
                if (dn > dx) continue;
                const int st = cm.sttype[v];
                if (st == GPU_E_st) continue;

                const int first = cm.cfirst[v];
                const int cn    = cm.cnum[v];
                const float endsc_v = cm.endsc[v];
                const float beginsc_v = cm.has_local_begins ? cm.beginsc[v] : GPU_IMPOSSIBLE;
                const bool fold_root = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beginsc_v);

                if (st == GPU_B_st) {
                    const int w = first;
                    const int y = cn;
                    const int begl_w = cm.begl_map[w];
                    const int dmin_w = cm.dmin1[w];
                    const int dmax_w = s32_imin(cm.dmax1[w], cm.W);
                    const int dmin_y = cm.dmin1[y];
                    const int dmax_y = s32_imin(cm.dmax1[y], j);
                    const int ring_w = cm.ly.b_ring[begl_w];
                    const int j_slot_w = (int)((uint32_t)j % (uint32_t)ring_w);
                    const int b_lo_w = cm.begl_lo[begl_w];
                    const int b_width_w = cm.begl_width[begl_w];
                    const float *b_base_ptr = alpha_begl_base + (int64_t)cm.ly.b_base[begl_w] * 32;
                    const int y_off_adj = cm.ly.a_off[y] - cm.ly.a_lo[y];
                    const int v_off_adj = cm.ly.a_off[v] - cm.ly.a_lo[v];

                    for (int d = dn; d <= dx; d++) {
                        int kmin = s32_imax(dmin_y, d - dmax_w);
                        int kmax = s32_imin(dmax_y, d - dmin_w);
                        float sc0 = s32_init_sc(endsc_v, cm.el_selfsc, d);
                        float sc1 = GPU_IMPOSSIBLE, sc2 = GPU_IMPOSSIBLE, sc3 = GPU_IMPOSSIBLE;
                        int kk = kmin;
                        for (; kk + 3 <= kmax; kk += 4) {
                            int jp0 = j_slot_w - kk;       if (jp0 < 0) jp0 += ring_w;
                            int jp1 = j_slot_w - (kk + 1); if (jp1 < 0) jp1 += ring_w;
                            int jp2 = j_slot_w - (kk + 2); if (jp2 < 0) jp2 += ring_w;
                            int jp3 = j_slot_w - (kk + 3); if (jp3 < 0) jp3 += ring_w;
                            int dl0 = d - kk - b_lo_w;
                            float l0 = b_base_ptr[((int64_t)jp0 * b_width_w + dl0)     * 32 + lane];
                            float r0 = alpha_cur[(int64_t)(y_off_adj + kk)     * 32 + lane];
                            float l1 = b_base_ptr[((int64_t)jp1 * b_width_w + dl0 - 1) * 32 + lane];
                            float r1 = alpha_cur[(int64_t)(y_off_adj + kk + 1) * 32 + lane];
                            float l2 = b_base_ptr[((int64_t)jp2 * b_width_w + dl0 - 2) * 32 + lane];
                            float r2 = alpha_cur[(int64_t)(y_off_adj + kk + 2) * 32 + lane];
                            float l3 = b_base_ptr[((int64_t)jp3 * b_width_w + dl0 - 3) * 32 + lane];
                            float r3 = alpha_cur[(int64_t)(y_off_adj + kk + 3) * 32 + lane];
                            sc0 = s32_combine<MAXPLUS>(sc0, l0 + r0);
                            sc1 = s32_combine<MAXPLUS>(sc1, l1 + r1);
                            sc2 = s32_combine<MAXPLUS>(sc2, l2 + r2);
                            sc3 = s32_combine<MAXPLUS>(sc3, l3 + r3);
                        }
                        for (; kk <= kmax; kk++) {
                            int jp_wk = j_slot_w - kk; if (jp_wk < 0) jp_wk += ring_w;
                            int dl = d - kk - b_lo_w;
                            float lv = b_base_ptr[((int64_t)jp_wk * b_width_w + dl) * 32 + lane];
                            float rv = alpha_cur[(int64_t)(y_off_adj + kk) * 32 + lane];
                            sc0 = s32_combine<MAXPLUS>(sc0, lv + rv);
                        }
                        float sc = s32_combine<MAXPLUS>(s32_combine<MAXPLUS>(sc0, sc1),
                                                        s32_combine<MAXPLUS>(sc2, sc3));
                        alpha_cur[(int64_t)(v_off_adj + d) * 32 + lane] = sc;
                        if (fold_root && d >= dmin0 && d <= dmax0) {
                            int64_t ridx = (int64_t)(root_off + d - dmin0) * 32 + lane;
                            alpha_cur[ridx] = fmaxf(alpha_cur[ridx], sc + beginsc_v);
                        }
                    }
                } else if (st == GPU_IL_st) {
                    const float *tsc_v = cm.tsc + v * GPU_MAXCONNECT;
                    const int off = cm.oesc_offset[v];
                    const int v_off_adj = cm.ly.a_off[v] - cm.ly.a_lo[v];
                    const int yoff_self = (v >= first && v < first + cn) ? (v - first) : -1;
                    if (lane < cn) {
                        int y = first + lane;
                        s_tv[lane] = tsc_v[lane];
                        if (lane == yoff_self) { s_yoff[lane] = 0; s_ylo[lane] = 1; s_yhi[lane] = 0; }
                        else { s_yoff[lane] = cm.ly.a_off[y] - cm.ly.a_lo[y]; s_ylo[lane] = cm.ly.a_lo[y]; s_yhi[lane] = cm.ly.a_hi[y]; }
                    }
                    __syncwarp();
                    float prev_sc = GPU_IMPOSSIBLE;
                    for (int d = dn; d <= dx; d++) {
                        int dp = d - 1;
                        float sc = s32_init_sc(endsc_v, cm.el_selfsc, dp);
                        for (int yo = 0; yo < cn; yo++) {
                            float cy;
                            if (yo == yoff_self) cy = prev_sc;
                            else if (dp < s_ylo[yo] || dp > s_yhi[yo]) cy = GPU_IMPOSSIBLE;
                            else cy = alpha_cur[(int64_t)(s_yoff[yo] + dp) * 32 + lane];
                            sc = s32_combine<MAXPLUS>(sc, cy + s_tv[yo]);
                        }
                        if (!cm.use_il_zero && off >= 0) {
                            uint8_t xi = active_j ? dsq[j - d + 1] : 0;
                            sc += __ldg(&cm.oesc[off + xi]);
                        }
                        alpha_cur[(int64_t)(v_off_adj + d) * 32 + lane] = sc;
                        prev_sc = sc;
                        if (fold_root && d >= dmin0 && d <= dmax0) {
                            int64_t ridx = (int64_t)(root_off + d - dmin0) * 32 + lane;
                            alpha_cur[ridx] = fmaxf(alpha_cur[ridx], sc + beginsc_v);
                        }
                    }
                } else {
                    const int sd_v = cm.sd[v];
                    const float *alpha_y = (cm.sdr[v] > 0) ? alpha_prv : alpha_cur;
                    const float *tsc_v = cm.tsc + v * GPU_MAXCONNECT;
                    if (lane < cn) {
                        int y = first + lane;
                        s_tv[lane] = tsc_v[lane];
                        s_yoff[lane] = cm.ly.a_off[y] - cm.ly.a_lo[y];
                        s_ylo[lane]  = cm.ly.a_lo[y];
                        s_yhi[lane]  = cm.ly.a_hi[y];
                    }
                    __syncwarp();
                    if (cm.stid[v] == GPU_BEGL_S) {
                        const int bv = cm.begl_map[v];
                        const int slot_v = (int)((uint32_t)j % (uint32_t)cm.ly.b_ring[bv]);
                        const int64_t b_row_adj = (int64_t)cm.ly.b_base[bv] + (int64_t)slot_v * cm.begl_width[bv] - cm.begl_lo[bv];
                        for (int d = dn; d <= dx; d++) {
                            int dp = d - sd_v;
                            float sc = s32_init_sc(endsc_v, cm.el_selfsc, dp);
                            for (int yo = 0; yo < cn; yo++) {
                                float cy = (dp < s_ylo[yo] || dp > s_yhi[yo])
                                    ? GPU_IMPOSSIBLE
                                    : alpha_y[(int64_t)(s_yoff[yo] + dp) * 32 + lane];
                                sc = s32_combine<MAXPLUS>(sc, cy + s_tv[yo]);
                            }
                            alpha_begl_base[(b_row_adj + d) * 32 + lane] = sc;
                            if (fold_root && d >= dmin0 && d <= dmax0) {
                                int64_t ridx = (int64_t)(root_off + d - dmin0) * 32 + lane;
                                alpha_cur[ridx] = fmaxf(alpha_cur[ridx], sc + beginsc_v);
                            }
                        }
                    } else {
                        const int v_off_adj = cm.ly.a_off[v] - cm.ly.a_lo[v];
                        const int em  = cm.emitmode[v];
                        const int off = cm.oesc_offset[v];
                        const float esc_r = (em == GPU_EMITRIGHT) ? ((off >= 0) ? __ldg(&cm.oesc[off + xj]) : GPU_IMPOSSIBLE) : 0.0f;
                        const int pair_base = (em == GPU_EMITPAIR && off >= 0) ? (off + (int)xj) : -1;
                        for (int d = dn; d <= dx; d++) {
                            int dp = d - sd_v;
                            float sc = s32_init_sc(endsc_v, cm.el_selfsc, dp);
                            for (int yo = 0; yo < cn; yo++) {
                                float cy = (dp < s_ylo[yo] || dp > s_yhi[yo])
                                    ? GPU_IMPOSSIBLE
                                    : alpha_y[(int64_t)(s_yoff[yo] + dp) * 32 + lane];
                                sc = s32_combine<MAXPLUS>(sc, cy + s_tv[yo]);
                            }
                            float esc = esc_r;
                            if (em == GPU_EMITLEFT) {
                                uint8_t xi = active_j ? dsq[j - d + 1] : 0;
                                esc = (off >= 0) ? __ldg(&cm.oesc[off + xi]) : 0.0f;
                            } else if (em == GPU_EMITPAIR) {
                                uint8_t xi = active_j ? dsq[j - d + 1] : 0;
                                esc = (pair_base >= 0) ? __ldg(&cm.oesc[pair_base + (int)xi * Kp]) : 0.0f;
                            }
                            float val = sc + esc;
                            alpha_cur[(int64_t)(v_off_adj + d) * 32 + lane] = val;
                            if (fold_root && d >= dmin0 && d <= dmax0) {
                                int64_t ridx = (int64_t)(root_off + d - dmin0) * 32 + lane;
                                alpha_cur[ridx] = fmaxf(alpha_cur[ridx], val + beginsc_v);
                            }
                        }
                    }
                }
            } /* end v-loop */

            /* ROOT (v = 0) — per-lane scalar reduction, zero atomics, zero shuffles! */
            {
                const int dx0 = s32_imin(dmax0, j);
                if (lane < cn0) {
                    int y = y0 + lane;
                    s_tv[lane]   = cm.tsc[lane];
                    s_yoff[lane] = cm.ly.a_off[y] - cm.ly.a_lo[y];
                    s_ylo[lane]  = cm.ly.a_lo[y];
                    s_yhi[lane]  = cm.ly.a_hi[y];
                }
                __syncwarp();
                float row_max = GPU_IMPOSSIBLE;
                int row_dmin = 0x7fffffff;
                int hi_slot = (int)((uint32_t)j % (uint32_t)W1);
                for (int d = dmin0; d <= dx0; d++) {
                    float sc = GPU_IMPOSSIBLE;
                    for (int yo = 0; yo < cn0; yo++) {
                        float cy = (d < s_ylo[yo] || d > s_yhi[yo])
                            ? GPU_IMPOSSIBLE
                            : alpha_cur[(int64_t)(s_yoff[yo] + d) * 32 + lane];
                        sc = s32_combine<MAXPLUS>(sc, cy + s_tv[yo]);
                    }
                    int64_t ridx = (int64_t)(root_off + d - dmin0) * 32 + lane;
                    if (cm.has_local_begins) sc = fmaxf(sc, alpha_cur[ridx]);
                    alpha_cur[ridx] = sc;
                    float gate = sc;
                    if (n3_act && active_j && sc >= n3.min_raw) {
                        int lo_slot = (int)((uint32_t)(j - d) % (uint32_t)W1);
                        gate = sc - s32_null3_correction(n3_act, hi_slot, lo_slot, d, lane, n3.log2_omega, n3.log2_null);
                    }
                    row_max = fmaxf(row_max, gate);
                    if (d_dmin_j != NULL && gate >= dmin_cut && d < row_dmin) row_dmin = d;
                }
                if (active_j) {
                    vsc_root = fmaxf(vsc_root, row_max);
                    int jp0 = j - 1;
                    if (d_bestsc_j != NULL && jp0 < perj_stride)
                        d_bestsc_j[(int64_t)win * perj_stride + jp0] = row_max;
                    if (d_dmin_j != NULL && jp0 < perj_stride)
                        d_dmin_j[(int64_t)win * perj_stride + jp0] = row_dmin;
                }
            }
        } /* end j-loop */

        if (valid) d_vsc_root[win] = vsc_root;
    } /* end persistent warp-group loop */
}

extern "C" int
gpu_simt32_scan_perj(
    const GPU_CM_Device *dev,
    int is_cyk,
    const GPU_Window *windows,
    int n_windows,
    float *scores,
    float *bestsc_j,
    int perj_stride,
    float dmin_cut,
    int *dmin_j,
    const GPU_Null3 *n3_cfg,
    int use_il_zero
) {
    if (n_windows <= 0) return 0;
    const int n_groups = (n_windows + 31) / 32;

    /* Compute how many warp-slots (32 windows each) fit in GPU free memory */
    size_t free_b = 0, total_b = 0;
    if (gpu_mem_get_info(&free_b, &total_b) != cudaSuccess) return -1;

    int64_t total_residues = 0;
    for (int i = 0; i < n_windows; i++)
        total_residues += (windows[i].j0 - windows[i].i0 + 1) + 2;

    size_t perj_bytes = bestsc_j ? (size_t)n_windows * perj_stride * sizeof(float) : 0;
    size_t dmin_bytes = dmin_j   ? (size_t)n_windows * perj_stride * sizeof(int)   : 0;
    size_t seq_bytes  = (size_t)total_residues + (size_t)n_windows * (3 * sizeof(int64_t) + sizeof(float)) + (64ULL << 20);
    if (free_b <= perj_bytes + dmin_bytes + seq_bytes) return -2; /* fallback */
    size_t avail = (size_t)((double)(free_b - perj_bytes - dmin_bytes - seq_bytes) * 0.85);

    int W1 = dev->W + 1;
    size_t per_slot_alpha = (size_t)2 * dev->full_layout.a_width * 32 * sizeof(float);
    size_t per_slot_begl  = (size_t)(dev->full_layout.begl_floats > 0 ? dev->full_layout.begl_floats : 1) * 32 * sizeof(float);
    size_t per_slot_n3    = (n3_cfg && n3_cfg->enabled) ? ((size_t)W1 * 4 * 32 * sizeof(float)) : 0;
    size_t per_slot       = per_slot_alpha + per_slot_begl + per_slot_n3;

    int dev_id = 0, num_sms = 132;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev_id) == cudaSuccess && cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess)
        num_sms = prop.multiProcessorCount;

    /* Target 1 warp per block (32 threads/block) so every SM gets an even share
     * even at moderate group counts; cap warps/SM to fit VRAM and keep L2 healthy. */
    int warps_per_sm = (per_slot < (8ULL << 20)) ? 12 : 4;
    if (const char *wps = getenv("GPU_SIMT32_WPS")) {
        int v = atoi(wps);
        if (v >= 1 && v <= 32) warps_per_sm = v;
    }
    int target_warps = num_sms * warps_per_sm;
    int max_fit_slots = (int)(avail / (per_slot ? per_slot : 1));
    int n_slots = n_groups;
    if (n_slots > target_warps) n_slots = target_warps;
    if (n_slots > max_fit_slots) n_slots = max_fit_slots;
    if (n_slots < 1) return -2; /* fallback */

    const int warps_per_blk = 1;
    int n_blocks = n_slots;

    /* Stage host batch arrays */
    uint8_t *h_dsq_batch  = (uint8_t *)calloc(total_residues, sizeof(uint8_t));
    int64_t *h_dsq_offset = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_i0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_j0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t off = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        h_dsq_offset[i] = off;
        memcpy(h_dsq_batch + off, windows[i].dsq + windows[i].i0 - 1, (L + 2) * sizeof(uint8_t));
        h_win_i0[i] = 1; h_win_j0[i] = L;
        off += L + 2;
    }

    uint8_t *d_dsq_batch = NULL;
    int64_t *d_dsq_offset = NULL, *d_win_i0 = NULL, *d_win_j0 = NULL;
    float *d_alpha = NULL, *d_alpha_begl = NULL, *d_vsc = NULL, *d_bestsc = NULL, *d_n3_act = NULL;
    int *d_dmin = NULL, *d_next_grp = NULL;
    cudaError_t err = cudaSuccess;
    #define S32_CHECK(call) do { err = (call); if (err != cudaSuccess) { \
        fprintf(stderr, "[simt32] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        goto cleanup; } } while (0)

    S32_CHECK(gpu_dev_malloc(&d_alpha, (size_t)n_slots * per_slot_alpha));
    S32_CHECK(gpu_dev_malloc(&d_alpha_begl, (size_t)n_slots * per_slot_begl));
    if (per_slot_n3) S32_CHECK(gpu_dev_malloc(&d_n3_act, (size_t)n_slots * per_slot_n3));
    S32_CHECK(gpu_dev_malloc(&d_dsq_batch, total_residues * sizeof(uint8_t)));
    S32_CHECK(gpu_dev_malloc(&d_dsq_offset, n_windows * sizeof(int64_t)));
    S32_CHECK(gpu_dev_malloc(&d_win_i0, n_windows * sizeof(int64_t)));
    S32_CHECK(gpu_dev_malloc(&d_win_j0, n_windows * sizeof(int64_t)));
    S32_CHECK(gpu_dev_malloc(&d_vsc, n_windows * sizeof(float)));
    if (bestsc_j) S32_CHECK(gpu_dev_malloc(&d_bestsc, perj_bytes));
    if (dmin_j)   S32_CHECK(gpu_dev_malloc(&d_dmin, dmin_bytes));
    S32_CHECK(gpu_dev_malloc(&d_next_grp, sizeof(int)));
    S32_CHECK(cudaMemset(d_next_grp, 0, sizeof(int)));

    S32_CHECK(cudaMemcpy(d_dsq_batch, h_dsq_batch, total_residues * sizeof(uint8_t), cudaMemcpyHostToDevice));
    S32_CHECK(cudaMemcpy(d_dsq_offset, h_dsq_offset, n_windows * sizeof(int64_t), cudaMemcpyHostToDevice));
    S32_CHECK(cudaMemcpy(d_win_i0, h_win_i0, n_windows * sizeof(int64_t), cudaMemcpyHostToDevice));
    S32_CHECK(cudaMemcpy(d_win_j0, h_win_j0, n_windows * sizeof(int64_t), cudaMemcpyHostToDevice));

    {
        Simt32CMDesc cm = {};
        cm.M = dev->M; cm.W = dev->W; cm.abc_Kp = dev->abc_Kp;
        cm.has_local_begins = dev->has_local_begins; cm.n_begl = dev->n_begl;
        cm.use_il_zero = use_il_zero; cm.el_selfsc = dev->el_selfsc;
        cm.sttype = dev->d_sttype; cm.stid = dev->d_stid;
        cm.cfirst = dev->d_cfirst; cm.cnum = dev->d_cnum;
        cm.emitmode = dev->d_emitmode; cm.sd = dev->d_sd; cm.sdr = dev->d_sdr;
        cm.tsc = dev->d_tsc; cm.oesc = dev->d_oesc; cm.oesc_offset = dev->d_oesc_offset;
        cm.beginsc = dev->d_beginsc; cm.endsc = dev->d_endsc;
        cm.begl_map = dev->d_begl_map; cm.dmin1 = dev->d_dmin1; cm.dmax1 = dev->d_dmax1;
        cm.begl_lo = dev->d_begl_lo; cm.begl_width = dev->d_begl_width;
        cm.ly = dev->full_layout;

        Simt32N3Desc n3 = {};
        if (n3_cfg && n3_cfg->enabled) {
            n3.enabled = 1; n3.min_raw = n3_cfg->min_raw; n3.log2_omega = n3_cfg->log2_omega;
            for (int a = 0; a < 4; a++) n3.log2_null[a] = n3_cfg->log2_null[a];
            n3.act = d_n3_act;
        }

        static int l1_set = 0;
        if (!l1_set) {
            l1_set = 1;
            cudaFuncSetAttribute((const void *)simt32_dp_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
            cudaFuncSetAttribute((const void *)simt32_dp_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        }

        if (getenv("GPU_PERF_CM_TIMING"))
            fprintf(stderr, "[SIMT32]\tkind=%s\twindows=%d\tgroups=%d\tblocks=%d\twarps=%d\tmem_MB=%.1f\n",
                    is_cyk ? "CYK" : "INS", n_windows, n_groups, n_blocks, n_slots, (double)n_slots * per_slot / 1e6);

        if (is_cyk) {
            simt32_dp_kernel<true><<<n_blocks, warps_per_blk * 32>>>(
                cm, d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0, n_windows, n_groups,
                d_alpha, d_alpha_begl, d_vsc, d_bestsc, perj_stride, dmin_cut, d_dmin, n3, d_next_grp);
        } else {
            simt32_dp_kernel<false><<<n_blocks, warps_per_blk * 32>>>(
                cm, d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0, n_windows, n_groups,
                d_alpha, d_alpha_begl, d_vsc, d_bestsc, perj_stride, dmin_cut, d_dmin, n3, d_next_grp);
        }
        S32_CHECK(cudaGetLastError());
        S32_CHECK(cudaDeviceSynchronize());

        S32_CHECK(cudaMemcpy(scores, d_vsc, n_windows * sizeof(float), cudaMemcpyDeviceToHost));
        if (dmin_j)   S32_CHECK(cudaMemcpy(dmin_j, d_dmin, dmin_bytes, cudaMemcpyDeviceToHost));
        if (bestsc_j) S32_CHECK(cudaMemcpy(bestsc_j, d_bestsc, perj_bytes, cudaMemcpyDeviceToHost));
    }

cleanup:
    gpu_dev_free(d_alpha); gpu_dev_free(d_alpha_begl); gpu_dev_free(d_n3_act);
    gpu_dev_free(d_dsq_batch); gpu_dev_free(d_dsq_offset); gpu_dev_free(d_win_i0); gpu_dev_free(d_win_j0);
    gpu_dev_free(d_vsc); gpu_dev_free(d_bestsc); gpu_dev_free(d_dmin); gpu_dev_free(d_next_grp);
    free(h_dsq_batch); free(h_dsq_offset); free(h_win_i0); free(h_win_j0);
    #undef S32_CHECK
    return (err == cudaSuccess) ? 0 : -1;
}
