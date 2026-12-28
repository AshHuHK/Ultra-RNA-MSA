/*
 * m7_wavefront_kernel.cu — 2D (V, J) Wavefront SMEM Tiling + B_st Diagonal GEMM
 * for NVIDIA H800 (sm_90, 228 KiB SMEM/SM, 50 MiB L2).
 *
 * Key architectural breakthroughs (100% Tier-A bit-exact with A0):
 *   1. 2D (V, J) Wavefront SMEM Tiling:
 *      Partitions CM states [M-1..1] into contiguous Simple/IL V_tiles fitting
 *      100% inside H800 Shared Memory (100 KiB @ 2 blk/SM or 192 KiB @ 1 blk/SM)
 *      plus dedicated B_st tiles. Each V_tile sweeps J_tile (default 16)
 *      consecutive sequence positions j inside SMEM (cur+prv), slashing alpha
 *      HBM traffic by 11x-42x (SSU: 96.7% of states stay 100% in SMEM!).
 *   2. B_st Diagonal GEMM:
 *      Substitutes diagonal coordinates u = j - d, t = j - k across J_B = 8
 *      consecutive j steps:
 *        alpha[j, v, j-u] = combine_{t descending}(alpha_begl[t, w, t-u] + alpha[j, y, j-t])
 *      - Descending t => strictly ascending k = j - t for every j (100% bit-exact Inside!)
 *      - 8x alpha_begl HBM reuse (100% unit-stride coalesced loads & writes)
 *      - 8 independent register accumulators hide Hopper gpu_logsum SFU latency (8x ILP)
 *      - Right child s_right[8][y_len] broadcast from SMEM (0 bank conflicts).
 *   3. Zero-Warp-Idle Adaptive Dispatch inside each V_tile:
 *      - Node-level child-load fusion ({MP,MR,IR} at Level 0, {ML,D} at Level > 0).
 *      - Wide levels (ng > NWARPS, e.g. Level 0) dispatch 1 group/warp.
 *      - Narrow levels (ng <= NWARPS, linear stems) cooperate across ALL BS threads
 *        (eliminates M5's 50%-94% warp idle on 1-2 task levels!).
 *      - CYK IL uses block-wide scan when n_il < NWARPS, warp-private when n_il >= NWARPS.
 *      - Inside IL uses exact 128-thread virtual groups (matches A0 bs=128 bit-for-bit!).
 *   4. Exact A0 numerical parity:
 *      - Exact A0 gpu_logsum: mx + __log2f(1.0f + __expf((mn - mx) * 0.6931472f))
 *      - Exact no-FMA init_sc: __fadd_rn(__fmul_rn(el_selfsc, (float)dp), endsc)
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <vector>
#include "gpu_types.h"
#include "gpu_arena.h"

#define M7_CUDA_CHECK(call) do {                                          \
    cudaError_t err__ = (call);                                           \
    if (err__ != cudaSuccess) {                                           \
        fprintf(stderr, "[M7] CUDA error %s:%d: %s\n", __FILE__, __LINE__,\
                cudaGetErrorString(err__));                               \
        return -1;                                                        \
    }                                                                     \
} while (0)

struct M7Tile {
    int32_t v_lo;
    int32_t v_hi;
    int32_t is_bif;
    int32_t tile_row_w;
    int32_t snap_base;
    int32_t lvl_begin;
    int32_t lvl_end;
    int32_t min_d;         /* min dmin1[v] in tile; skip entire tile while jp_end < min_d! */
};

struct M7Group {
    int32_t v[3];
    int16_t dp_lo;
    int16_t dp_hi;
    int32_t cfirst_min;
    uint8_t cspan;
    uint8_t ns;
    uint8_t sdr;
    uint8_t is_begl;
};

/* Device view of one M7 plan (for a specific SMEM budget & J_tile). */
struct M7PlanDev {
    int j_tile;
    int smem_bytes;
    int n_tiles;
    int exp_width;
    int max_tile_row_w;
    int max_bif_y_len;
    long long begl_m7_floats;

    const M7Tile  *tiles;
    const int     *bnd_off;       /* [M], -1 if not exported */
    const int     *b_base_m7;     /* [n_begl] */
    const int     *b_ring_m7;     /* [n_begl] */

    const int     *lvl_grp_begin; /* [tot_levels + 1] */
    const M7Group *groups;
    const int     *lvl_il_begin;  /* [tot_levels + 1] */
    const int     *il_states;
    const int     *lvl_min_d;     /* [tot_levels] */
};

/* Host owner holding device allocations for both 100 KiB (2 blk/SM) and 192 KiB (1 blk/SM) plans. */
struct M7PlanSet {
    int valid;
    M7PlanDev p100;
    void *buf100_a, *buf100_b, *buf100_c, *buf100_d;
    M7PlanDev p192;
    void *buf192_a, *buf192_b, *buf192_c, *buf192_d;
};

struct M7CMDesc {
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
    M7PlanDev    plan;
};

/* ────────────── Device math helpers (exact A0 parity) ────────────── */

__device__ __forceinline__ float m7_logsum(float a, float b) {
    float mx = fmaxf(a, b);
    float mn = fminf(a, b);
    if (mn < GPU_IMPOSSIBLE + 1.0f) return mx;
    float diff = mx - mn;
    if (diff >= 23.0f) return mx;
    return mx + __log2f(1.0f + __expf((mn - mx) * 0.6931472f));
}

template <bool MAXPLUS>
__device__ __forceinline__ float m7_combine(float a, float b) {
    return MAXPLUS ? fmaxf(a, b) : m7_logsum(a, b);
}

__device__ __forceinline__ int m7_imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int m7_imax(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ float m7_init_sc(float endsc_v, float el_selfsc, int dp) {
    return GPU_NOT_IMPOSSIBLE(endsc_v)
        ? __fadd_rn(__fmul_rn(el_selfsc, (float)dp), endsc_v)
        : GPU_IMPOSSIBLE;
}

__device__ __forceinline__ void m7_atomic_max_float(float *addr, float val) {
    if (!GPU_NOT_IMPOSSIBLE(val)) return;
    if (!signbit(val)) atomicMax((int *)addr, __float_as_int(val));
    else               atomicMin((unsigned int *)addr, __float_as_uint(val));
}

__device__ __forceinline__ float m7_warp_sum_scan(float v) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

template <bool MAXPLUS>
__device__ __forceinline__ float m7_warp_combine_scan(float v) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v = m7_combine<MAXPLUS>(prev, v);
    }
    return v;
}

__device__ __forceinline__ void m7_easel_count_rna(uint8_t c, float w[4]) {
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

__device__ __noinline__ float m7_null3_correction(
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

struct M7WinState {
    float         *snap;
    float         *bnd;
    float         *root_jbuf;
    float         *begl;
    float         *n3_act;
    const uint8_t *dsq;
    int            win;
    int            i0;
    int            j0;
    int            dmin0;
    int            dmax0;
    int            root_w;
    int            dmin_j_cur;
};

/* Per-warp SMEM cache for M7 fused group execution (zero CTA barriers, zero reg pressure). */
struct M7WarpCache {
    int     yoff[GPU_MAXCONNECT];
    int     ylo[GPU_MAXCONNECT];
    int     yhi[GPU_MAXCONNECT];
    uint8_t ykind[GPU_MAXCONNECT]; /* 0=SMEM, 1=bnd_buf, 2=E_st */
    float   tv[3][GPU_MAXCONNECT];
    int     cstart[3];
    int     s_voff[3];             /* local SMEM offset - a_lo */
    int     b_voff[3];             /* bnd offset - a_lo, or -0x40000000 if not exported */
    int     dn[3];
    int     dx[3];
    int     sd[3];
    int     em[3];
    int     oesc_off[3];
    float   endsc[3];
    float   beginsc[3];
    float   esc_const[3];
};

__device__ __forceinline__ float m7_read_child(
    const M7WarpCache &wc, int c, int dp,
    const float *s_ay_row, const float *g_ay_row)
{
    uint8_t k = wc.ykind[c];
    if (k == 2) return (dp == 0) ? 0.0f : GPU_IMPOSSIBLE;
    if (dp < wc.ylo[c] || dp > wc.yhi[c]) return GPU_IMPOSSIBLE;
    return (k == 0) ? s_ay_row[wc.yoff[c] + dp] : g_ay_row[wc.yoff[c] + dp];
}

__device__ __forceinline__ void m7_store_member(
    const M7CMDesc &cm, const M7WinState &ws, const M7WarpCache &wc,
    int s, int dp, float sc_val, int j, int dsq_j_val,
    float *s_cur, float *bnd_cur, float *root_t)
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
        s_cur[wc.s_voff[s] + d] = val;
        if (wc.b_voff[s] > -0x20000000) bnd_cur[wc.b_voff[s] + d] = val;
        float beg = wc.beginsc[s];
        if (cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beg) && d >= ws.dmin0 && d <= ws.dmax0)
            m7_atomic_max_float(&root_t[d - ws.dmin0], val + beg);
    }
}

/* Load M7Group metadata into warp-private SMEM cache (Hopper ITS-safe __syncwarp). */
__device__ __forceinline__ void m7_load_group_wc(
    const M7CMDesc &cm, const M7Tile &tile, const M7Group &grp,
    int jp_g, int dsq_j_val, M7WarpCache &wc)
{
    int lane = threadIdx.x & 31;
    int cfirst_min = grp.cfirst_min;
    int cspan = (int)grp.cspan;
    int ns = (int)grp.ns;
    __syncwarp();
    if (lane < cspan) {
        int yc = cfirst_min + lane;
        if (__ldg(&cm.sttype[yc]) == GPU_E_st) {
            wc.ykind[lane] = 2;
            wc.ylo[lane] = 0; wc.yhi[lane] = 0; wc.yoff[lane] = 0;
        } else {
            int lo = __ldg(&cm.ly.a_lo[yc]);
            wc.ylo[lane] = lo;
            wc.yhi[lane] = __ldg(&cm.ly.a_hi[yc]);
            if (yc >= tile.v_lo && yc <= tile.v_hi) {
                wc.ykind[lane] = 0;
                wc.yoff[lane] = (__ldg(&cm.ly.a_off[yc]) - tile.snap_base) - lo;
            } else {
                wc.ykind[lane] = 1;
                wc.yoff[lane] = __ldg(&cm.plan.bnd_off[yc]) - lo;
            }
        }
    }
    if (lane < ns) {
        int vs = grp.v[lane];
        int cfs = __ldg(&cm.cfirst[vs]);
        int cns = __ldg(&cm.cnum[vs]);
        int cs = cfs - cfirst_min;
        wc.cstart[lane] = cs;
        const float *tsc_s = cm.tsc + vs * GPU_MAXCONNECT;
        for (int c = 0; c < cns; c++) wc.tv[lane][cs + c] = __ldg(&tsc_s[c]);
        int lo = __ldg(&cm.ly.a_lo[vs]);
        wc.s_voff[lane] = (__ldg(&cm.ly.a_off[vs]) - tile.snap_base) - lo;
        int bo = __ldg(&cm.plan.bnd_off[vs]);
        wc.b_voff[lane] = (bo >= 0) ? (bo - lo) : -0x40000000;
        wc.dn[lane] = __ldg(&cm.dmin1[vs]);
        wc.dx[lane] = m7_imin(__ldg(&cm.dmax1[vs]), jp_g);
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
}

template <bool MAXPLUS>
__device__ __forceinline__ void m7_exec_group_range(
    const M7CMDesc &cm, const M7WinState &ws, const M7WarpCache &wc,
    const M7Group &grp, int dp_start, int dp_end, int dp_stride,
    int j, int dsq_j_val,
    const float *s_ay_row, const float *g_ay_row,
    float *s_cur, float *bnd_cur, float *root_t)
{
    int cspan = (int)grp.cspan;
    int ns = (int)grp.ns;
    if (grp.is_begl) {
        int bv = __ldg(&cm.begl_map[grp.v[0]]);
        int ring_v = __ldg(&cm.plan.b_ring_m7[bv]);
        int slot_v = (int)((uint32_t)j % (uint32_t)ring_v);
        float *begl_adj = ws.begl + __ldg(&cm.plan.b_base_m7[bv])
                        + (int64_t)slot_v * __ldg(&cm.begl_width[bv]) - __ldg(&cm.begl_lo[bv]);
        int sd0 = wc.sd[0], dn0 = wc.dn[0], dx0 = wc.dx[0];
        float end0 = wc.endsc[0], beg0 = wc.beginsc[0];
        bool fold0 = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beg0);
        for (int dp = dp_start; dp <= dp_end; dp += dp_stride) {
            int d = dp + sd0;
            if (d < dn0 || d > dx0) continue;
            float sc = m7_init_sc(end0, cm.el_selfsc, dp);
            for (int c = 0; c < cspan; c++) {
                float cy = m7_read_child(wc, c, dp, s_ay_row, g_ay_row);
                sc = m7_combine<MAXPLUS>(sc, cy + wc.tv[0][c]);
            }
            begl_adj[d] = sc;
            if (wc.b_voff[0] > -0x20000000) bnd_cur[wc.b_voff[0] + d] = sc;
            if (fold0 && d >= ws.dmin0 && d <= ws.dmax0)
                m7_atomic_max_float(&root_t[d - ws.dmin0], sc + beg0);
        }
    } else if (ns == 1) {
        for (int dp = dp_start; dp <= dp_end; dp += dp_stride) {
            float sc0 = m7_init_sc(wc.endsc[0], cm.el_selfsc, dp);
            for (int c = 0; c < cspan; c++) {
                float cy = m7_read_child(wc, c, dp, s_ay_row, g_ay_row);
                sc0 = m7_combine<MAXPLUS>(sc0, cy + wc.tv[0][c]);
            }
            m7_store_member(cm, ws, wc, 0, dp, sc0, j, dsq_j_val, s_cur, bnd_cur, root_t);
        }
    } else if (ns == 2) {
        int cs0 = wc.cstart[0], cs1 = wc.cstart[1];
        for (int dp = dp_start; dp <= dp_end; dp += dp_stride) {
            float sc0 = m7_init_sc(wc.endsc[0], cm.el_selfsc, dp);
            float sc1 = m7_init_sc(wc.endsc[1], cm.el_selfsc, dp);
            for (int c = 0; c < cspan; c++) {
                float cy = m7_read_child(wc, c, dp, s_ay_row, g_ay_row);
                if (c >= cs0) sc0 = m7_combine<MAXPLUS>(sc0, cy + wc.tv[0][c]);
                if (c >= cs1) sc1 = m7_combine<MAXPLUS>(sc1, cy + wc.tv[1][c]);
            }
            m7_store_member(cm, ws, wc, 0, dp, sc0, j, dsq_j_val, s_cur, bnd_cur, root_t);
            m7_store_member(cm, ws, wc, 1, dp, sc1, j, dsq_j_val, s_cur, bnd_cur, root_t);
        }
    } else {
        int cs0 = wc.cstart[0], cs1 = wc.cstart[1], cs2 = wc.cstart[2];
        for (int dp = dp_start; dp <= dp_end; dp += dp_stride) {
            float sc0 = m7_init_sc(wc.endsc[0], cm.el_selfsc, dp);
            float sc1 = m7_init_sc(wc.endsc[1], cm.el_selfsc, dp);
            float sc2 = m7_init_sc(wc.endsc[2], cm.el_selfsc, dp);
            for (int c = 0; c < cspan; c++) {
                float cy = m7_read_child(wc, c, dp, s_ay_row, g_ay_row);
                if (c >= cs0) sc0 = m7_combine<MAXPLUS>(sc0, cy + wc.tv[0][c]);
                if (c >= cs1) sc1 = m7_combine<MAXPLUS>(sc1, cy + wc.tv[1][c]);
                if (c >= cs2) sc2 = m7_combine<MAXPLUS>(sc2, cy + wc.tv[2][c]);
            }
            m7_store_member(cm, ws, wc, 0, dp, sc0, j, dsq_j_val, s_cur, bnd_cur, root_t);
            m7_store_member(cm, ws, wc, 1, dp, sc1, j, dsq_j_val, s_cur, bnd_cur, root_t);
            m7_store_member(cm, ws, wc, 2, dp, sc2, j, dsq_j_val, s_cur, bnd_cur, root_t);
        }
    }
}

/* CYK IL runner: block-cooperative when n_il < NWARPS (fixes 75%-94% warp idle!),
 * warp-private when n_il >= NWARPS (zero barriers!). */
template <int BS>
__device__ __forceinline__ void m7_il_level_cyk(
    const M7CMDesc &cm, const M7WinState &ws, const M7Tile &tile,
    int il0, int il1, int j, int jp_g, int use_il_zero_emissions,
    float *s_cur, float *bnd_cur, float *root_t, M7WarpCache &wc)
{
    constexpr int NWARPS = BS / 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int ni = il1 - il0;
    if (ni <= 0) return;

    if (ni >= NWARPS) {
        for (int q = il0 + warp_id; q < il1; q += NWARPS) {
            int v = cm.plan.il_states[q];
            int dn = __ldg(&cm.dmin1[v]);
            int dx = m7_imin(__ldg(&cm.dmax1[v]), jp_g);
            if (dn > dx) continue;
            int first = __ldg(&cm.cfirst[v]);
            int cn = __ldg(&cm.cnum[v]);
            const float *tsc_v = cm.tsc + v * GPU_MAXCONNECT;
            float endsc_v = __ldg(&cm.endsc[v]);
            int oesc_off = __ldg(&cm.oesc_offset[v]);
            float beg_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
            bool fold = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beg_v);
            int yoff_self = -1;
            float t_self = GPU_IMPOSSIBLE;
            __syncwarp();
            if (lane < cn) {
                int yc = first + lane;
                wc.tv[0][lane] = __ldg(&tsc_v[lane]);
                if (__ldg(&cm.sttype[yc]) == GPU_E_st) {
                    wc.ykind[lane] = 2; wc.ylo[lane] = 0; wc.yhi[lane] = 0; wc.yoff[lane] = 0;
                } else {
                    int lo = __ldg(&cm.ly.a_lo[yc]);
                    wc.ylo[lane] = lo; wc.yhi[lane] = __ldg(&cm.ly.a_hi[yc]);
                    if (yc >= tile.v_lo && yc <= tile.v_hi) {
                        wc.ykind[lane] = 0;
                        wc.yoff[lane] = (__ldg(&cm.ly.a_off[yc]) - tile.snap_base) - lo;
                    } else {
                        wc.ykind[lane] = 1;
                        wc.yoff[lane] = __ldg(&cm.plan.bnd_off[yc]) - lo;
                    }
                }
            }
            __syncwarp();
            for (int c = 0; c < cn; c++) if (first + c == v) { yoff_self = c; t_self = wc.tv[0][c]; break; }
            int vlo = __ldg(&cm.ly.a_lo[v]);
            int s_voff = (__ldg(&cm.ly.a_off[v]) - tile.snap_base) - vlo;
            int b_off_raw = __ldg(&cm.plan.bnd_off[v]);
            int b_voff = (b_off_raw >= 0) ? (b_off_raw - vlo) : -0x40000000;
            int len = dx - dn + 1;
            if (yoff_self < 0 || !GPU_NOT_IMPOSSIBLE(t_self)) {
                for (int k = lane; k < len; k += 32) {
                    int d = dn + k, dp = d - 1;
                    float sc = m7_init_sc(endsc_v, cm.el_selfsc, dp);
                    for (int c = 0; c < cn; c++)
                        sc = fmaxf(sc, m7_read_child(wc, c, dp, s_cur, bnd_cur) + wc.tv[0][c]);
                    float esc = (oesc_off >= 0 && !use_il_zero_emissions) ? __ldg(&cm.oesc[oesc_off + ws.dsq[j - d + 1]]) : 0.0f;
                    float val = sc + esc;
                    s_cur[s_voff + d] = val;
                    if (b_voff > -0x20000000) bnd_cur[b_voff + d] = val;
                    if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                        m7_atomic_max_float(&root_t[d - ws.dmin0], val + beg_v);
                }
                continue;
            }
            float carry_ce = 0.0f, carry_pls = GPU_IMPOSSIBLE;
            for (int t_off = 0; t_off < len; t_off += 32) {
                int k = t_off + lane, d = dn + k;
                bool act = (k < len);
                float esc = 0.0f, gamma = GPU_IMPOSSIBLE;
                if (act) {
                    int dp = d - 1;
                    if (oesc_off >= 0 && !use_il_zero_emissions)
                        esc = __ldg(&cm.oesc[oesc_off + ws.dsq[j - d + 1]]);
                    float sc = m7_init_sc(endsc_v, cm.el_selfsc, dp);
                    for (int c = 0; c < cn; c++) {
                        if (c == yoff_self) continue;
                        sc = fmaxf(sc, m7_read_child(wc, c, dp, s_cur, bnd_cur) + wc.tv[0][c]);
                    }
                    gamma = sc + esc;
                }
                float ce = 0.0f;
                if (!use_il_zero_emissions) {
                    ce = carry_ce + m7_warp_sum_scan(act ? esc : 0.0f);
                    carry_ce = __shfl_sync(0xFFFFFFFFu, ce, 31);
                }
                float b = (float)k * t_self;
                float h = (act && GPU_NOT_IMPOSSIBLE(gamma)) ? (gamma - ce - b) : GPU_IMPOSSIBLE;
                float pls = fmaxf(carry_pls, m7_warp_combine_scan<true>(h));
                carry_pls = __shfl_sync(0xFFFFFFFFu, pls, 31);
                if (act) {
                    float val = GPU_NOT_IMPOSSIBLE(pls) ? (ce + b + pls) : GPU_IMPOSSIBLE;
                    s_cur[s_voff + d] = val;
                    if (b_voff > -0x20000000) bnd_cur[b_voff + d] = val;
                    if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                        m7_atomic_max_float(&root_t[d - ws.dmin0], val + beg_v);
                }
            }
        }
        return;
    }

    /* Block-cooperative CYK IL scan (all BS threads active -> 8x-16x faster on 1-IL levels!) */
    __shared__ float s_wt_sum[NWARPS];
    __shared__ float s_wt_max[NWARPS];
    __shared__ float s_c_ce;
    __shared__ float s_c_pls;
    for (int q = il0; q < il1; q++) {
        int v = cm.plan.il_states[q];
        int dn = __ldg(&cm.dmin1[v]);
        int dx = m7_imin(__ldg(&cm.dmax1[v]), jp_g);
        if (dn > dx) continue;
        int first = __ldg(&cm.cfirst[v]);
        int cn = __ldg(&cm.cnum[v]);
        const float *tsc_v = cm.tsc + v * GPU_MAXCONNECT;
        float endsc_v = __ldg(&cm.endsc[v]);
        int oesc_off = __ldg(&cm.oesc_offset[v]);
        float beg_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
        bool fold = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beg_v);
        int yoff_self = -1;
        float t_self = GPU_IMPOSSIBLE;
        __syncwarp();
        if (lane < cn) {
            int yc = first + lane;
            wc.tv[0][lane] = __ldg(&tsc_v[lane]);
            if (__ldg(&cm.sttype[yc]) == GPU_E_st) {
                wc.ykind[lane] = 2; wc.ylo[lane] = 0; wc.yhi[lane] = 0; wc.yoff[lane] = 0;
            } else {
                int lo = __ldg(&cm.ly.a_lo[yc]);
                wc.ylo[lane] = lo; wc.yhi[lane] = __ldg(&cm.ly.a_hi[yc]);
                if (yc >= tile.v_lo && yc <= tile.v_hi) {
                    wc.ykind[lane] = 0;
                    wc.yoff[lane] = (__ldg(&cm.ly.a_off[yc]) - tile.snap_base) - lo;
                } else {
                    wc.ykind[lane] = 1;
                    wc.yoff[lane] = __ldg(&cm.plan.bnd_off[yc]) - lo;
                }
            }
        }
        __syncwarp();
        for (int c = 0; c < cn; c++) if (first + c == v) { yoff_self = c; t_self = wc.tv[0][c]; break; }
        int vlo = __ldg(&cm.ly.a_lo[v]);
        int s_voff = (__ldg(&cm.ly.a_off[v]) - tile.snap_base) - vlo;
        int b_off_raw = __ldg(&cm.plan.bnd_off[v]);
        int b_voff = (b_off_raw >= 0) ? (b_off_raw - vlo) : -0x40000000;
        int len = dx - dn + 1;

        if (yoff_self < 0 || !GPU_NOT_IMPOSSIBLE(t_self)) {
            for (int k = tid; k < len; k += BS) {
                int d = dn + k, dp = d - 1;
                float sc = m7_init_sc(endsc_v, cm.el_selfsc, dp);
                for (int c = 0; c < cn; c++)
                    sc = fmaxf(sc, m7_read_child(wc, c, dp, s_cur, bnd_cur) + wc.tv[0][c]);
                float esc = (oesc_off >= 0 && !use_il_zero_emissions) ? __ldg(&cm.oesc[oesc_off + ws.dsq[j - d + 1]]) : 0.0f;
                float val = sc + esc;
                s_cur[s_voff + d] = val;
                if (b_voff > -0x20000000) bnd_cur[b_voff + d] = val;
                if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                    m7_atomic_max_float(&root_t[d - ws.dmin0], val + beg_v);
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
                    esc = __ldg(&cm.oesc[oesc_off + ws.dsq[j - d + 1]]);
                float sc = m7_init_sc(endsc_v, cm.el_selfsc, dp);
                for (int c = 0; c < cn; c++) {
                    if (c == yoff_self) continue;
                    sc = fmaxf(sc, m7_read_child(wc, c, dp, s_cur, bnd_cur) + wc.tv[0][c]);
                }
                gamma = sc + esc;
            }
            float ce = 0.0f;
            if (!use_il_zero_emissions) {
                float ws_s = m7_warp_sum_scan(act ? esc : 0.0f);
                if (lane == 31) s_wt_sum[warp_id] = ws_s;
                __syncthreads();
                if (warp_id == 0) {
                    float t = (lane < NWARPS) ? s_wt_sum[lane] : 0.0f;
                    t = m7_warp_sum_scan(t);
                    if (lane < NWARPS) s_wt_sum[lane] = t;
                }
                __syncthreads();
                if (warp_id > 0) ws_s += s_wt_sum[warp_id - 1];
                ce = s_c_ce + ws_s;
            }
            float b = __fmul_rn((float)k, t_self);
            float h = (act && GPU_NOT_IMPOSSIBLE(gamma)) ? __fsub_rn(__fsub_rn(gamma, ce), b) : GPU_IMPOSSIBLE;
            float wm = m7_warp_combine_scan<true>(h);
            if (lane == 31) s_wt_max[warp_id] = wm;
            __syncthreads();
            if (warp_id == 0) {
                float t = (lane < NWARPS) ? s_wt_max[lane] : GPU_IMPOSSIBLE;
                t = m7_warp_combine_scan<true>(t);
                if (lane < NWARPS) s_wt_max[lane] = t;
            }
            __syncthreads();
            if (warp_id > 0) wm = fmaxf(wm, s_wt_max[warp_id - 1]);
            float pls = fmaxf(s_c_pls, wm);
            if (act) {
                float val = GPU_NOT_IMPOSSIBLE(pls) ? __fadd_rn(__fadd_rn(ce, b), pls) : GPU_IMPOSSIBLE;
                s_cur[s_voff + d] = val;
                if (b_voff > -0x20000000) bnd_cur[b_voff + d] = val;
                if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                    m7_atomic_max_float(&root_t[d - ws.dmin0], val + beg_v);
            }
            __syncthreads(); /* WAR barrier: all warps finished reading s_c_ce/s_c_pls before tid==BS-1 writes! */
            if (tid == BS - 1) {
                if (!use_il_zero_emissions) s_c_ce = ce;
                s_c_pls = pls;
            }
            __syncthreads();
        }
    }
}

/* Exact 128-thread virtual-group IL for Inside (MAXPLUS=false): bit-exact with A0 bs=128. */
template <int BS>
__device__ __forceinline__ void m7_il_level_inside_128grp(
    const M7CMDesc &cm, const M7WinState &ws, const M7Tile &tile,
    int il0, int il1, int j, int jp_g, int use_il_zero_emissions,
    float *s_cur, float *bnd_cur, float *root_t, M7WarpCache &wc)
{
    constexpr int NGRP = BS / 128;
    __shared__ float s_tails_sum[NGRP][4];
    __shared__ float s_tails_lsum[NGRP][4];
    __shared__ float s_carry_ce[NGRP];
    __shared__ float s_carry_pls[NGRP];
    __shared__ int   s_grp_len[NGRP];

    int tid = threadIdx.x;
    int grp = tid >> 7;
    int ltid = tid & 127;
    int lwarp = ltid >> 5;
    int lane = ltid & 31;

    for (int q_base = il0; q_base < il1; q_base += NGRP) {
        int q = q_base + grp;
        bool grp_act = (q < il1);
        int v = grp_act ? cm.plan.il_states[q] : -1;
        int dn = grp_act ? __ldg(&cm.dmin1[v]) : 0;
        int dx = grp_act ? m7_imin(__ldg(&cm.dmax1[v]), jp_g) : -1;
        int len = (grp_act && dx >= dn) ? (dx - dn + 1) : 0;
        if (ltid == 0) {
            s_grp_len[grp] = len;
            s_carry_ce[grp] = 0.0f;
            s_carry_pls[grp] = GPU_IMPOSSIBLE;
        }
        __syncthreads();
        int max_len = 0;
        #pragma unroll
        for (int g = 0; g < NGRP; g++) max_len = m7_imax(max_len, s_grp_len[g]);
        if (max_len <= 0) continue;

        int first = 0, cn = 0, oesc_off = -1, yoff_self = -1, s_voff = 0, b_voff = -0x40000000;
        float endsc_v = GPU_IMPOSSIBLE, t_self = GPU_IMPOSSIBLE, beg_v = GPU_IMPOSSIBLE;
        bool fold = false;
        if (len > 0) {
            first = __ldg(&cm.cfirst[v]);
            cn = __ldg(&cm.cnum[v]);
            const float *tsc_v = cm.tsc + v * GPU_MAXCONNECT;
            endsc_v = __ldg(&cm.endsc[v]);
            oesc_off = __ldg(&cm.oesc_offset[v]);
            beg_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
            fold = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beg_v);
            int vlo = __ldg(&cm.ly.a_lo[v]);
            s_voff = (__ldg(&cm.ly.a_off[v]) - tile.snap_base) - vlo;
            int bo = __ldg(&cm.plan.bnd_off[v]);
            b_voff = (bo >= 0) ? (bo - vlo) : -0x40000000;
            __syncwarp();
            if (lane < cn) {
                int yc = first + lane;
                wc.tv[0][lane] = __ldg(&tsc_v[lane]);
                if (__ldg(&cm.sttype[yc]) == GPU_E_st) {
                    wc.ykind[lane] = 2; wc.ylo[lane] = 0; wc.yhi[lane] = 0; wc.yoff[lane] = 0;
                } else {
                    int lo = __ldg(&cm.ly.a_lo[yc]);
                    wc.ylo[lane] = lo; wc.yhi[lane] = __ldg(&cm.ly.a_hi[yc]);
                    if (yc >= tile.v_lo && yc <= tile.v_hi) {
                        wc.ykind[lane] = 0;
                        wc.yoff[lane] = (__ldg(&cm.ly.a_off[yc]) - tile.snap_base) - lo;
                    } else {
                        wc.ykind[lane] = 1;
                        wc.yoff[lane] = __ldg(&cm.plan.bnd_off[yc]) - lo;
                    }
                }
            }
            __syncwarp();
            for (int c = 0; c < cn; c++) if (first + c == v) { yoff_self = c; t_self = wc.tv[0][c]; break; }
        }
        bool has_self = (len > 0 && yoff_self >= 0 && GPU_NOT_IMPOSSIBLE(t_self));

        if (len > 0 && !has_self) {
            for (int k = ltid; k < len; k += 128) {
                int d = dn + k, dp = d - 1;
                float sc = m7_init_sc(endsc_v, cm.el_selfsc, dp);
                for (int c = 0; c < cn; c++)
                    sc = m7_logsum(sc, m7_read_child(wc, c, dp, s_cur, bnd_cur) + wc.tv[0][c]);
                float esc = (oesc_off >= 0 && !use_il_zero_emissions) ? __ldg(&cm.oesc[oesc_off + ws.dsq[j - d + 1]]) : 0.0f;
                float val = sc + esc;
                s_cur[s_voff + d] = val;
                if (b_voff > -0x20000000) bnd_cur[b_voff + d] = val;
                if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                    m7_atomic_max_float(&root_t[d - ws.dmin0], val + beg_v);
            }
        }

        for (int t_off = 0; t_off < max_len; t_off += 128) {
            int k = t_off + ltid, d = dn + k;
            bool act = (has_self && k < len);
            float esc = 0.0f, gamma = GPU_IMPOSSIBLE;
            if (act) {
                int dp = d - 1;
                if (oesc_off >= 0 && !use_il_zero_emissions)
                    esc = __ldg(&cm.oesc[oesc_off + ws.dsq[j - d + 1]]);
                float sc = m7_init_sc(endsc_v, cm.el_selfsc, dp);
                for (int c = 0; c < cn; c++) {
                    if (c == yoff_self) continue;
                    sc = m7_logsum(sc, m7_read_child(wc, c, dp, s_cur, bnd_cur) + wc.tv[0][c]);
                }
                gamma = sc + esc;
            }
            float ce_val = 0.0f;
            if (!use_il_zero_emissions) {
                float ws_scan = m7_warp_sum_scan(act ? esc : 0.0f);
                if (lane == 31) s_tails_sum[grp][lwarp] = ws_scan;
                __syncthreads();
                if (lwarp == 0) {
                    float t = (lane < 4) ? s_tails_sum[grp][lane] : 0.0f;
                    t = m7_warp_sum_scan(t);
                    if (lane < 4) s_tails_sum[grp][lane] = t;
                }
                __syncthreads();
                if (lwarp > 0) ws_scan += s_tails_sum[grp][lwarp - 1];
                ce_val = s_carry_ce[grp] + ws_scan;
            }
            float b = __fmul_rn((float)k, t_self);
            float h = (act && GPU_NOT_IMPOSSIBLE(gamma)) ? __fsub_rn(__fsub_rn(gamma, ce_val), b) : GPU_IMPOSSIBLE;
            float wl = m7_warp_combine_scan<false>(h);
            if (lane == 31) s_tails_lsum[grp][lwarp] = wl;
            __syncthreads();
            if (lwarp == 0) {
                float t = (lane < 4) ? s_tails_lsum[grp][lane] : GPU_IMPOSSIBLE;
                t = m7_warp_combine_scan<false>(t);
                if (lane < 4) s_tails_lsum[grp][lane] = t;
            }
            __syncthreads();
            if (lwarp > 0) wl = m7_logsum(wl, s_tails_lsum[grp][lwarp - 1]);
            float pls_val = m7_logsum(s_carry_pls[grp], wl);
            if (act) {
                float val = GPU_NOT_IMPOSSIBLE(pls_val) ? __fadd_rn(__fadd_rn(ce_val, b), pls_val) : GPU_IMPOSSIBLE;
                s_cur[s_voff + d] = val;
                if (b_voff > -0x20000000) bnd_cur[b_voff + d] = val;
                if (fold && d >= ws.dmin0 && d <= ws.dmax0)
                    m7_atomic_max_float(&root_t[d - ws.dmin0], val + beg_v);
            }
            if (t_off + 128 < max_len) {
                __syncthreads(); /* WAR barrier: all warps done reading s_carry before ltid==127 publishes! */
                if (ltid == 127 && has_self) {
                    if (!use_il_zero_emissions) s_carry_ce[grp] = ce_val;
                    s_carry_pls[grp] = pls_val;
                }
            }
            __syncthreads(); /* Required before next t_off OR next q_base resets s_grp_len/s_carry! */
        }
    }
}

template <bool MAXPLUS, int BS>
struct M7ILDispatch {
    static __device__ __forceinline__ void run(
        const M7CMDesc &cm, const M7WinState &ws, const M7Tile &tile,
        int il0, int il1, int j, int jp_g, int use_il_zero,
        float *s_cur, float *bnd_cur, float *root_t, M7WarpCache &wc)
    {
        m7_il_level_cyk<BS>(cm, ws, tile, il0, il1, j, jp_g, use_il_zero, s_cur, bnd_cur, root_t, wc);
    }
};

template <int BS>
struct M7ILDispatch<false, BS> {
    static __device__ __forceinline__ void run(
        const M7CMDesc &cm, const M7WinState &ws, const M7Tile &tile,
        int il0, int il1, int j, int jp_g, int use_il_zero,
        float *s_cur, float *bnd_cur, float *root_t, M7WarpCache &wc)
    {
        m7_il_level_inside_128grp<BS>(cm, ws, tile, il0, il1, j, jp_g, use_il_zero, s_cur, bnd_cur, root_t, wc);
    }
};

/* ────────────── B_st Diagonal GEMM (8x alpha_begl reuse + 8x SFU ILP) ────────────── */
template <bool MAXPLUS, int BS>
__device__ __forceinline__ void m7_bif_diagonal_gemm(
    const M7CMDesc &cm, const M7WinState &ws, int v,
    int j_start, int T, float *s_dyn)
{
    constexpr int NWARPS = BS / 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;

    int dn = __ldg(&cm.dmin1[v]);
    int dmax_v = m7_imin(__ldg(&cm.dmax1[v]), cm.W);
    int jp_end = (j_start + T - 1) - ws.i0 + 1;
    if (dn > m7_imin(dmax_v, jp_end)) return;

    int w = __ldg(&cm.cfirst[v]);
    int y = __ldg(&cm.cnum[v]);
    int begl_w = __ldg(&cm.begl_map[w]);
    int dmin_w = __ldg(&cm.dmin1[w]);
    int dmax_w = m7_imin(__ldg(&cm.dmax1[w]), cm.W);
    int dmin_y = __ldg(&cm.dmin1[y]);
    int dmax_y_lim = m7_imin(__ldg(&cm.dmax1[y]), cm.W);
    int ring_w = __ldg(&cm.plan.b_ring_m7[begl_w]);
    int b_lo = __ldg(&cm.begl_lo[begl_w]);
    int b_width = __ldg(&cm.begl_width[begl_w]);
    const float *b_base_ptr = ws.begl + __ldg(&cm.plan.b_base_m7[begl_w]);
    int y_bnd_adj = __ldg(&cm.plan.bnd_off[y]) - __ldg(&cm.ly.a_lo[y]);
    int v_bnd_raw = __ldg(&cm.plan.bnd_off[v]);
    int v_bnd_adj = (v_bnd_raw >= 0) ? (v_bnd_raw - __ldg(&cm.ly.a_lo[v])) : -0x40000000;
    float endsc_v = __ldg(&cm.endsc[v]);
    float beginsc_v = cm.has_local_begins ? __ldg(&cm.beginsc[v]) : GPU_IMPOSSIBLE;
    bool fold_root = cm.has_local_begins && GPU_NOT_IMPOSSIBLE(beginsc_v);
    int exp_w = cm.plan.exp_width;
    int max_y_span = dmax_y_lim - dmin_y + 1;
    if (max_y_span <= 0) max_y_span = 1;

    /* Determine J_B sub-batch size (8 if 8*y_span fits in dynamic SMEM, else 4 or 1) */
    int smem_floats = cm.plan.smem_bytes >> 2;
    int jb_cap = 8;
    if (8 * max_y_span > smem_floats) jb_cap = (4 * max_y_span <= smem_floats) ? 4 : 1;

    for (int b = 0; b < T; b += jb_cap) {
        int R = m7_imin(jb_cap, T - b);
        int jb = j_start + b;
        int dmax_y_max = m7_imin(dmax_y_lim, (jb + R - 1) - ws.i0 + 1);
        int y_len = (dmax_y_max >= dmin_y) ? (dmax_y_max - dmin_y + 1) : 0;

        /* Cooperatively stage R rows of right child y into dynamic SMEM */
        if (y_len > 0) {
            int tot_y = R * y_len;
            for (int idx = tid; idx < tot_y; idx += BS) {
                int r = idx / y_len;
                int ko = idx - r * y_len;
                int k = dmin_y + ko;
                int jp_r = (jb + r) - ws.i0 + 1;
                s_dyn[idx] = (k <= jp_r)
                    ? ws.bnd[(int64_t)(b + r + 1) * exp_w + y_bnd_adj + k]
                    : GPU_IMPOSSIBLE;
            }
        }
        __syncthreads();

        int u_hi = (jb + R - 1) - dn;
        int u_lo = m7_imax(ws.i0 - 1, jb - dmax_v);
        int dx_r_max[8];
        #pragma unroll
        for (int r = 0; r < 8; r++)
            dx_r_max[r] = m7_imin(dmax_v, (jb + r) - ws.i0 + 1);

        for (int u_base = u_hi - warp_id * 32; u_base >= u_lo; u_base -= NWARPS * 32) {
            int u = u_base - lane;
            float acc[8];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int dr = (jb + r) - u;
                acc[r] = (r < R && dr >= dn && dr <= dx_r_max[r])
                    ? m7_init_sc(endsc_v, cm.el_selfsc, dr)
                    : GPU_IMPOSSIBLE;
            }

            if (y_len > 0 && dmin_w <= dmax_w) {
                int t_hi = m7_imin(jb + R - 1 - dmin_y, u_base + dmax_w);
                int t_lo = m7_imax(m7_imax(jb - dmax_y_max, (u_base - 31) + dmin_w), ws.i0);
                if (t_hi >= t_lo) {
                    int slot_t = (int)((uint32_t)t_hi % (uint32_t)ring_w);
                    for (int t = t_hi; t >= t_lo; t--) {
                        int dL = t - u;
                        float Lval = (dL >= dmin_w && dL <= dmax_w)
                            ? b_base_ptr[(int64_t)slot_t * b_width + (dL - b_lo)]
                            : GPU_IMPOSSIBLE;
                        if (__any_sync(0xFFFFFFFFu, GPU_NOT_IMPOSSIBLE(Lval))) {
                            bool lok = GPU_NOT_IMPOSSIBLE(Lval);
                            #pragma unroll
                            for (int r = 0; r < 8; r++) {
                                int kr = (jb + r) - t;
                                if (r < R && kr >= dmin_y && kr <= dmax_y_max) {
                                    float rv = s_dyn[r * y_len + (kr - dmin_y)];
                                    if (lok && GPU_NOT_IMPOSSIBLE(rv))
                                        acc[r] = m7_combine<MAXPLUS>(acc[r], Lval + rv);
                                }
                            }
                        }
                        if (--slot_t < 0) slot_t += ring_w;
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < 8; r++) {
                if (r < R) {
                    int dr = (jb + r) - u;
                    if (dr >= dn && dr <= dx_r_max[r]) {
                        if (v_bnd_adj > -0x20000000)
                            ws.bnd[(int64_t)(b + r + 1) * exp_w + v_bnd_adj + dr] = acc[r];
                        if (fold_root && dr >= ws.dmin0 && dr <= ws.dmax0)
                            m7_atomic_max_float(&ws.root_jbuf[(int64_t)(b + r) * ws.root_w + (dr - ws.dmin0)],
                                                acc[r] + beginsc_v);
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* ────────────── Main M7 2D (V, J) Wavefront Kernel ────────────── */

template <bool MAXPLUS, int BS>
__device__ __forceinline__ void m7_wavefront_body(
    const M7CMDesc &cm,
    const uint8_t *__restrict__ d_dsq_batch,
    const int64_t *__restrict__ d_dsq_offset,
    const int64_t *__restrict__ d_win_i0,
    const int64_t *__restrict__ d_win_j0,
    int n_windows,
    float *d_snap,
    float *d_bnd,
    float *d_root_jbuf,
    float *d_begl_m7,
    float *d_vsc_root,
    float *d_bestsc_j,
    int perj_stride,
    int use_il_zero_emissions,
    float dmin_cut,
    int *d_dmin_j,
    GPU_Null3 n3,
    int *d_next_win)
{
    constexpr int NWARPS = BS / 32;
    int slot = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (!d_next_win && slot >= n_windows) return;

    extern __shared__ float s_dyn[];
    __shared__ M7WinState  ws;
    __shared__ M7WarpCache s_wc[NWARPS];
    __shared__ float       s_warp_max[NWARPS];
    M7WarpCache &wc = s_wc[warp_id];

    const int W1_max = cm.W + 1;
    const int J_TILE = cm.plan.j_tile;
    const int exp_w  = cm.plan.exp_width;
    const int root_w = W1_max;

    if (tid == 0) {
        ws.snap      = d_snap      + (int64_t)slot * (int64_t)cm.ly.a_width;
        ws.bnd       = d_bnd       + (int64_t)slot * (int64_t)(J_TILE + 1) * (int64_t)exp_w;
        ws.root_jbuf = d_root_jbuf + (int64_t)slot * (int64_t)J_TILE * (int64_t)root_w;
        ws.begl      = d_begl_m7   + (int64_t)slot * cm.plan.begl_m7_floats;
        ws.n3_act    = n3.enabled ? (n3.act + (int64_t)slot * W1_max * 4) : NULL;
        ws.dmin0     = cm.dmin1[0];
        ws.dmax0     = cm.dmax1[0];
        ws.root_w    = root_w;
    }
    __syncthreads();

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

        /* Window initialization: initialize ALL (J_TILE+1) rows of bnd and active begl ring slots
         * to GPU_IMPOSSIBLE so reused slots never leak stale scores during warm-up! */
        {
            int L = ws.j0 - ws.i0 + 1;
            int64_t bnd_tot = (int64_t)(J_TILE + 1) * (int64_t)exp_w;
            for (int64_t i = tid; i < bnd_tot; i += BS) ws.bnd[i] = GPU_IMPOSSIBLE;
            if (ws.i0 == 1 && (L + 1) < W1_max) {
                int L1 = L + 1;
                for (int b = 0; b < cm.n_begl; b++) {
                    int r_use = m7_imin(cm.plan.b_ring_m7[b], L1);
                    int64_t cnt = (int64_t)r_use * cm.begl_width[b];
                    float *dst = ws.begl + cm.plan.b_base_m7[b];
                    for (int64_t idx = tid; idx < cnt; idx += BS) dst[idx] = GPU_IMPOSSIBLE;
                }
            } else {
                for (int64_t i = tid; i < cm.plan.begl_m7_floats; i += BS) ws.begl[i] = GPU_IMPOSSIBLE;
            }
            if (ws.n3_act && tid < 4) ws.n3_act[tid] = 0.0f;
            __syncthreads();
        }

        float vsc_root = GPU_IMPOSSIBLE;

        /* ── Outer Wavefront Loop over J_tile chunks ── */
        for (int j_start = ws.i0; j_start <= ws.j0; j_start += J_TILE) {
            int T = m7_imin(J_TILE, ws.j0 - j_start + 1);
            int j_end = j_start + T - 1;

            /* Initialize root_jbuf for all T steps in this chunk */
            if (cm.has_local_begins) {
                int dx0_max = m7_imin(ws.dmax0, j_end - ws.i0 + 1);
                int r_span = (dx0_max >= ws.dmin0) ? (dx0_max - ws.dmin0 + 1) : 0;
                int tot_r = T * r_span;
                for (int idx = tid; idx < tot_r; idx += BS) {
                    int t = idx / r_span;
                    int off = idx - t * r_span;
                    ws.root_jbuf[(int64_t)t * root_w + off] = GPU_IMPOSSIBLE;
                }
                __syncthreads();
            }

            /* ── Sweep all V_tiles & BIF tiles bottom-up (states M-1 .. 1) ── */
            int jp_start_prev = j_start - ws.i0; /* jp_g at j_start - 1 (0 when j_start == i0) */
            int jp_end_chunk  = j_end - ws.i0 + 1;
            for (int vt = 0; vt < cm.plan.n_tiles; vt++) {
                M7Tile tile = cm.plan.tiles[vt];
                if (jp_end_chunk < tile.min_d) continue; /* Entire tile inactive during this chunk! */

                if (tile.is_bif) {
                    m7_bif_diagonal_gemm<MAXPLUS, BS>(cm, ws, tile.v_lo, j_start, T, s_dyn);
                    continue;
                }

                /* Simple/IL V_tile: cur + prv live 100% in SMEM s_dyn[0..2*tw-1]! */
                int tw = tile.tile_row_w;
                float *s_buf0 = s_dyn;
                float *s_buf1 = s_dyn + tw;

                if (j_start == ws.i0 || jp_start_prev < tile.min_d) {
                    /* First chunk where this tile wakes up (including tile.min_d == 0 at j_start == i0!):
                     * snap was never written for this window -> zero SMEM directly! */
                    for (int i = tid; i < 2 * tw; i += BS) s_dyn[i] = GPU_IMPOSSIBLE;
                } else {
                    const float *snap_src = ws.snap + tile.snap_base;
                    for (int i = tid; i < tw; i += BS) s_buf0[i] = snap_src[i];
                    if (jp_start_prev <= cm.W) {
                        for (int i = tid; i < tw; i += BS) s_buf1[i] = GPU_IMPOSSIBLE;
                    }
                }
                __syncthreads();

                for (int t = 0; t < T; t++) {
                    int j = j_start + t;
                    int jp_g = j - ws.i0 + 1;
                    int dsq_j_val = ws.dsq[j];
                    float *s_prv = (t & 1) ? s_buf1 : s_buf0;
                    float *s_cur = (t & 1) ? s_buf0 : s_buf1;
                    const float *bnd_prv = ws.bnd + (int64_t)t * exp_w;
                    float       *bnd_cur = ws.bnd + (int64_t)(t + 1) * exp_w;
                    float       *root_t  = ws.root_jbuf + (int64_t)t * root_w;

                    for (int l = tile.lvl_begin; l < tile.lvl_end; l++) {
                        if (jp_g >= cm.plan.lvl_min_d[l]) {
                            int g0 = cm.plan.lvl_grp_begin[l];
                            int g1 = cm.plan.lvl_grp_begin[l + 1];
                            int ng = g1 - g0;
                            if (ng > 0) {
                                if (ng == 1) {
                                    /* Single group: ALL BS threads cooperate! */
                                    M7Group grp = cm.plan.groups[g0];
                                    int dp_lo = (int)grp.dp_lo;
                                    if (dp_lo <= jp_g) {
                                        int dp_hi = m7_imin((int)grp.dp_hi, jp_g);
                                        m7_load_group_wc(cm, tile, grp, jp_g, dsq_j_val, wc);
                                        const float *s_ay = grp.sdr ? s_prv : s_cur;
                                        const float *g_ay = grp.sdr ? bnd_prv : bnd_cur;
                                        m7_exec_group_range<MAXPLUS>(
                                            cm, ws, wc, grp, dp_lo + tid, dp_hi, BS,
                                            j, dsq_j_val, s_ay, g_ay, s_cur, bnd_cur, root_t);
                                    }
                                } else if (ng < NWARPS) {
                                    /* Dynamic sub-CTA warp partitioning: assign wpg = NWARPS/ng warps
                                     * to EACH group simultaneously -> 3x-4x less warp idle on SSU! */
                                    int wpg = NWARPS / ng;
                                    int g_idx = warp_id / wpg;
                                    if (g_idx < ng) {
                                        M7Group grp = cm.plan.groups[g0 + g_idx];
                                        int dp_lo = (int)grp.dp_lo;
                                        if (dp_lo <= jp_g) {
                                            int dp_hi = m7_imin((int)grp.dp_hi, jp_g);
                                            int sub_tid = (warp_id - g_idx * wpg) * 32 + lane;
                                            int sub_stride = wpg * 32;
                                            m7_load_group_wc(cm, tile, grp, jp_g, dsq_j_val, wc);
                                            const float *s_ay = grp.sdr ? s_prv : s_cur;
                                            const float *g_ay = grp.sdr ? bnd_prv : bnd_cur;
                                            m7_exec_group_range<MAXPLUS>(
                                                cm, ws, wc, grp, dp_lo + sub_tid, dp_hi, sub_stride,
                                                j, dsq_j_val, s_ay, g_ay, s_cur, bnd_cur, root_t);
                                        }
                                    }
                                } else {
                                    /* Warp-parallel: wide level (ng >= NWARPS) keeps all warps 100% busy! */
                                    for (int g = g0 + warp_id; g < g1; g += NWARPS) {
                                        M7Group grp = cm.plan.groups[g];
                                        int dp_lo = (int)grp.dp_lo;
                                        if (dp_lo > jp_g) continue;
                                        int dp_hi = m7_imin((int)grp.dp_hi, jp_g);
                                        m7_load_group_wc(cm, tile, grp, jp_g, dsq_j_val, wc);
                                        const float *s_ay = grp.sdr ? s_prv : s_cur;
                                        const float *g_ay = grp.sdr ? bnd_prv : bnd_cur;
                                        m7_exec_group_range<MAXPLUS>(
                                            cm, ws, wc, grp, dp_lo + lane, dp_hi, 32,
                                            j, dsq_j_val, s_ay, g_ay, s_cur, bnd_cur, root_t);
                                    }
                                }
                            }

                            int il0 = cm.plan.lvl_il_begin[l];
                            int il1 = cm.plan.lvl_il_begin[l + 1];
                            if (il0 < il1) {
                                M7ILDispatch<MAXPLUS, BS>::run(
                                    cm, ws, tile, il0, il1, j, jp_g, use_il_zero_emissions,
                                    s_cur, bnd_cur, root_t, wc);
                            }
                        }
                        __syncthreads();
                    }
                }

                /* Save last cur row to alpha_snap only if another J_tile chunk follows */
                if (j_end < ws.j0) {
                    const float *s_last = (T & 1) ? s_buf1 : s_buf0;
                    float *snap_dst = ws.snap + tile.snap_base;
                    for (int i = tid; i < tw; i += BS) snap_dst[i] = s_last[i];
                }
                __syncthreads();
            } /* end V_tile loop */

            /* ── ROOT (v=0) + NULL3 step-by-step (prevents n3_act ring overwrite when L > W!) ── */
            {
                const float *tsc_0 = cm.tsc;
                int y0 = __ldg(&cm.cfirst[0]);
                int cn0 = __ldg(&cm.cnum[0]);
                for (int t = 0; t < T; t++) {
                    int j = j_start + t;
                    int jp_g = j - ws.i0 + 1;
                    if (ws.n3_act) {
                        if (tid == 0) {
                            float w[4];
                            m7_easel_count_rna(ws.dsq[j], w);
                            const float *prev = ws.n3_act + ((uint32_t)(jp_g - 1) % (uint32_t)W1_max) * 4;
                            float *curc = ws.n3_act + ((uint32_t)jp_g % (uint32_t)W1_max) * 4;
                            for (int a = 0; a < 4; a++) curc[a] = prev[a] + w[a];
                        }
                        __syncthreads();
                    }
                    int dx0 = m7_imin(ws.dmax0, jp_g);
                    const float *bnd_cur = ws.bnd + (int64_t)(t + 1) * exp_w;
                    const float *root_t  = ws.root_jbuf + (int64_t)t * root_w;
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
                                    float cy;
                                    if (__ldg(&cm.sttype[yc]) == GPU_E_st) {
                                        cy = (d == 0) ? 0.0f : GPU_IMPOSSIBLE;
                                    } else if (d < __ldg(&cm.ly.a_lo[yc]) || d > __ldg(&cm.ly.a_hi[yc])) {
                                        cy = GPU_IMPOSSIBLE;
                                    } else {
                                        cy = bnd_cur[__ldg(&cm.plan.bnd_off[yc]) - __ldg(&cm.ly.a_lo[yc]) + d];
                                    }
                                    sc = m7_combine<MAXPLUS>(sc, cy + __ldg(&tsc_0[yoff]));
                                }
                                if (cm.has_local_begins) sc = fmaxf(sc, root_t[d - ws.dmin0]);
                                c = sc;
                                if (ws.n3_act && GPU_NOT_IMPOSSIBLE(sc))
                                    c = sc - m7_null3_correction(ws.n3_act + (jp_g % W1_max) * 4,
                                                                 ws.n3_act + ((jp_g - d) % W1_max) * 4, d, n3);
                                if (d < 1) c = GPU_IMPOSSIBLE;
                                local_max = fmaxf(local_max, c);
                            }
                            float v = c;
                            for (int o = 1; o < 32; o <<= 1) {
                                float tv = __shfl_up_sync(0xffffffffu, v, o);
                                if (lane >= o) v = fmaxf(v, tv);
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
                                float tv = s_carry_cal;
                                for (int w = 0; w < NWARPS; w++) tv = fmaxf(tv, s_wmax_cal[w]);
                                s_carry_cal = tv;
                            }
                            __syncthreads();
                        }
                    } else
#endif
                    for (int d = ws.dmin0 + tid; d <= dx0; d += BS) {
                        float sc = GPU_IMPOSSIBLE;
                        for (int yoff = 0; yoff < cn0; yoff++) {
                            int yc = y0 + yoff;
                            float cy;
                            if (__ldg(&cm.sttype[yc]) == GPU_E_st) {
                                cy = (d == 0) ? 0.0f : GPU_IMPOSSIBLE;
                            } else if (d < __ldg(&cm.ly.a_lo[yc]) || d > __ldg(&cm.ly.a_hi[yc])) {
                                cy = GPU_IMPOSSIBLE;
                            } else {
                                cy = bnd_cur[__ldg(&cm.plan.bnd_off[yc]) - __ldg(&cm.ly.a_lo[yc]) + d];
                            }
                            sc = m7_combine<MAXPLUS>(sc, cy + __ldg(&tsc_0[yoff]));
                        }
                        if (cm.has_local_begins) sc = fmaxf(sc, root_t[d - ws.dmin0]);
                        float gate = sc;
                        if (ws.n3_act && sc >= n3.min_raw)
                            gate = sc - m7_null3_correction(ws.n3_act + (jp_g % W1_max) * 4,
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
            }

            /* Rollover bnd row T -> row 0 for next J_tile chunk */
            if (j_end < ws.j0 && exp_w > 0) {
                const float *src = ws.bnd + (int64_t)T * exp_w;
                float *dst = ws.bnd;
                for (int i = tid; i < exp_w; i += BS) dst[i] = src[i];
                __syncthreads();
            }
        } /* end J_tile loop */

        if (tid == 0) d_vsc_root[ws.win] = vsc_root;
        if (!d_next_win) break;
        __syncthreads();
    }
}

#define M7_KPARAMS \
    const __grid_constant__ M7CMDesc cm, \
    const uint8_t *__restrict__ d_dsq_batch, \
    const int64_t *__restrict__ d_dsq_offset, \
    const int64_t *__restrict__ d_win_i0, \
    const int64_t *__restrict__ d_win_j0, \
    int n_windows, \
    float *d_snap, float *d_bnd, float *d_root_jbuf, float *d_begl_m7, \
    float *d_vsc_root, float *d_bestsc_j, int perj_stride, \
    int use_il_zero_emissions, float dmin_cut, int *d_dmin_j, \
    GPU_Null3 n3, int *d_next_win

#define M7_KARGS \
    cm, d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0, n_windows, \
    d_snap, d_bnd, d_root_jbuf, d_begl_m7, \
    d_vsc_root, d_bestsc_j, perj_stride, \
    use_il_zero_emissions, dmin_cut, d_dmin_j, n3, d_next_win

/* 256 threads x 2 blocks/SM (<=128 regs, 0 spills!) for 100 KiB SMEM plans (264 resident blocks) */
__global__ void __launch_bounds__(256, 2) m7_cyk_kernel_256(M7_KPARAMS) {
    m7_wavefront_body<true, 256>(M7_KARGS);
}
__global__ void __launch_bounds__(256, 2) m7_inside_kernel_256(M7_KPARAMS) {
    m7_wavefront_body<false, 256>(M7_KARGS);
}
/* 512 threads x 1 block/SM (<=128 regs, 0 spills!) for 192 KiB SMEM plans (132 resident blocks) */
__global__ void __launch_bounds__(512, 1) m7_cyk_kernel_512(M7_KPARAMS) {
    m7_wavefront_body<true, 512>(M7_KARGS);
}
__global__ void __launch_bounds__(512, 1) m7_inside_kernel_512(M7_KPARAMS) {
    m7_wavefront_body<false, 512>(M7_KARGS);
}

/* ────────────── Host M7 Plan Builder ────────────── */

static int build_one_m7_plan(
    const GPU_CM_Host *h, int smem_kib, int j_tile,
    M7PlanDev *out, void **ba, void **bb, void **bc, void **bd)
{
    memset(out, 0, sizeof(*out));
    *ba = *bb = *bc = *bd = NULL;
    int M = h->M, W = h->W, nb = h->n_begl;
    int max_row_floats = (smem_kib * 1024) / 8; /* cur + prv floats */

    /* Reproduce exact full_layout a_off / a_lo / a_hi */
    std::vector<int> a_off(M, 0), a_lo(M, 0), a_hi(M, 0), a_len(M, 0);
    int cur_off = 0;
    for (int v = 0; v < M; v++) {
        if (h->sttype[v] == GPU_E_st) { a_lo[v] = 0; a_hi[v] = 0; }
        else { a_lo[v] = h->dmin1[v]; a_hi[v] = std::min(h->dmax1[v], W); }
        a_off[v] = cur_off;
        a_len[v] = (a_hi[v] >= a_lo[v]) ? (a_hi[v] - a_lo[v] + 1) : 0;
        cur_off += a_len[v];
    }

    /* Precompute min_parent[y] (minimum state u < y that reads y) for DP min-cut tiling */
    std::vector<int> min_parent(M, M);
    for (int u = 0; u < M; u++) {
        int st = h->sttype[u];
        if (st == GPU_E_st) continue;
        if (st == GPU_B_st) {
            int y = h->cnum[u];
            if (y > u && h->sttype[y] != GPU_E_st && u < min_parent[y]) min_parent[y] = u;
        } else {
            for (int y = h->cfirst[u]; y < h->cfirst[u] + h->cnum[u]; y++) {
                if (y > u && h->sttype[y] != GPU_E_st && u < min_parent[y]) min_parent[y] = u;
            }
        }
    }

    /* Partition M-1 .. 1 into contiguous Simple/IL V_tiles (DP min-export cuts!) and BIF tiles */
    std::vector<M7Tile> tiles;
    int cur = M - 1;
    int max_tile_rw = 0, max_bif_y = 0;
    while (cur >= 1) {
        if (h->sttype[cur] == GPU_B_st) {
            M7Tile t = {};
            t.v_lo = cur; t.v_hi = cur; t.is_bif = 1;
            t.min_d = h->dmin1[cur];
            int y = h->cnum[cur];
            int ylen = std::max(0, std::min(h->dmax1[y], W) - h->dmin1[y] + 1);
            if (ylen > max_bif_y) max_bif_y = ylen;
            tiles.push_back(t);
            cur--;
            continue;
        }
        int seg_hi = cur;
        int seg_lo = cur;
        while (seg_lo >= 1 && h->sttype[seg_lo] != GPU_B_st) seg_lo--;
        seg_lo++;

        int slen = seg_hi - seg_lo + 1;
        /* Prefix sums of a_len over [seg_lo .. seg_hi] */
        std::vector<int> pref(slen + 1, 0);
        for (int i = 0; i < slen; i++) pref[i + 1] = pref[i] + a_len[seg_lo + i];

        if (pref[slen] <= max_row_floats) {
            int t_min_d = INT32_MAX;
            for (int v = seg_lo; v <= seg_hi; v++)
                if (h->sttype[v] != GPU_E_st && h->dmin1[v] < t_min_d) t_min_d = h->dmin1[v];
            M7Tile t = {};
            t.v_lo = seg_lo; t.v_hi = seg_hi; t.is_bif = 0;
            t.min_d = t_min_d;
            t.snap_base = a_off[seg_lo];
            t.tile_row_w = (a_off[seg_hi] + a_len[seg_hi]) - a_off[seg_lo];
            if (t.tile_row_w > max_tile_rw) max_tile_rw = t.tile_row_w;
            tiles.push_back(t);
        } else {
            /* Compute cut_cost[k] = extra exported floats if we cut between (seg_lo+k-1) and (seg_lo+k) */
            std::vector<long long> diff(slen + 2, 0), cut_cost(slen + 1, 0);
            for (int v = seg_lo; v <= seg_hi; v++) {
                int mp = min_parent[v];
                /* Only edges strictly inside [seg_lo, seg_hi] add NEW export cost when cut */
                if (mp >= seg_lo && mp < v) {
                    int a = (mp - seg_lo) + 1;
                    int b = (v - seg_lo);
                    diff[a] += a_len[v];
                    diff[b + 1] -= a_len[v];
                }
            }
            long long acc = 0;
            for (int k = 1; k < slen; k++) { acc += diff[k]; cut_cost[k] = acc; }

            /* DP: dp[i] = min cost to partition [seg_lo+i .. seg_hi] into SMEM-fitting tiles */
            const long long INF = (1LL << 60);
            std::vector<long long> dp(slen + 1, INF);
            std::vector<int> nxt(slen + 1, slen);
            dp[slen] = 0;
            for (int i = slen - 1; i >= 0; i--) {
                int j = i + 1;
                while (j <= slen) {
                    int rw = pref[j] - pref[i];
                    if (j > i + 1 && rw > max_row_floats) break;
                    long long c = dp[j] + (j < slen ? (cut_cost[j] + 128LL) : 0LL);
                    if (c < dp[i]) { dp[i] = c; nxt[i] = j; }
                    j++;
                }
            }
            /* Emit tiles from seg_hi down to seg_lo (reverse order of [i, nxt[i]-1]) */
            std::vector<std::pair<int, int>> seg_tiles;
            for (int i = 0; i < slen; i = nxt[i])
                seg_tiles.push_back({seg_lo + i, seg_lo + nxt[i] - 1});
            for (int si = (int)seg_tiles.size() - 1; si >= 0; si--) {
                int lo = seg_tiles[si].first, hi = seg_tiles[si].second;
                int t_min_d = INT32_MAX;
                for (int v = lo; v <= hi; v++)
                    if (h->sttype[v] != GPU_E_st && h->dmin1[v] < t_min_d) t_min_d = h->dmin1[v];
                M7Tile t = {};
                t.v_lo = lo; t.v_hi = hi; t.is_bif = 0;
                t.min_d = t_min_d;
                t.snap_base = a_off[lo];
                t.tile_row_w = (a_off[hi] + a_len[hi]) - a_off[lo];
                if (t.tile_row_w > max_tile_rw) max_tile_rw = t.tile_row_w;
                tiles.push_back(t);
            }
        }
        cur = seg_lo - 1;
    }

    /* Identify exported states (read across tile boundary or by root v=0) */
    std::vector<int> state_tile(M, -1);
    for (int ti = 0; ti < (int)tiles.size(); ti++)
        for (int v = tiles[ti].v_lo; v <= tiles[ti].v_hi; v++) state_tile[v] = ti;
    std::vector<int> exported(M, 0);
    for (int u = 0; u < M; u++) {
        int st = h->sttype[u];
        if (st == GPU_E_st) continue;
        if (st == GPU_B_st) {
            int y = h->cnum[u];
            if (h->sttype[y] != GPU_E_st && state_tile[y] != state_tile[u]) exported[y] = 1;
        } else {
            for (int y = h->cfirst[u]; y < h->cfirst[u] + h->cnum[u]; y++) {
                if (y == u || h->sttype[y] == GPU_E_st) continue;
                if (u == 0 || state_tile[y] != state_tile[u]) exported[y] = 1;
            }
        }
    }
    std::vector<int> bnd_off(M, -1);
    int exp_width = 0;
    for (int v = 1; v < M; v++) {
        if (exported[v]) {
            bnd_off[v] = exp_width;
            exp_width += a_len[v];
        }
    }

    /* BEGL ring lengths extended by (j_tile - 1) so J_tile writes never overwrite B_st reads */
    std::vector<int> b_ring(std::max(1, nb), 1), b_base(std::max(1, nb), 0);
    for (int b = 0; b < nb; b++) b_ring[b] = j_tile;
    for (int v = 0; v < M; v++) {
        if (h->sttype[v] != GPU_B_st) continue;
        int w = h->cfirst[v], y = h->cnum[v], b = h->begl_map[w];
        int need = std::min(h->dmax1[y], W) + j_tile;
        if (need > b_ring[b]) b_ring[b] = need;
    }
    long long begl_floats = 0;
    for (int b = 0; b < nb; b++) {
        int v = h->begl_list[b];
        int bw = std::max(0, std::min(h->dmax1[v], W) - h->dmin1[v] + 1);
        b_base[b] = (int)begl_floats;
        begl_floats += (long long)b_ring[b] * bw;
    }

    /* Build local intra-tile level schedule + M7Group fusion for each Simple/IL V_tile */
    std::vector<int> lvl_grp_begin, lvl_il_begin, il_states, lvl_min_d;
    std::vector<M7Group> groups;
    int tot_levels = 0;

    for (auto &t : tiles) {
        t.lvl_begin = tot_levels;
        if (t.is_bif) { t.lvl_end = tot_levels; continue; }
        int tlen = t.v_hi - t.v_lo + 1;
        std::vector<int> loc_lvl(tlen, -1);
        int n_loc = 0;
        for (int v = t.v_hi; v >= t.v_lo; v--) {
            int st = h->sttype[v];
            if (st == GPU_E_st) continue;
            int lv = 0;
            if (h->sdr[v] == 0) {
                for (int y = h->cfirst[v]; y < h->cfirst[v] + h->cnum[v]; y++) {
                    if (y == v || h->sttype[y] == GPU_E_st) continue;
                    if (y >= t.v_lo && y <= t.v_hi) {
                        int yl = loc_lvl[y - t.v_lo];
                        if (yl + 1 > lv) lv = yl + 1;
                    }
                }
            }
            loc_lvl[v - t.v_lo] = lv;
            if (lv + 1 > n_loc) n_loc = lv + 1;
        }
        std::vector<int> used(tlen, 0);
        for (int l = 0; l < n_loc; l++) {
            lvl_grp_begin.push_back((int)groups.size());
            lvl_il_begin.push_back((int)il_states.size());
            int min_d = INT32_MAX;
            for (int v = t.v_hi; v >= t.v_lo; v--) {
                if (loc_lvl[v - t.v_lo] != l) continue;
                if (h->dmin1[v] < min_d) min_d = h->dmin1[v];
                int st = h->sttype[v];
                if (st == GPU_IL_st) { il_states.push_back(v); continue; }
                if (used[v - t.v_lo]) continue;
                if (h->stid[v] == GPU_BEGL_S) {
                    used[v - t.v_lo] = 1;
                    int dn = h->dmin1[v], dx = std::min(h->dmax1[v], W);
                    if (dx < dn) continue;
                    M7Group g = {};
                    g.v[0] = v; g.ns = 1;
                    g.dp_lo = (int16_t)std::max(0, dn - h->sd[v]);
                    g.dp_hi = (int16_t)(dx - h->sd[v]);
                    g.cfirst_min = h->cfirst[v];
                    g.cspan = (uint8_t)h->cnum[v];
                    g.sdr = (uint8_t)(h->sdr[v] > 0 ? 1 : 0);
                    g.is_begl = 1;
                    groups.push_back(g);
                    continue;
                }
                int sdr_g = h->sdr[v] > 0 ? 1 : 0;
                int cend_g = h->cfirst[v] + h->cnum[v];
                int members[3], nm = 0;
                int min_cf = h->cfirst[v];
                int min_dp = INT32_MAX, max_dp = -1;
                for (int u = v; u >= t.v_lo && nm < 3; u--) {
                    if (loc_lvl[u - t.v_lo] != l || used[u - t.v_lo]) continue;
                    int stu = h->sttype[u];
                    if (stu == GPU_E_st || stu == GPU_IL_st || stu == GPU_B_st || h->stid[u] == GPU_BEGL_S) continue;
                    if ((h->sdr[u] > 0 ? 1 : 0) != sdr_g) continue;
                    if (h->cfirst[u] + h->cnum[u] != cend_g) continue;
                    int cand_cf = std::min(min_cf, h->cfirst[u]);
                    if (cend_g - cand_cf > GPU_MAXCONNECT) continue;
                    int dn = h->dmin1[u], dx = std::min(h->dmax1[u], W);
                    if (dx < dn) { used[u - t.v_lo] = 1; continue; }
                    int dplo = std::max(0, dn - h->sd[u]);
                    int dphi = dx - h->sd[u];
                    if (nm > 0 && (dphi < min_dp || dplo > max_dp)) continue;
                    used[u - t.v_lo] = 1;
                    members[nm++] = u;
                    min_cf = cand_cf;
                    if (dplo < min_dp) min_dp = dplo;
                    if (dphi > max_dp) max_dp = dphi;
                }
                if (nm == 0) continue;
                M7Group g = {};
                g.ns = (uint8_t)nm;
                for (int q = 0; q < nm; q++) g.v[q] = members[q];
                g.dp_lo = (int16_t)min_dp;
                g.dp_hi = (int16_t)max_dp;
                g.cfirst_min = min_cf;
                g.cspan = (uint8_t)(cend_g - min_cf);
                g.sdr = (uint8_t)sdr_g;
                g.is_begl = 0;
                groups.push_back(g);
            }
            lvl_min_d.push_back(min_d);
            tot_levels++;
        }
        t.lvl_end = tot_levels;
    }
    lvl_grp_begin.push_back((int)groups.size());
    lvl_il_begin.push_back((int)il_states.size());

    /* Compute required dynamic SMEM bytes: max(2 * max_tile_rw, min(8, j_tile) * max_bif_y) * 4B */
    size_t smem_need = (size_t)std::max(2 * max_tile_rw, 4 * max_bif_y) * sizeof(float);
    size_t smem_bif8 = (size_t)8 * (size_t)max_bif_y * sizeof(float);
    size_t smem_cap  = (size_t)smem_kib * 1024;
    if (smem_bif8 <= smem_cap && smem_bif8 > smem_need) smem_need = smem_bif8;
    /* Align up to 256 bytes */
    smem_need = (smem_need + 255) & ~(size_t)255;

    /* Upload flat device arrays */
    M7Tile *d_tiles = NULL;
    M7Group *d_groups = NULL;
    int *d_int1 = NULL, *d_int2 = NULL;

    size_t n_int1 = (size_t)M + 2 * (size_t)std::max(1, nb);
    std::vector<int> int1(n_int1, 0);
    memcpy(int1.data(), bnd_off.data(), (size_t)M * sizeof(int));
    memcpy(int1.data() + M, b_base.data(), (size_t)std::max(1, nb) * sizeof(int));
    memcpy(int1.data() + M + std::max(1, nb), b_ring.data(), (size_t)std::max(1, nb) * sizeof(int));

    size_t n_int2 = lvl_grp_begin.size() + lvl_il_begin.size() + std::max((size_t)1, il_states.size()) + std::max((size_t)1, lvl_min_d.size());
    std::vector<int> int2(n_int2, 0);
    size_t pos = 0;
    memcpy(int2.data() + pos, lvl_grp_begin.data(), lvl_grp_begin.size() * sizeof(int)); pos += lvl_grp_begin.size();
    size_t off_ilb = pos;
    memcpy(int2.data() + pos, lvl_il_begin.data(), lvl_il_begin.size() * sizeof(int)); pos += lvl_il_begin.size();
    size_t off_ils = pos;
    if (!il_states.empty()) memcpy(int2.data() + pos, il_states.data(), il_states.size() * sizeof(int));
    pos += std::max((size_t)1, il_states.size());
    size_t off_lmd = pos;
    if (!lvl_min_d.empty()) memcpy(int2.data() + pos, lvl_min_d.data(), lvl_min_d.size() * sizeof(int));

    M7_CUDA_CHECK(gpu_dev_malloc(&d_tiles, std::max((size_t)1, tiles.size()) * sizeof(M7Tile)));
    if (!tiles.empty()) M7_CUDA_CHECK(cudaMemcpy(d_tiles, tiles.data(), tiles.size() * sizeof(M7Tile), cudaMemcpyHostToDevice));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_groups, std::max((size_t)1, groups.size()) * sizeof(M7Group)));
    if (!groups.empty()) M7_CUDA_CHECK(cudaMemcpy(d_groups, groups.data(), groups.size() * sizeof(M7Group), cudaMemcpyHostToDevice));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_int1, n_int1 * sizeof(int)));
    M7_CUDA_CHECK(cudaMemcpy(d_int1, int1.data(), n_int1 * sizeof(int), cudaMemcpyHostToDevice));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_int2, n_int2 * sizeof(int)));
    M7_CUDA_CHECK(cudaMemcpy(d_int2, int2.data(), n_int2 * sizeof(int), cudaMemcpyHostToDevice));

    *ba = d_tiles; *bb = d_groups; *bc = d_int1; *bd = d_int2;
    out->j_tile = j_tile;
    out->smem_bytes = (int)smem_need;
    out->n_tiles = (int)tiles.size();
    out->exp_width = exp_width;
    out->max_tile_row_w = max_tile_rw;
    out->max_bif_y_len = max_bif_y;
    out->begl_m7_floats = begl_floats;
    out->tiles = d_tiles;
    out->bnd_off = d_int1;
    out->b_base_m7 = d_int1 + M;
    out->b_ring_m7 = d_int1 + M + std::max(1, nb);
    out->lvl_grp_begin = d_int2;
    out->groups = d_groups;
    out->lvl_il_begin = d_int2 + off_ilb;
    out->il_states = d_int2 + off_ils;
    out->lvl_min_d = d_int2 + off_lmd;
    return 0;
}

extern "C" void *gpu_m7_plan_create(const GPU_CM_Host *h) {
    M7PlanSet *ps = (M7PlanSet *)calloc(1, sizeof(M7PlanSet));
    if (!ps) return NULL;
    int j_tile = 16;
    if (const char *je = getenv("GPU_M7_JTILE")) {
        int v = atoi(je);
        if (v >= 4 && v <= 32) j_tile = v;
    }
    if (build_one_m7_plan(h, 96, j_tile, &ps->p100, &ps->buf100_a, &ps->buf100_b, &ps->buf100_c, &ps->buf100_d) != 0 ||
        build_one_m7_plan(h, 192, j_tile, &ps->p192, &ps->buf192_a, &ps->buf192_b, &ps->buf192_c, &ps->buf192_d) != 0) {
        free(ps);
        return NULL;
    }
    ps->valid = 1;
    if (getenv("GPU_PERF_CM_TIMING")) {
        fprintf(stderr, "[M7_PLAN]\tM=%d\tW=%d\tJ=%d\t|p100:tiles=%d,smem=%dB,exp=%d|\t|p192:tiles=%d,smem=%dB,exp=%d|\n",
                h->M, h->W, j_tile,
                ps->p100.n_tiles, ps->p100.smem_bytes, ps->p100.exp_width,
                ps->p192.n_tiles, ps->p192.smem_bytes, ps->p192.exp_width);
    }
    return (void *)ps;
}

extern "C" void gpu_m7_plan_destroy(void *ptr) {
    if (!ptr) return;
    M7PlanSet *ps = (M7PlanSet *)ptr;
    gpu_dev_free(ps->buf100_a); gpu_dev_free(ps->buf100_b); gpu_dev_free(ps->buf100_c); gpu_dev_free(ps->buf100_d);
    gpu_dev_free(ps->buf192_a); gpu_dev_free(ps->buf192_b); gpu_dev_free(ps->buf192_c); gpu_dev_free(ps->buf192_d);
    free(ps);
}

static void m7_configure_smem_once(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    const void *ks[4] = {
        (const void *)m7_cyk_kernel_256, (const void *)m7_inside_kernel_256,
        (const void *)m7_cyk_kernel_512, (const void *)m7_inside_kernel_512
    };
    for (int i = 0; i < 4; i++) {
        cudaFuncSetAttribute(ks[i], cudaFuncAttributeMaxDynamicSharedMemorySize, 204800);
        cudaFuncSetAttribute(ks[i], cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
}

extern "C" int gpu_m7_enabled(void) {
    const char *e = getenv("GPU_ENABLE_M7");
    return (e && strcmp(e, "1") == 0);
}

extern "C" int gpu_m7_enabled_for(int is_cyk) {
    if (!gpu_m7_enabled()) return 0;
    const char *st = getenv("GPU_M7_STAGE");
    if (!st || strcmp(st, "both") == 0) return 1;
    if (strcmp(st, "inside") == 0) return !is_cyk;
    if (strcmp(st, "cyk") == 0) return is_cyk;
    return 1;
}

extern "C" int gpu_m7_resident_blocks(const GPU_CM_Device *dev, int is_cyk) {
    if (!dev || !dev->m7_plan) return 0;
    m7_configure_smem_once();
    M7PlanSet *ps = (M7PlanSet *)dev->m7_plan;
    const char *mode = getenv("GPU_M7_MODE");
    bool use192 = (mode && strcmp(mode, "192") == 0);
    int dev_id = 0, per_sm = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev_id) != cudaSuccess || cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess)
        return 0;
    const void *k = use192
        ? (is_cyk ? (const void *)m7_cyk_kernel_512 : (const void *)m7_inside_kernel_512)
        : (is_cyk ? (const void *)m7_cyk_kernel_256 : (const void *)m7_inside_kernel_256);
    int bs = use192 ? 512 : 256;
    size_t smem = (size_t)(use192 ? ps->p192.smem_bytes : ps->p100.smem_bytes);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, bs, smem) != cudaSuccess)
        return 0;
    return per_sm * prop.multiProcessorCount;
}

extern "C" int gpu_m7_scan_perj(
    const GPU_CM_Device *dev, int is_cyk,
    const GPU_Window *windows, int n_windows,
    float *scores, float *bestsc_j, int perj_stride,
    float dmin_cut, int *dmin_j, const GPU_Null3 *n3_cfg,
    int use_il_zero_emissions)
{
    if (!dev || !dev->m7_plan || n_windows <= 0) return -2;
    M7PlanSet *ps = (M7PlanSet *)dev->m7_plan;
    if (!ps->valid) return -2;
    m7_configure_smem_once();

    int dev_id = 0;
    cudaDeviceProp prop;
    M7_CUDA_CHECK(cudaGetDevice(&dev_id));
    M7_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
    int num_sms = prop.multiProcessorCount;

    /* Choose 192 KiB (bs=512, 1 blk/SM) vs 96 KiB (bs=256, 2 blk/SM) */
    const char *mode = getenv("GPU_M7_MODE");
    bool use192 = false;
    if (mode && strcmp(mode, "192") == 0) use192 = true;
    else if (mode && strcmp(mode, "100") == 0) use192 = false;
    else use192 = (n_windows <= num_sms); /* Low-window Inside (e.g. Intron 80/119) gets full 192 KiB SMEM! */

    const M7PlanDev &plan = use192 ? ps->p192 : ps->p100;
    int bs = use192 ? 512 : 256;
    const void *kptr = use192
        ? (is_cyk ? (const void *)m7_cyk_kernel_512 : (const void *)m7_inside_kernel_512)
        : (is_cyk ? (const void *)m7_cyk_kernel_256 : (const void *)m7_inside_kernel_256);

    int per_sm = 0;
    M7_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kptr, bs, (size_t)plan.smem_bytes));
    if (per_sm < 1) return -2;
    int resident = per_sm * num_sms;

    /* Compute per-slot M7 workspace size and clamp slots to available VRAM */
    int W1 = dev->W + 1;
    size_t per_slot = ((size_t)dev->full_layout.a_width
                     + (size_t)(plan.j_tile + 1) * (size_t)std::max(1, plan.exp_width)
                     + (size_t)plan.j_tile * (size_t)W1
                     + (size_t)std::max(1LL, plan.begl_m7_floats)) * sizeof(float);
    size_t free_b = 0, tot_b = 0;
    M7_CUDA_CHECK(gpu_mem_get_info(&free_b, &tot_b));
    int mem_slots = (int)((size_t)(free_b * 0.70) / (per_slot ? per_slot : 1));
    if (mem_slots < 1) return -2;
    int grid = std::min(n_windows, std::min(resident, mem_slots));

    /* Stage sequence batch */
    int64_t total_res = 0;
    for (int i = 0; i < n_windows; i++) total_res += (windows[i].j0 - windows[i].i0 + 1) + 2;
    uint8_t *h_dsq = (uint8_t *)calloc((size_t)total_res, 1);
    int64_t *h_off = (int64_t *)malloc((size_t)n_windows * sizeof(int64_t));
    int64_t *h_i0  = (int64_t *)malloc((size_t)n_windows * sizeof(int64_t));
    int64_t *h_j0  = (int64_t *)malloc((size_t)n_windows * sizeof(int64_t));
    int64_t off = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        h_off[i] = off;
        memcpy(h_dsq + off, windows[i].dsq + windows[i].i0 - 1, (size_t)(L + 2));
        h_i0[i] = 1; h_j0[i] = L; off += L + 2;
    }

    uint8_t *d_dsq = NULL; int64_t *d_off = NULL, *d_i0 = NULL, *d_j0 = NULL;
    float *d_snap = NULL, *d_bnd = NULL, *d_root = NULL, *d_begl = NULL;
    float *d_vsc = NULL, *d_bestsc = NULL;
    int *d_dmin = NULL, *d_next = NULL;
    size_t perj_cnt = bestsc_j ? (size_t)n_windows * perj_stride : 0;

    M7_CUDA_CHECK(gpu_dev_malloc(&d_dsq, (size_t)total_res));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_off, (size_t)n_windows * sizeof(int64_t)));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_i0,  (size_t)n_windows * sizeof(int64_t)));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_j0,  (size_t)n_windows * sizeof(int64_t)));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_snap, (size_t)grid * (size_t)dev->full_layout.a_width * sizeof(float)));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_bnd,  (size_t)grid * (size_t)(plan.j_tile + 1) * (size_t)std::max(1, plan.exp_width) * sizeof(float)));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_root, (size_t)grid * (size_t)plan.j_tile * (size_t)W1 * sizeof(float)));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_begl, (size_t)grid * (size_t)std::max(1LL, plan.begl_m7_floats) * sizeof(float)));
    M7_CUDA_CHECK(gpu_dev_malloc(&d_vsc,  (size_t)n_windows * sizeof(float)));
    if (perj_cnt) M7_CUDA_CHECK(gpu_dev_malloc(&d_bestsc, perj_cnt * sizeof(float)));
    if (dmin_j)   M7_CUDA_CHECK(gpu_dev_malloc(&d_dmin,   perj_cnt * sizeof(int)));
    if (n_windows > grid) {
        M7_CUDA_CHECK(gpu_dev_malloc(&d_next, sizeof(int)));
        M7_CUDA_CHECK(cudaMemset(d_next, 0, sizeof(int)));
    }

    GPU_Null3 n3 = {};
    if (n3_cfg && n3_cfg->enabled) {
        n3 = *n3_cfg;
        n3.act = NULL; n3.cells = NULL; n3.cell_count = NULL; n3.cell_room = 0;
        M7_CUDA_CHECK(gpu_dev_malloc(&n3.act, (size_t)grid * (size_t)W1 * 4 * sizeof(float)));
    }
#ifdef CALIB_RECORDS
    if (n3_cfg && n3_cfg->h_cells && n3_cfg->h_cell_count) {
        long room = (long)n3_cfg->cell_cap - (long)*n3_cfg->h_cell_count;
        if (room < 0) room = 0;
        M7_CUDA_CHECK(gpu_dev_malloc(&n3.cells, (size_t)(room > 0 ? room : 1) * 4 * sizeof(int)));
        M7_CUDA_CHECK(gpu_dev_malloc(&n3.cell_count, sizeof(int)));
        M7_CUDA_CHECK(cudaMemset(n3.cell_count, 0, sizeof(int)));
        n3.cell_room     = (int)room;
        n3.cell_cut      = n3_cfg->cell_cut;
        n3.cell_win_base = n3_cfg->cell_win_base;
        n3.cell_records  = n3_cfg->cell_records;
        n3.cell_margin   = n3_cfg->cell_margin;
    }
#endif

    M7_CUDA_CHECK(cudaMemcpy(d_dsq, h_dsq, (size_t)total_res, cudaMemcpyHostToDevice));
    M7_CUDA_CHECK(cudaMemcpy(d_off, h_off, (size_t)n_windows * sizeof(int64_t), cudaMemcpyHostToDevice));
    M7_CUDA_CHECK(cudaMemcpy(d_i0,  h_i0,  (size_t)n_windows * sizeof(int64_t), cudaMemcpyHostToDevice));
    M7_CUDA_CHECK(cudaMemcpy(d_j0,  h_j0,  (size_t)n_windows * sizeof(int64_t), cudaMemcpyHostToDevice));

    M7CMDesc cm = {};
    cm.M = dev->M; cm.W = dev->W; cm.abc_Kp = dev->abc_Kp;
    cm.el_selfsc = dev->el_selfsc; cm.has_local_begins = dev->has_local_begins; cm.n_begl = dev->n_begl;
    cm.sttype = dev->d_sttype; cm.stid = dev->d_stid; cm.cfirst = dev->d_cfirst; cm.cnum = dev->d_cnum;
    cm.emitmode = dev->d_emitmode; cm.sd = dev->d_sd; cm.sdr = dev->d_sdr;
    cm.tsc = dev->d_tsc; cm.oesc = dev->d_oesc; cm.oesc_offset = dev->d_oesc_offset;
    cm.beginsc = dev->d_beginsc; cm.endsc = dev->d_endsc; cm.begl_map = dev->d_begl_map;
    cm.dmin1 = dev->d_dmin1; cm.dmax1 = dev->d_dmax1;
    cm.begl_lo = dev->d_begl_lo; cm.begl_width = dev->d_begl_width;
    cm.ly = dev->full_layout;
    cm.plan = plan;

    cudaEvent_t ev0 = NULL, ev1 = NULL;
    int want_t = (getenv("GPU_PERF_CM_TIMING") != NULL);
    if (want_t) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    if (use192) {
        if (is_cyk) m7_cyk_kernel_512<<<grid, 512, (size_t)plan.smem_bytes>>>(
            cm, d_dsq, d_off, d_i0, d_j0, n_windows, d_snap, d_bnd, d_root, d_begl,
            d_vsc, d_bestsc, perj_stride, use_il_zero_emissions, dmin_cut, d_dmin, n3, d_next);
        else        m7_inside_kernel_512<<<grid, 512, (size_t)plan.smem_bytes>>>(
            cm, d_dsq, d_off, d_i0, d_j0, n_windows, d_snap, d_bnd, d_root, d_begl,
            d_vsc, d_bestsc, perj_stride, use_il_zero_emissions, dmin_cut, d_dmin, n3, d_next);
    } else {
        if (is_cyk) m7_cyk_kernel_256<<<grid, 256, (size_t)plan.smem_bytes>>>(
            cm, d_dsq, d_off, d_i0, d_j0, n_windows, d_snap, d_bnd, d_root, d_begl,
            d_vsc, d_bestsc, perj_stride, use_il_zero_emissions, dmin_cut, d_dmin, n3, d_next);
        else        m7_inside_kernel_256<<<grid, 256, (size_t)plan.smem_bytes>>>(
            cm, d_dsq, d_off, d_i0, d_j0, n_windows, d_snap, d_bnd, d_root, d_begl,
            d_vsc, d_bestsc, perj_stride, use_il_zero_emissions, dmin_cut, d_dmin, n3, d_next);
    }
    M7_CUDA_CHECK(cudaGetLastError());

    float kms = 0.0f;
    if (want_t) {
        cudaEventRecord(ev1);
        M7_CUDA_CHECK(cudaEventSynchronize(ev1));
        cudaEventElapsedTime(&kms, ev0, ev1);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        fprintf(stderr, "[M7_DISPATCH]\tkind=%s\tmode=%d\tJ=%d\tgrid=%d\tbs=%d\tres=%d\twin=%d\tsmem=%dB\tkernel_ms=%.3f\n",
                is_cyk ? "CYK" : "INS", use192 ? 192 : 100, plan.j_tile, grid, bs, resident, n_windows, plan.smem_bytes, kms);
    } else {
        M7_CUDA_CHECK(cudaDeviceSynchronize());
    }

    M7_CUDA_CHECK(cudaMemcpy(scores, d_vsc, (size_t)n_windows * sizeof(float), cudaMemcpyDeviceToHost));
    if (perj_cnt) M7_CUDA_CHECK(cudaMemcpy(bestsc_j, d_bestsc, perj_cnt * sizeof(float), cudaMemcpyDeviceToHost));
    if (dmin_j)   M7_CUDA_CHECK(cudaMemcpy(dmin_j,   d_dmin,   perj_cnt * sizeof(int),   cudaMemcpyDeviceToHost));
#ifdef CALIB_RECORDS
    if (n3.cells && n3_cfg && n3_cfg->h_cells && n3_cfg->h_cell_count) {
        int got = 0;
        M7_CUDA_CHECK(cudaMemcpy(&got, n3.cell_count, sizeof(int), cudaMemcpyDeviceToHost));
        int keep = got < n3.cell_room ? got : n3.cell_room;
        if (keep > 0)
            M7_CUDA_CHECK(cudaMemcpy(n3_cfg->h_cells + 4 * (size_t)*n3_cfg->h_cell_count,
                                     n3.cells, (size_t)keep * 4 * sizeof(int), cudaMemcpyDeviceToHost));
        *n3_cfg->h_cell_count += got;
        gpu_dev_free(n3.cells);
        gpu_dev_free(n3.cell_count);
    }
#endif

    gpu_dev_free(d_dsq); gpu_dev_free(d_off); gpu_dev_free(d_i0); gpu_dev_free(d_j0);
    gpu_dev_free(d_snap); gpu_dev_free(d_bnd); gpu_dev_free(d_root); gpu_dev_free(d_begl);
    gpu_dev_free(d_vsc); gpu_dev_free(d_bestsc); gpu_dev_free(d_dmin); gpu_dev_free(d_next);
    gpu_dev_free(n3.act);
    free(h_dsq); free(h_off); free(h_i0); free(h_j0);
    return 0;
}
