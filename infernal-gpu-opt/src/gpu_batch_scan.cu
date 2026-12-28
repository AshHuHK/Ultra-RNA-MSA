/*
 * gpu_batch_scan.cu — Host-side batch dispatch for GPU CYK scanning.
 *
 * Collects a batch of sequence windows, uploads them, launches the
 * CYK kernel, and retrieves per-window scores.
 */

#include <cuda_runtime.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gpu_types.h"
#include "gpu_arena.h"

extern "C" int gpu_m7_enabled(void);
extern "C" int gpu_m7_enabled_for(int is_cyk);
extern "C" int gpu_m7_resident_blocks(const GPU_CM_Device *dev, int is_cyk);
extern "C" int gpu_m7_scan_perj(
    const GPU_CM_Device *dev, int is_cyk,
    const GPU_Window *windows, int n_windows,
    float *scores, float *bestsc_j, int perj_stride,
    float dmin_cut, int *dmin_j, const GPU_Null3 *n3_cfg,
    int use_il_zero_emissions);

extern "C" int gpu_m8_enabled(void);
extern "C" int gpu_m8_resident_windows(const GPU_CM_Device *dev);
extern "C" int gpu_m8_cyk_scan_perj(
    const GPU_CM_Device *dev, float *ws_alpha, float *ws_begl, int ws_slots,
    const GPU_Window *windows, int n_windows,
    float *scores, float *bestsc_j, int perj_stride,
    float dmin_cut, int *dmin_j, const GPU_Null3 *n3_cfg,
    int use_il_zero_emissions);

extern "C" int gpu_m5_enabled(void);
extern "C" int gpu_m5_resident_blocks(const GPU_CM_Device *dev, int is_cyk, int bs);
extern "C" cudaError_t gpu_m5_launch(
    const GPU_CM_Device *dev, int is_cyk, int grid, int bs,
    const uint8_t *d_dsq_batch, const int64_t *d_dsq_offset,
    const int64_t *d_win_i0, const int64_t *d_win_j0, int n_windows,
    float *d_alpha, float *d_alpha_begl,
    float *d_vsc_root, float *d_bestsc_j, int perj_stride,
    int use_il_zero_emissions, float dmin_cut, int *d_dmin_j,
    GPU_Null3 n3, int *d_next_win, unsigned long long *d_prof,
    float *out_kernel_ms);

extern "C" int gpu_simt32_scan_perj(
    const GPU_CM_Device *dev, int is_cyk,
    const GPU_Window *windows, int n_windows,
    float *scores, float *bestsc_j, int perj_stride,
    float dmin_cut, int *dmin_j, const GPU_Null3 *n3_cfg,
    int use_il_zero);

static int simt32_min_windows(void) {
    const char *e = getenv("GPU_SIMT32_MIN_WIN");
    if (e) {
        int v = atoi(e);
        return (v < 0) ? INT_MAX : v;
    }
    return INT_MAX; /* opt-in only; intra-window SMEM/L2 path is default */
}

/* Declared in cyk_kernel.cu */
extern __global__ void
cyk_scan_kernel(
    int cm_M, int cm_W, int cm_abc_Kp, float cm_el_selfsc,
    int cm_has_local_begins, int cm_n_begl,
    const int8_t *d_sttype, const int8_t *d_stid,
    const int *d_cfirst, const int *d_cnum,
    const int *d_emitmode, const int *d_sd, const int *d_sdr,
    const float *d_tsc, const float *d_oesc, const int *d_oesc_offset,
    const float *d_beginsc, const float *d_init_sc, const int *d_begl_map,
    const int *d_dmin1, const int *d_dmax1,
    const uint8_t *d_dsq_batch, const int64_t *d_dsq_offset,
    const int64_t *d_win_i0, const int64_t *d_win_j0,
    int n_windows,
    float *d_alpha, float *d_alpha_begl,
    float *d_vsc_root
);

#define DP_DECL_PARAMS \
    int cm_M, int cm_W, int cm_abc_Kp, float cm_el_selfsc, \
    int cm_has_local_begins, int cm_n_begl, \
    const int8_t *d_sttype, const int8_t *d_stid, \
    const int *d_cfirst, const int *d_cnum, \
    const int *d_emitmode, const int *d_sd, const int *d_sdr, \
    const float *d_tsc, const float *d_oesc, const int *d_oesc_offset, \
    const float *d_beginsc, const float *d_endsc, const int *d_begl_map, \
    const int *d_dmin1, const int *d_dmax1, \
    const uint8_t *d_dsq_batch, const int64_t *d_dsq_offset, \
    const int64_t *d_win_i0, const int64_t *d_win_j0, int n_windows, \
    float *d_alpha, float *d_alpha_begl, float *d_vsc_root, \
    float *d_bestsc_j, int perj_stride, float *d_alpha0_jd, int alpha0_dstride, \
    int use_il_zero_emissions, int begl_packed_width, \
    const int *d_begl_offsets, const int *d_begl_lo, const int *d_begl_width, \
    GPU_LevelSched sched, float dmin_cut, int *d_dmin_j, GPU_Null3 n3, GPU_DPLayout ly, \
    int *d_next_win, unsigned long long *d_prof

extern __global__ void inside_scan_kernel(DP_DECL_PARAMS);
extern __global__ void cyk_fast_scan_kernel(DP_DECL_PARAMS);
extern __global__ void inside_scan_kernel_full(DP_DECL_PARAMS);
extern __global__ void cyk_fast_scan_kernel_full(DP_DECL_PARAMS);
extern __global__ void inside_scan_kernel_full_256(DP_DECL_PARAMS);
extern __global__ void cyk_fast_scan_kernel_full_256(DP_DECL_PARAMS);
extern __global__ void inside_scan_kernel_full_wide(DP_DECL_PARAMS);
extern __global__ void cyk_fast_scan_kernel_full_wide(DP_DECL_PARAMS);

typedef decltype(&inside_scan_kernel) dp_kernel_t;
static dp_kernel_t inside_kernel_for(const GPU_ScanWorkspace *ws, int threads_per_block) {
    if (!ws->full_layout) return inside_scan_kernel;
    if (threads_per_block > 256) return inside_scan_kernel_full_wide;
    if (threads_per_block > 128) return inside_scan_kernel_full_256;
    return inside_scan_kernel_full;
}
static dp_kernel_t cyk_kernel_for(const GPU_ScanWorkspace *ws, int threads_per_block) {
    if (!ws->full_layout) return cyk_fast_scan_kernel;
    if (threads_per_block > 256) return cyk_fast_scan_kernel_full_wide;
    if (threads_per_block > 128) return cyk_fast_scan_kernel_full_256;
    return cyk_fast_scan_kernel_full;
}
static size_t bif_smem_bytes(const GPU_CM_Device *dev) {
    int y = (dev->sched_max_bif_y_len > 0 && dev->sched_max_bif_y_len <= 4096) ? dev->sched_max_bif_y_len : 0;
    int r = (dev->has_local_begins && dev->W + 1 <= 4096) ? (dev->W + 1) : 0;
    return (size_t)(y + r) * sizeof(float);
}
static void configure_smem_carveout(dp_kernel_t k) {
    static int done = 0;
    if (!done) {
        done = 1;
        cudaFuncSetAttribute((const void *)inside_scan_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute((const void *)cyk_fast_scan_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute((const void *)inside_scan_kernel_full, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute((const void *)cyk_fast_scan_kernel_full, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute((const void *)inside_scan_kernel_full_256, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute((const void *)cyk_fast_scan_kernel_full_256, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute((const void *)inside_scan_kernel_full_wide, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute((const void *)cyk_fast_scan_kernel_full_wide, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
    (void)k;
}
static GPU_DPLayout layout_of(const GPU_CM_Device *dev, const GPU_ScanWorkspace *ws) {
    GPU_DPLayout z = {};
    return ws->full_layout ? dev->full_layout : z;
}

/* Device NULL3 argument: copies the caller's configuration and allocates the
 * per-window composition ring (freed by release_null3). */
static int make_null3(const GPU_Null3 *cfg, int n_windows, int W, GPU_Null3 *out)
{
    *out = GPU_Null3{};
    if (!cfg || !cfg->enabled) return 0;
    *out = *cfg;
    out->act = NULL;
    out->cells = NULL; out->cell_count = NULL; out->cell_room = 0;
    if (gpu_dev_malloc(&out->act, (size_t)n_windows * (W + 1) * 4 * sizeof(float)) != cudaSuccess) return -1;
    return 0;
}

/* Root-cell emission (calibration): device buffer sized to the caller's
 * remaining room; cells_finish appends to the caller's buffer and adds the
 * number of qualifying cells to its count (above cell_cap = overflow). */
static int cells_begin(const GPU_Null3 *cfg, GPU_Null3 *n3)
{
    n3->cells = NULL; n3->cell_count = NULL; n3->cell_room = 0;
    if (!cfg || !cfg->h_cells || !cfg->h_cell_count) return 0;
    long room = (long)cfg->cell_cap - (long)*cfg->h_cell_count;
    if (room < 0) room = 0;
    if (gpu_dev_malloc(&n3->cells, (size_t)(room > 0 ? room : 1) * 4 * sizeof(int)) != cudaSuccess) return -1;
    if (gpu_dev_malloc(&n3->cell_count, sizeof(int)) != cudaSuccess) return -1;
    if (cudaMemset(n3->cell_count, 0, sizeof(int)) != cudaSuccess) return -1;
    n3->cell_room = (int)room;
    n3->cell_cut = cfg->cell_cut;
    n3->cell_win_base = cfg->cell_win_base;
    n3->cell_records = cfg->cell_records;
    n3->cell_margin = cfg->cell_margin;
    return 0;
}

static int cells_finish(const GPU_Null3 *cfg, GPU_Null3 *n3)
{
    if (!n3->cells) return 0;
    int got = 0;
    if (cudaMemcpy(&got, n3->cell_count, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    int keep = got < n3->cell_room ? got : n3->cell_room;
    if (keep > 0 && cudaMemcpy(cfg->h_cells + 4 * (size_t)*cfg->h_cell_count, n3->cells,
                               (size_t)keep * 4 * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    *cfg->h_cell_count += got;
    gpu_dev_free(n3->cells); gpu_dev_free(n3->cell_count);
    n3->cells = NULL; n3->cell_count = NULL;
    return 0;
}

/* Level schedule view for kernel launch; n_levels=0 means legacy loop. The
 * schedule is honored only by STATE_LEVEL_SCHED builds. */
static GPU_LevelSched level_sched_of(const GPU_CM_Device *dev)
{
    GPU_LevelSched s;
    s.n_levels        = dev->sched_n_levels;
    s.lvl_task_begin  = dev->d_lvl_task_begin;
    s.simple_tasks    = dev->d_simple_tasks;
    s.lvl_il_begin    = dev->d_lvl_il_begin;
    s.il_state        = dev->d_il_state;
    s.lvl_bif_begin   = dev->d_lvl_bif_begin;
    s.bif_state       = dev->d_bif_state;
    s.lvl_min_d       = dev->d_lvl_min_d;
    s.max_bif_y_len   = dev->sched_max_bif_y_len <= 4096 ? dev->sched_max_bif_y_len : 0;
    return s;
}

#define CUDA_CHECK(call) do {                                             \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                cudaGetErrorString(err));                                  \
        return -1;                                                        \
    }                                                                     \
} while(0)

/*
 * Tunable block size — default 128, override with GPU_BLOCK_SIZE env var.
 * Try 64/128/192/256 on different GPUs (A100 may prefer 256 for occupancy).
 */
static int
get_threads_per_block(void)
{
    const char *env = getenv("GPU_BLOCK_SIZE");
    if (env && strcmp(env, "auto") != 0) {
        int v = atoi(env);
        if (v == 32 || v == 64 || v == 128 || v == 192 || v == 256 || v == 512)
            return v;
        fprintf(stderr, "[gpu_batch] invalid GPU_BLOCK_SIZE=%s, using 128\n", env);
    }
    return 128;
}

static int
get_adaptive_threads_per_block(int n_windows, int full_layout)
{
    const char *env = getenv("GPU_BLOCK_SIZE");
    if (env && strcmp(env, "auto") != 0) {
        int v = atoi(env);
        if (v == 32 || v == 64 || v == 128 || v == 192 || v == 256 || v == 512)
            return v;
    }
    int dev = 0;
    static int num_sms = -1;
    if (num_sms < 0) {
        cudaDeviceProp prop;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            num_sms = prop.multiProcessorCount;
        else
            num_sms = 132;
    }
    if (full_layout && n_windows <= 2 * num_sms) return 512;
    if (full_layout && n_windows <= 4 * num_sms) return 256;
    return 128;
}

/* Safe for the public digital-sequence API as well as FASTA-based callers.
 * A model with a nonzero IL score or a batch containing gap/nonresidue codes
 * takes the original implementation. Sentinels are not sequence residues. */
static int il_zero_enabled(const GPU_CM_Device *dev, const GPU_Window *windows, int n_windows)
{
#ifdef IL_ZERO_EMISSION_SCAN
    if (!dev->il_nucleotide_emissions_zero || getenv("GPU_DISABLE_IL_ZERO")) return 0;
    for (int w = 0; w < n_windows; ++w) {
        for (int64_t j = windows[w].i0; j <= windows[w].j0; ++j) {
            uint8_t code = windows[w].dsq[j];
            if (code > 15 || code == 4) return 0;
        }
    }
    return 1;
#else
    return 0;
#endif
}

/* Blocks of inside_scan_kernel that can be resident at once on the current
 * device at the configured block size (occupancy x SM count). The scanner uses
 * it to size tiles so a model's tiles fill whole waves. */
int gpu_dp_resident_blocks(int cyk);
int gpu_dp_resident_blocks_dev(const GPU_CM_Device *dev, int cyk);

int
gpu_inside_resident_blocks(void)
{
    return gpu_dp_resident_blocks(0);
}

int
gpu_dp_resident_blocks_dev(const GPU_CM_Device *dev, int cyk)
{
    if (cyk && gpu_m8_enabled() && dev && dev->d_m5_fused_tasks) {
        int r = gpu_m8_resident_windows(dev);
        if (r > 0) return r;
    }
    if (gpu_m7_enabled_for(cyk) && dev && dev->m7_plan) {
        int r = gpu_m7_resident_blocks(dev, cyk);
        if (r > 0) return r;
    }
    int bs = get_threads_per_block();
    if (gpu_m5_enabled() && dev && dev->d_m5_fused_tasks) {
        int r = gpu_m5_resident_blocks(dev, cyk, bs);
        if (r > 0) return r;
    }
    int dev_id = 0, per_sm = 0;
    cudaDeviceProp prop;
    if (cudaGetDevice(&dev_id) != cudaSuccess || cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess)
        return 0;
    dp_kernel_t k = cyk
        ? ((bs > 256) ? cyk_fast_scan_kernel_full_wide : (bs > 128 ? cyk_fast_scan_kernel_full_256 : cyk_fast_scan_kernel_full))
        : ((bs > 256) ? inside_scan_kernel_full_wide   : (bs > 128 ? inside_scan_kernel_full_256   : inside_scan_kernel_full));
    configure_smem_carveout(k);
    size_t smem = dev ? bif_smem_bytes(dev) : 0;
    cudaError_t rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, bs, smem);
    if (rc != cudaSuccess)
        return 0;
    return per_sm * prop.multiProcessorCount;
}

int
gpu_dp_resident_blocks(int cyk)
{
    return gpu_dp_resident_blocks_dev(NULL, cyk);
}

/* Internal: dispatch exactly n_windows (must be <= ws->max_batch) */
static int
gpu_batch_cyk_scan_single(
    const GPU_CM_Device     *dev,
    GPU_ScanWorkspace       *ws,
    const GPU_Window        *windows,
    int                      n_windows,
    float                   *scores
)
{
    if (n_windows <= 0) return 0;

    /* ── Step 1: Concatenate sequences and build offset/position arrays ── */
    int64_t total_residues = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        total_residues += L + 2;
    }

    uint8_t *h_dsq_batch = (uint8_t *)calloc(total_residues, sizeof(uint8_t));
    int64_t *h_dsq_offset = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_i0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_j0     = (int64_t *)malloc(n_windows * sizeof(int64_t));

    int64_t off = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        h_dsq_offset[i] = off;
        memcpy(h_dsq_batch + off, windows[i].dsq + windows[i].i0 - 1, (L + 2) * sizeof(uint8_t));
        h_win_i0[i] = 1;
        h_win_j0[i] = L;
        off += L + 2;
    }

    /* ── Step 2: Upload batch data to device ── */
    uint8_t *d_dsq_batch;
    int64_t *d_dsq_offset, *d_win_i0, *d_win_j0;

    CUDA_CHECK(gpu_dev_malloc(&d_dsq_batch,  total_residues * sizeof(uint8_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_offset, n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_i0,     n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_j0,     n_windows * sizeof(int64_t)));

    CUDA_CHECK(cudaMemcpy(d_dsq_batch,  h_dsq_batch,  total_residues * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsq_offset, h_dsq_offset, n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_i0,     h_win_i0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_j0,     h_win_j0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));

    /* ── Step 3: Launch kernel ── */
    int threads_per_block = get_threads_per_block();
    int blocks = n_windows;

    cyk_scan_kernel<<<blocks, threads_per_block>>>(
        dev->M, dev->W, dev->abc_Kp, dev->el_selfsc,
        dev->has_local_begins, dev->n_begl,
        dev->d_sttype, dev->d_stid, dev->d_cfirst, dev->d_cnum,
        dev->d_emitmode, dev->d_sd, dev->d_sdr,
        dev->d_tsc, dev->d_oesc, dev->d_oesc_offset,
        dev->d_beginsc, dev->d_init_sc, dev->d_begl_map,
        dev->d_dmin1, dev->d_dmax1,
        d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0,
        n_windows,
        ws->d_alpha, ws->d_alpha_begl,
        ws->d_vsc_root
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ── Step 4: Retrieve results ── */
    CUDA_CHECK(cudaMemcpy(scores, ws->d_vsc_root, n_windows * sizeof(float), cudaMemcpyDeviceToHost));

    /* ── Cleanup batch-specific device memory ── */
    gpu_dev_free(d_dsq_batch);
    gpu_dev_free(d_dsq_offset);
    gpu_dev_free(d_win_i0);
    gpu_dev_free(d_win_j0);
    free(h_dsq_batch);
    free(h_dsq_offset);
    free(h_win_i0);
    free(h_win_j0);

    return 0;
}

/*
 * gpu_batch_cyk_scan()
 *
 * Run CYK scan on a batch of windows using a single CM.
 * If n_windows > ws->max_batch, automatically splits into sub-batches.
 *
 * Inputs:
 *   dev       — CM already uploaded to device
 *   ws        — pre-allocated scan workspace
 *   windows   — array of window descriptors (host)
 *   n_windows — number of windows (any size; auto-split if > max_batch)
 *
 * Outputs:
 *   scores    — [n_windows] best CYK score per window (host, caller-allocated)
 *
 * Returns 0 on success, -1 on error.
 */
int
gpu_batch_cyk_scan(
    const GPU_CM_Device     *dev,
    GPU_ScanWorkspace       *ws,
    const GPU_Window        *windows,
    int                      n_windows,
    float                   *scores
)
{
    if (ws->begl_packed_width > 0 || ws->full_layout) {
        fprintf(stderr, "[gpu_batch] packed workspace is not supported by the legacy CYK kernel\n");
        return -1;
    }
    if (n_windows <= 0) return 0;

    int max_b = ws->max_batch;
    if (n_windows <= max_b) {
        return gpu_batch_cyk_scan_single(dev, ws, windows, n_windows, scores);
    }

    /* Auto-split into sub-batches */
    int n_batches = (n_windows + max_b - 1) / max_b;
    fprintf(stderr, "[gpu_batch] auto-splitting %d windows into %d sub-batches of <=%d\n",
            n_windows, n_batches, max_b);

    for (int b = 0; b < n_batches; b++) {
        int start = b * max_b;
        int count = (start + max_b <= n_windows) ? max_b : (n_windows - start);
        int rc = gpu_batch_cyk_scan_single(dev, ws, windows + start, count, scores + start);
        if (rc != 0) return rc;
    }
    return 0;
}


/* ===================================================================
 *  Inside Algorithm — batch GPU scan
 * =================================================================== */

static int
gpu_batch_inside_scan_single(
    const GPU_CM_Device     *dev,
    GPU_ScanWorkspace       *ws,
    const GPU_Window        *windows,
    int                      n_windows,
    float                   *scores
)
{
    if (n_windows <= 0) return 0;

    int64_t total_residues = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        total_residues += L + 2;
    }

    uint8_t *h_dsq_batch = (uint8_t *)calloc(total_residues, sizeof(uint8_t));
    int64_t *h_dsq_offset = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_i0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_j0     = (int64_t *)malloc(n_windows * sizeof(int64_t));

    int64_t off = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        h_dsq_offset[i] = off;
        memcpy(h_dsq_batch + off, windows[i].dsq + windows[i].i0 - 1, (L + 2) * sizeof(uint8_t));
        h_win_i0[i] = 1;
        h_win_j0[i] = L;
        off += L + 2;
    }

    uint8_t *d_dsq_batch;
    int64_t *d_dsq_offset, *d_win_i0, *d_win_j0;

    CUDA_CHECK(gpu_dev_malloc(&d_dsq_batch,  total_residues * sizeof(uint8_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_offset, n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_i0,     n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_j0,     n_windows * sizeof(int64_t)));

    CUDA_CHECK(cudaMemcpy(d_dsq_batch,  h_dsq_batch,  total_residues * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsq_offset, h_dsq_offset, n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_i0,     h_win_i0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_j0,     h_win_j0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));

    int threads_per_block = get_adaptive_threads_per_block(n_windows, ws->full_layout);
    int grid = n_windows < ws->max_batch ? n_windows : ws->max_batch;
    int *d_next_win = NULL;
    float *d_vsc_out = ws->d_vsc_root;
    if (n_windows > ws->max_batch) {
        CUDA_CHECK(gpu_dev_malloc(&d_next_win, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_next_win, 0, sizeof(int)));
        CUDA_CHECK(gpu_dev_malloc(&d_vsc_out, (size_t)n_windows * sizeof(float)));
    }
    dp_kernel_t kfn = inside_kernel_for(ws, threads_per_block);
    configure_smem_carveout(kfn);

    kfn<<<grid, threads_per_block, bif_smem_bytes(dev)>>>(
        dev->M, dev->W, dev->abc_Kp, dev->el_selfsc,
        dev->has_local_begins, dev->n_begl,
        dev->d_sttype, dev->d_stid, dev->d_cfirst, dev->d_cnum,
        dev->d_emitmode, dev->d_sd, dev->d_sdr,
        dev->d_tsc, dev->d_oesc, dev->d_oesc_offset,
        dev->d_beginsc, dev->d_endsc, dev->d_begl_map,
        dev->d_dmin1, dev->d_dmax1,
        d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0,
        n_windows,
        ws->d_alpha, ws->d_alpha_begl,
        d_vsc_out,
        NULL, 0,
        NULL, 0,
        il_zero_enabled(dev, windows, n_windows),
        ws->begl_packed_width, dev->d_begl_offsets, dev->d_begl_lo, dev->d_begl_width,
        level_sched_of(dev), 0.0f, NULL, GPU_Null3{}, layout_of(dev, ws), d_next_win, NULL
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(scores, d_vsc_out, n_windows * sizeof(float), cudaMemcpyDeviceToHost));
    if (d_next_win) { gpu_dev_free(d_next_win); gpu_dev_free(d_vsc_out); }

    gpu_dev_free(d_dsq_batch);
    gpu_dev_free(d_dsq_offset);
    gpu_dev_free(d_win_i0);
    gpu_dev_free(d_win_j0);
    free(h_dsq_batch);
    free(h_dsq_offset);
    free(h_win_i0);
    free(h_win_j0);

    return 0;
}

int
gpu_batch_inside_scan(
    const GPU_CM_Device     *dev,
    GPU_ScanWorkspace       *ws,
    const GPU_Window        *windows,
    int                      n_windows,
    float                   *scores
)
{
    if (n_windows <= 0) return 0;

    int max_b = ws->max_batch;
    if (n_windows <= max_b) {
        return gpu_batch_inside_scan_single(dev, ws, windows, n_windows, scores);
    }

    int n_batches = (n_windows + max_b - 1) / max_b;
    fprintf(stderr, "[gpu_batch_inside] auto-splitting %d windows into %d sub-batches of <=%d\n",
            n_windows, n_batches, max_b);

    for (int b = 0; b < n_batches; b++) {
        int start = b * max_b;
        int count = (start + max_b <= n_windows) ? max_b : (n_windows - start);
        int rc = gpu_batch_inside_scan_single(dev, ws, windows + start, count, scores + start);
        if (rc != 0) return rc;
    }
    return 0;
}


/* ===================================================================
 *  Inside Algorithm — batch GPU scan WITH per-end-position output.
 *
 *  For cmcalibrate-style E-value calibration: in addition to the per-window
 *  max Inside score, return bestsc[j] for every end position j of every
 *  window (the exact per-j input to cmcalibrate's gamma semi-HMM hit
 *  resolver). All windows must have the SAME length perj_stride.
 *  `bestsc_j` must be caller-allocated, size n_windows*perj_stride floats.
 * =================================================================== */

static int
gpu_batch_inside_scan_perj_single(
    const GPU_CM_Device *dev, GPU_ScanWorkspace *ws,
    const GPU_Window *windows, int n_windows,
    float *scores, float *bestsc_j, int perj_stride, const GPU_Null3 *n3_cfg)
{
    if (n_windows <= 0) return 0;

    int64_t total_residues = 0;
    for (int i = 0; i < n_windows; i++)
        total_residues += (windows[i].j0 - windows[i].i0 + 1) + 2;

    uint8_t *h_dsq_batch  = (uint8_t *)calloc(total_residues, sizeof(uint8_t));
    int64_t *h_dsq_offset = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_i0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_j0     = (int64_t *)malloc(n_windows * sizeof(int64_t));

    int64_t off = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        h_dsq_offset[i] = off;
        memcpy(h_dsq_batch + off, windows[i].dsq + windows[i].i0 - 1, (L + 2) * sizeof(uint8_t));
        h_win_i0[i] = 1; h_win_j0[i] = L; off += L + 2;
    }

    uint8_t *d_dsq_batch; int64_t *d_dsq_offset, *d_win_i0, *d_win_j0;
    float   *d_bestsc_j;
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_batch,  total_residues * sizeof(uint8_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_offset, n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_i0,     n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_j0,     n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_bestsc_j,   (size_t)n_windows * perj_stride * sizeof(float)));
    int grid = n_windows < ws->max_batch ? n_windows : ws->max_batch;
    int *d_next_win = NULL;
    float *d_vsc_out = ws->d_vsc_root;
    if (n_windows > ws->max_batch) {
        CUDA_CHECK(gpu_dev_malloc(&d_next_win, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_next_win, 0, sizeof(int)));
        CUDA_CHECK(gpu_dev_malloc(&d_vsc_out, (size_t)n_windows * sizeof(float)));
    }
    GPU_Null3 n3;
    CUDA_CHECK(make_null3(n3_cfg, grid, dev->W, &n3) == 0 ? cudaSuccess : cudaErrorMemoryAllocation);
    CUDA_CHECK(cells_begin(n3_cfg, &n3) == 0 ? cudaSuccess : cudaErrorMemoryAllocation);

    CUDA_CHECK(cudaMemcpy(d_dsq_batch,  h_dsq_batch,  total_residues * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsq_offset, h_dsq_offset, n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_i0,     h_win_i0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_j0,     h_win_j0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));

    int threads_per_block = get_adaptive_threads_per_block(n_windows, ws->full_layout);
    unsigned long long *d_prof = NULL;
    if (getenv("GPU_CLOCK_PROF")) {
        CUDA_CHECK(gpu_dev_malloc(&d_prof, 5 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_prof, 0, 5 * sizeof(unsigned long long)));
    }
#ifdef CALIB_RECORDS
    int use_m5 = (ws->full_layout && gpu_m5_enabled() && dev->d_m5_fused_tasks);
#else
    int use_m5 = (ws->full_layout && gpu_m5_enabled() && dev->d_m5_fused_tasks && !n3.cells);
#endif
    if (use_m5) {
        float kms = 0.0f;
        int want_t = (getenv("GPU_PERF_CM_TIMING") != NULL);
        CUDA_CHECK(gpu_m5_launch(
            dev, 0, grid, threads_per_block,
            d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0, n_windows,
            ws->d_alpha, ws->d_alpha_begl, d_vsc_out, d_bestsc_j, perj_stride,
            il_zero_enabled(dev, windows, n_windows), 0.0f, NULL, n3, d_next_win, d_prof,
            want_t ? &kms : NULL));
        if (want_t) {
            int res_b = gpu_m5_resident_blocks(dev, 0, threads_per_block);
            fprintf(stderr, "[M5_DISPATCH]\tkind=INS\tgrid=%d\tbs=%d\tres=%d\twin=%d\tkernel_ms=%.3f\n",
                    grid, threads_per_block, res_b, n_windows, kms);
        }
    } else {
        dp_kernel_t kfn = inside_kernel_for(ws, threads_per_block);
        configure_smem_carveout(kfn);
        kfn<<<grid, threads_per_block, bif_smem_bytes(dev)>>>(
            dev->M, dev->W, dev->abc_Kp, dev->el_selfsc,
            dev->has_local_begins, dev->n_begl,
            dev->d_sttype, dev->d_stid, dev->d_cfirst, dev->d_cnum,
            dev->d_emitmode, dev->d_sd, dev->d_sdr,
            dev->d_tsc, dev->d_oesc, dev->d_oesc_offset,
            dev->d_beginsc, dev->d_endsc, dev->d_begl_map,
            dev->d_dmin1, dev->d_dmax1,
            d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0,
            n_windows,
            ws->d_alpha, ws->d_alpha_begl,
            d_vsc_out,
            d_bestsc_j, perj_stride,
            NULL, 0, il_zero_enabled(dev, windows, n_windows),
            ws->begl_packed_width, dev->d_begl_offsets, dev->d_begl_lo, dev->d_begl_width,
            level_sched_of(dev), 0.0f, NULL, n3, layout_of(dev, ws), d_next_win, d_prof);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (d_prof) {
        unsigned long long hp[5] = {};
        cudaMemcpy(hp, d_prof, sizeof(hp), cudaMemcpyDeviceToHost);
        double tot = (double)(hp[0] + hp[1] + hp[2] + hp[3] + hp[4]);
        if (tot > 0.0)
            fprintf(stderr, "[CLOCK_PROF]\tkind=INS\tgrid=%d\tbs=%d\tinit=%.1f%%\tsimple=%.1f%%\til=%.1f%%\tbif=%.1f%%\troot=%.1f%%\n",
                    grid, threads_per_block, 100.0*hp[0]/tot, 100.0*hp[1]/tot, 100.0*hp[2]/tot, 100.0*hp[3]/tot, 100.0*hp[4]/tot);
        gpu_dev_free(d_prof);
    }

    CUDA_CHECK(cudaMemcpy(scores, d_vsc_out, n_windows * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(bestsc_j, d_bestsc_j,
                          (size_t)n_windows * perj_stride * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cells_finish(n3_cfg, &n3) == 0 ? cudaSuccess : cudaErrorUnknown);

    if (d_next_win) { gpu_dev_free(d_next_win); gpu_dev_free(d_vsc_out); }
    gpu_dev_free(d_dsq_batch); gpu_dev_free(d_dsq_offset); gpu_dev_free(d_win_i0);
    gpu_dev_free(d_win_j0); gpu_dev_free(d_bestsc_j);
    gpu_dev_free(n3.act);
    free(h_dsq_batch); free(h_dsq_offset); free(h_win_i0); free(h_win_j0);
    return 0;
}

int
gpu_batch_inside_scan_perj(
    const GPU_CM_Device *dev, GPU_ScanWorkspace *ws,
    const GPU_Window *windows, int n_windows,
    float *scores, float *bestsc_j, int perj_stride, const GPU_Null3 *n3)
{
    if (n_windows <= 0) return 0;
    /* Persistent pool handles arbitrary n_windows with ws->max_batch workspace slots;
     * only split if per-j output buffer would exceed 2 GiB. */
    size_t per_win_out = (size_t)perj_stride * sizeof(float);
    int max_chunk = per_win_out ? (int)((2ULL << 30) / per_win_out) : n_windows;
    if (max_chunk < ws->max_batch) max_chunk = ws->max_batch;
    if (n_windows <= max_chunk) {
#ifdef CALIB_RECORDS
        if (ws->full_layout && gpu_m7_enabled_for(0) && dev->m7_plan) {
#else
        if (ws->full_layout && gpu_m7_enabled_for(0) && dev->m7_plan && (!n3 || !n3->h_cells)) {
#endif
            int rc7 = gpu_m7_scan_perj(dev, 0, windows, n_windows, scores, bestsc_j,
                                       perj_stride, 0.0f, NULL, n3, il_zero_enabled(dev, windows, n_windows));
            if (rc7 == 0) return 0;
            if (rc7 != -2) return rc7;
        }
        if (ws->full_layout && (!n3 || !n3->h_cells) && n_windows >= simt32_min_windows()) {
            int rc32 = gpu_simt32_scan_perj(dev, 0, windows, n_windows, scores, bestsc_j,
                                            perj_stride, 0.0f, NULL, n3, il_zero_enabled(dev, windows, n_windows));
            if (rc32 == 0) return 0;
            if (rc32 != -2) return rc32;
        }
        return gpu_batch_inside_scan_perj_single(dev, ws, windows, n_windows,
                                                 scores, bestsc_j, perj_stride, n3);
    }
    int n_batches = (n_windows + max_chunk - 1) / max_chunk;
    for (int b = 0; b < n_batches; b++) {
        int start = b * max_chunk;
        int count = (start + max_chunk <= n_windows) ? max_chunk : (n_windows - start);
        GPU_Null3 sub; const GPU_Null3 *subp = n3;
        if (n3) { sub = *n3; sub.cell_win_base = n3->cell_win_base + start; subp = &sub; }
#ifdef CALIB_RECORDS
        if (ws->full_layout && gpu_m7_enabled_for(0) && dev->m7_plan) {
#else
        if (ws->full_layout && gpu_m7_enabled_for(0) && dev->m7_plan && (!subp || !subp->h_cells)) {
#endif
            int rc7 = gpu_m7_scan_perj(dev, 0, windows + start, count, scores + start,
                                       bestsc_j + (size_t)start * perj_stride,
                                       perj_stride, 0.0f, NULL, subp, il_zero_enabled(dev, windows + start, count));
            if (rc7 == 0) continue;
            if (rc7 != -2) return rc7;
        }
        if (ws->full_layout && (!subp || !subp->h_cells) && count >= simt32_min_windows()) {
            int rc32 = gpu_simt32_scan_perj(dev, 0, windows + start, count, scores + start,
                                            bestsc_j + (size_t)start * perj_stride,
                                            perj_stride, 0.0f, NULL, subp, il_zero_enabled(dev, windows + start, count));
            if (rc32 == 0) continue;
            if (rc32 != -2) return rc32;
        }
        int rc = gpu_batch_inside_scan_perj_single(
            dev, ws, windows + start, count,
            scores + start, bestsc_j + (size_t)start * perj_stride, perj_stride, subp);
        if (rc != 0) return rc;
    }
    return 0;
}


/* ===================================================================
 *  Inside scan emitting the FULL per-(j,d) root score matrix alpha0[j][d]
 *  (cmcalibrate's per-length bestsc[d] for ALL d), so the exact gamma
 *  semi-HMM hit resolver can run on the host. All windows MUST be the same
 *  length == perj_stride. alpha0_jd is caller-allocated:
 *      n_windows * perj_stride * alpha0_dstride  floats,
 *  indexed [(win*perj_stride + (j-1))*alpha0_dstride + d].
 *  Memory-heavy: process in modest batches (caller controls n_windows).
 * =================================================================== */
static int
gpu_batch_inside_scan_alpha0_single(
    const GPU_CM_Device *dev, GPU_ScanWorkspace *ws,
    const GPU_Window *windows, int n_windows,
    float *scores, float *alpha0_jd, int perj_stride, int alpha0_dstride)
{
    if (n_windows <= 0) return 0;
    int64_t total_residues = 0;
    for (int i = 0; i < n_windows; i++)
        total_residues += (windows[i].j0 - windows[i].i0 + 1) + 2;

    uint8_t *h_dsq_batch  = (uint8_t *)calloc(total_residues, sizeof(uint8_t));
    int64_t *h_dsq_offset = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_i0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_j0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t off = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        h_dsq_offset[i] = off;
        memcpy(h_dsq_batch + off, windows[i].dsq + windows[i].i0 - 1, (L + 2) * sizeof(uint8_t));
        h_win_i0[i] = 1; h_win_j0[i] = L; off += L + 2;
    }

    uint8_t *d_dsq_batch; int64_t *d_dsq_offset, *d_win_i0, *d_win_j0;
    float   *d_alpha0_jd;
    size_t  a0_count = (size_t)n_windows * perj_stride * alpha0_dstride;
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_batch,  total_residues * sizeof(uint8_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_offset, n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_i0,     n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_j0,     n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_alpha0_jd,  a0_count * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_dsq_batch,  h_dsq_batch,  total_residues * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsq_offset, h_dsq_offset, n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_i0,     h_win_i0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_j0,     h_win_j0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));

    int threads_per_block = get_adaptive_threads_per_block(n_windows, ws->full_layout);
    dp_kernel_t kfn = inside_kernel_for(ws, threads_per_block);
    configure_smem_carveout(kfn);
    kfn<<<n_windows, threads_per_block, bif_smem_bytes(dev)>>>(
        dev->M, dev->W, dev->abc_Kp, dev->el_selfsc,
        dev->has_local_begins, dev->n_begl,
        dev->d_sttype, dev->d_stid, dev->d_cfirst, dev->d_cnum,
        dev->d_emitmode, dev->d_sd, dev->d_sdr,
        dev->d_tsc, dev->d_oesc, dev->d_oesc_offset,
        dev->d_beginsc, dev->d_endsc, dev->d_begl_map,
        dev->d_dmin1, dev->d_dmax1,
        d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0,
        n_windows,
        ws->d_alpha, ws->d_alpha_begl,
        ws->d_vsc_root,
        NULL, perj_stride,
        d_alpha0_jd, alpha0_dstride, il_zero_enabled(dev, windows, n_windows),
        ws->begl_packed_width, dev->d_begl_offsets, dev->d_begl_lo, dev->d_begl_width,
        level_sched_of(dev), 0.0f, NULL, GPU_Null3{}, layout_of(dev, ws), NULL, NULL);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(scores, ws->d_vsc_root, n_windows * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(alpha0_jd, d_alpha0_jd, a0_count * sizeof(float), cudaMemcpyDeviceToHost));

    gpu_dev_free(d_dsq_batch); gpu_dev_free(d_dsq_offset); gpu_dev_free(d_win_i0);
    gpu_dev_free(d_win_j0); gpu_dev_free(d_alpha0_jd);
    free(h_dsq_batch); free(h_dsq_offset); free(h_win_i0); free(h_win_j0);
    return 0;
}

int
gpu_batch_inside_scan_alpha0(
    const GPU_CM_Device *dev, GPU_ScanWorkspace *ws,
    const GPU_Window *windows, int n_windows,
    float *scores, float *alpha0_jd, int perj_stride, int alpha0_dstride)
{
    /* Caller is responsible for keeping n_windows small enough that the alpha0
     * buffer + workspace fit in GPU memory; we process exactly n_windows here. */
    return gpu_batch_inside_scan_alpha0_single(dev, ws, windows, n_windows,
                                               scores, alpha0_jd, perj_stride, alpha0_dstride);
}


/* ===================================================================
 *  E-value computation from Inside scores
 * =================================================================== */

float
gpu_evalue_from_score(float score, const GPU_EvalueParams *evp,
                      int64_t db_residues, int n_models)
{
    if (!evp->is_valid) return -1.0f;
    if (score < evp->mu) return (float)db_residues;

    /*
     * Infernal E-value formula (cmscan.c + stats.c + cm_tophits.c):
     *   pvalue = exp(-lambda * (score - mu_extrap))        [esl_exp_surv]
     *   Z      = n_models * db_residues * 2  (both strands)
     *   eZ     = (Z / calibration_db) * nrandhits          [cur_eff_dbsize]
     *   E      = pvalue * eZ
     *
     * Infernal multiplies Z by 2 for
     * the two strands it searches (`cfg->Z *= 2`, cmsearch.c:2458 / cmscan.c:592).
     * The previous code OMITTED this ×2, making E-values 2x too small (optimistic).
     * The old comment "×2 already in calibration params" was WRONG. `db_residues`
     * is the single-strand database size; we scan both strands, so multiply by 2.
     */
    double pvalue = exp(-(double)evp->lambda * ((double)score - (double)evp->mu));
    double Z = (double)n_models * (double)db_residues * 2.0;
    double eZ = (Z / evp->dbsize) * (double)evp->nrandhits;
    return (float)(pvalue * eZ);
}


/* ===================================================================
 *  Fast CYK (max-plus instantiation of the Inside kernel body).
 *  Same workspace, packing, schedule and output conventions as the Inside
 *  perj/alpha0 entry points. The device model must carry the bands intended
 *  for CYK (Infernal's CYK filter uses beta1 = SMX_QDB1_TIGHT).
 * =================================================================== */
static int
gpu_batch_cyk_fast_single(const GPU_CM_Device *dev, GPU_ScanWorkspace *ws,
                          const GPU_Window *windows, int n_windows, float *scores,
                          float *bestsc_j, int perj_stride, float *alpha0_jd, int alpha0_dstride,
                          float dmin_cut, int *dmin_j, const GPU_Null3 *n3_cfg,
                          int bs_override = 0)
{
    if (dmin_j && !bestsc_j) return -1;
    if (n_windows <= 0) return 0;
    int64_t total_residues = 0;
    for (int i = 0; i < n_windows; i++)
        total_residues += (windows[i].j0 - windows[i].i0 + 1) + 2;
    uint8_t *h_dsq_batch  = (uint8_t *)calloc(total_residues, sizeof(uint8_t));
    int64_t *h_dsq_offset = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_i0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t *h_win_j0     = (int64_t *)malloc(n_windows * sizeof(int64_t));
    int64_t off = 0;
    for (int i = 0; i < n_windows; i++) {
        int64_t L = windows[i].j0 - windows[i].i0 + 1;
        h_dsq_offset[i] = off;
        memcpy(h_dsq_batch + off, windows[i].dsq + windows[i].i0 - 1, (L + 2) * sizeof(uint8_t));
        h_win_i0[i] = 1; h_win_j0[i] = L; off += L + 2;
    }
    uint8_t *d_dsq_batch; int64_t *d_dsq_offset, *d_win_i0, *d_win_j0;
    float *d_bestsc_j = NULL, *d_alpha0_jd = NULL;
    int *d_dmin_j = NULL;
    size_t perj_count = bestsc_j ? (size_t)n_windows * perj_stride : 0;
    size_t a0_count = alpha0_jd ? (size_t)n_windows * perj_stride * alpha0_dstride : 0;
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_batch,  total_residues * sizeof(uint8_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_dsq_offset, n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_i0,     n_windows * sizeof(int64_t)));
    CUDA_CHECK(gpu_dev_malloc(&d_win_j0,     n_windows * sizeof(int64_t)));
    if (perj_count) CUDA_CHECK(gpu_dev_malloc(&d_bestsc_j, perj_count * sizeof(float)));
    if (a0_count)   CUDA_CHECK(gpu_dev_malloc(&d_alpha0_jd, a0_count * sizeof(float)));
    if (dmin_j)     CUDA_CHECK(gpu_dev_malloc(&d_dmin_j, perj_count * sizeof(int)));
    int grid = n_windows < ws->max_batch ? n_windows : ws->max_batch;
    int *d_next_win = NULL;
    float *d_vsc_out = ws->d_vsc_root;
    if (n_windows > ws->max_batch) {
        CUDA_CHECK(gpu_dev_malloc(&d_next_win, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_next_win, 0, sizeof(int)));
        CUDA_CHECK(gpu_dev_malloc(&d_vsc_out, (size_t)n_windows * sizeof(float)));
    }
    GPU_Null3 n3;
    CUDA_CHECK(make_null3(bestsc_j ? n3_cfg : NULL, grid, dev->W, &n3) == 0 ? cudaSuccess : cudaErrorMemoryAllocation);
    CUDA_CHECK(cells_begin(n3_cfg, &n3) == 0 ? cudaSuccess : cudaErrorMemoryAllocation);
    CUDA_CHECK(cudaMemcpy(d_dsq_batch,  h_dsq_batch,  total_residues * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsq_offset, h_dsq_offset, n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_i0,     h_win_i0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_win_j0,     h_win_j0,     n_windows * sizeof(int64_t),      cudaMemcpyHostToDevice));

    int threads_per_block = (bs_override > 0) ? bs_override : get_adaptive_threads_per_block(n_windows, ws->full_layout);
    /* Clamp grid to resident blocks of chosen bs so ws/L2 stays hot */
    if (bs_override > 0 && ws->full_layout && gpu_m5_enabled() && dev->d_m5_fused_tasks) {
        int res_ov = gpu_m5_resident_blocks(dev, 1, threads_per_block);
        if (res_ov > 0 && grid > res_ov) {
            grid = res_ov;
            if (!d_next_win && n_windows > grid) {
                CUDA_CHECK(gpu_dev_malloc(&d_next_win, sizeof(int)));
                CUDA_CHECK(cudaMemset(d_next_win, 0, sizeof(int)));
                CUDA_CHECK(gpu_dev_malloc(&d_vsc_out, (size_t)n_windows * sizeof(float)));
            }
        }
    }
    unsigned long long *d_prof = NULL;
    if (getenv("GPU_CLOCK_PROF")) {
        CUDA_CHECK(gpu_dev_malloc(&d_prof, 5 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_prof, 0, 5 * sizeof(unsigned long long)));
    }
#ifdef CALIB_RECORDS
    int use_m5 = (ws->full_layout && gpu_m5_enabled() && dev->d_m5_fused_tasks && !d_alpha0_jd);
#else
    int use_m5 = (ws->full_layout && gpu_m5_enabled() && dev->d_m5_fused_tasks && !n3.cells && !d_alpha0_jd);
#endif
    if (use_m5) {
        float kms = 0.0f;
        int want_t = (getenv("GPU_PERF_CM_TIMING") != NULL);
        CUDA_CHECK(gpu_m5_launch(
            dev, 1, grid, threads_per_block,
            d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0, n_windows,
            ws->d_alpha, ws->d_alpha_begl, d_vsc_out, d_bestsc_j, perj_stride,
            il_zero_enabled(dev, windows, n_windows), dmin_cut, d_dmin_j, n3, d_next_win, d_prof,
            want_t ? &kms : NULL));
        if (want_t) {
            int res_b = gpu_m5_resident_blocks(dev, 1, threads_per_block);
            fprintf(stderr, "[M5_DISPATCH]\tkind=CYK\tgrid=%d\tbs=%d\tres=%d\twin=%d\tkernel_ms=%.3f\n",
                    grid, threads_per_block, res_b, n_windows, kms);
        }
    } else {
        dp_kernel_t kfn = cyk_kernel_for(ws, threads_per_block);
        configure_smem_carveout(kfn);
        kfn<<<grid, threads_per_block, bif_smem_bytes(dev)>>>(
            dev->M, dev->W, dev->abc_Kp, dev->el_selfsc,
            dev->has_local_begins, dev->n_begl,
            dev->d_sttype, dev->d_stid, dev->d_cfirst, dev->d_cnum,
            dev->d_emitmode, dev->d_sd, dev->d_sdr,
            dev->d_tsc, dev->d_oesc, dev->d_oesc_offset,
            dev->d_beginsc, dev->d_endsc, dev->d_begl_map,
            dev->d_dmin1, dev->d_dmax1,
            d_dsq_batch, d_dsq_offset, d_win_i0, d_win_j0,
            n_windows,
            ws->d_alpha, ws->d_alpha_begl,
            d_vsc_out,
            d_bestsc_j, perj_stride,
            d_alpha0_jd, alpha0_dstride, il_zero_enabled(dev, windows, n_windows),
            ws->begl_packed_width, dev->d_begl_offsets, dev->d_begl_lo, dev->d_begl_width,
            level_sched_of(dev), dmin_cut, d_dmin_j, n3, layout_of(dev, ws), d_next_win, d_prof);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    if (d_prof) {
        unsigned long long hp[5] = {};
        cudaMemcpy(hp, d_prof, sizeof(hp), cudaMemcpyDeviceToHost);
        double tot = (double)(hp[0] + hp[1] + hp[2] + hp[3] + hp[4]);
        if (tot > 0.0)
            fprintf(stderr, "[CLOCK_PROF]\tkind=CYK\tgrid=%d\tbs=%d\tinit=%.1f%%\tsimple=%.1f%%\til=%.1f%%\tbif=%.1f%%\troot=%.1f%%\n",
                    grid, threads_per_block, 100.0*hp[0]/tot, 100.0*hp[1]/tot, 100.0*hp[2]/tot, 100.0*hp[3]/tot, 100.0*hp[4]/tot);
        gpu_dev_free(d_prof);
    }
    CUDA_CHECK(cudaMemcpy(scores, d_vsc_out, n_windows * sizeof(float), cudaMemcpyDeviceToHost));
    if (dmin_j) CUDA_CHECK(cudaMemcpy(dmin_j, d_dmin_j, perj_count * sizeof(int), cudaMemcpyDeviceToHost));
    if (perj_count) CUDA_CHECK(cudaMemcpy(bestsc_j, d_bestsc_j, perj_count * sizeof(float), cudaMemcpyDeviceToHost));
    if (a0_count)   CUDA_CHECK(cudaMemcpy(alpha0_jd, d_alpha0_jd, a0_count * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cells_finish(n3_cfg, &n3) == 0 ? cudaSuccess : cudaErrorUnknown);
    if (d_next_win) { gpu_dev_free(d_next_win); gpu_dev_free(d_vsc_out); }
    gpu_dev_free(d_dsq_batch); gpu_dev_free(d_dsq_offset); gpu_dev_free(d_win_i0); gpu_dev_free(d_win_j0);
    gpu_dev_free(d_bestsc_j); gpu_dev_free(d_alpha0_jd); gpu_dev_free(d_dmin_j); gpu_dev_free(n3.act);
    free(h_dsq_batch); free(h_dsq_offset); free(h_win_i0); free(h_win_j0);
    return 0;
}

int
gpu_batch_cyk_fast_scan_perj(const GPU_CM_Device *dev, GPU_ScanWorkspace *ws,
                             const GPU_Window *windows, int n_windows,
                             float *scores, float *bestsc_j, int perj_stride,
                             float dmin_cut, int *dmin_j, const GPU_Null3 *n3)
{
    if (n_windows <= 0) return 0;
    size_t per_win_out = (size_t)perj_stride * (sizeof(float) + (dmin_j ? sizeof(int) : 0));
    int max_chunk = per_win_out ? (int)((2ULL << 30) / per_win_out) : n_windows;
    if (max_chunk < ws->max_batch) max_chunk = ws->max_batch;
    for (int start = 0; start < n_windows; start += max_chunk) {
        int count = (start + max_chunk <= n_windows) ? max_chunk : (n_windows - start);
        GPU_Null3 sub; const GPU_Null3 *subp = n3;
        if (n3) { sub = *n3; sub.cell_win_base = n3->cell_win_base + start; subp = &sub; }
        if (ws->full_layout && gpu_m8_enabled() && dev->d_m5_fused_tasks && (!subp || !subp->h_cells)) {
            int rc8 = gpu_m8_cyk_scan_perj(dev, ws->d_alpha, ws->d_alpha_begl, ws->max_batch,
                                           windows + start, count, scores + start,
                                           bestsc_j ? bestsc_j + (size_t)start * perj_stride : NULL,
                                           perj_stride, dmin_cut,
                                           dmin_j ? dmin_j + (size_t)start * perj_stride : NULL,
                                           subp, il_zero_enabled(dev, windows + start, count));
            if (rc8 == 0) continue;
            if (rc8 != -2) return rc8;
        }
#ifdef CALIB_RECORDS
        if (ws->full_layout && gpu_m7_enabled_for(1) && dev->m7_plan) {
#else
        if (ws->full_layout && gpu_m7_enabled_for(1) && dev->m7_plan && (!subp || !subp->h_cells)) {
#endif
            int rc7 = gpu_m7_scan_perj(dev, 1, windows + start, count, scores + start,
                                       bestsc_j ? bestsc_j + (size_t)start * perj_stride : NULL,
                                       perj_stride, dmin_cut,
                                       dmin_j ? dmin_j + (size_t)start * perj_stride : NULL,
                                       subp, il_zero_enabled(dev, windows + start, count));
            if (rc7 == 0) continue;
            if (rc7 != -2) return rc7;
        }
        if (ws->full_layout && (!subp || !subp->h_cells) && count >= simt32_min_windows()) {
            int rc32 = gpu_simt32_scan_perj(dev, 1, windows + start, count, scores + start,
                                            bestsc_j ? bestsc_j + (size_t)start * perj_stride : NULL,
                                            perj_stride, dmin_cut,
                                            dmin_j ? dmin_j + (size_t)start * perj_stride : NULL,
                                            subp, il_zero_enabled(dev, windows + start, count));
            if (rc32 == 0) continue;
            if (rc32 != -2) return rc32;
        }
        /* Adaptive Multi-Tier length split for large CMs (W >= 800) on mixed datasets:
         * windows are sorted descending by length by scan.cu, so long stragglers sit at the
         * front. Launching a small long-window head (<= 528 windows) at bs=512 (264 CTAs x 16
         * warps, 64 regs, 0 spills) eliminates single-CTA straggler starvation while the bulk
         * short-window tail runs at bs=128 (1,056 resident CTAs)! */
        int use_twotier = 1;
        if (const char *tt_env = getenv("GPU_ENABLE_TWOTIER_CYK"))
            use_twotier = (strcmp(tt_env, "0") != 0);
        if (use_twotier && ws->full_layout && gpu_m5_enabled()
            && dev->d_m5_fused_tasks && dev->W >= 800 && count > 1056 && (!subp || !subp->h_cells)) {
            int long_thresh = 1000;
            if (const char *te = getenv("GPU_CYK_LONG_THRESH")) long_thresh = atoi(te);
            int mid_thresh = 400;
            if (const char *me = getenv("GPU_CYK_MID_THRESH")) mid_thresh = atoi(me);
            int long_bs = 512;
            if (const char *be = getenv("GPU_CYK_LONG_BS")) long_bs = atoi(be);
            int n_long = 0;
            while (n_long < count && (windows[start + n_long].j0 - windows[start + n_long].i0 + 1) >= long_thresh)
                n_long++;
            if (n_long > 0 && n_long <= 528) {
                int rc1 = gpu_batch_cyk_fast_single(dev, ws, windows + start, n_long, scores + start,
                                                    bestsc_j ? bestsc_j + (size_t)start * perj_stride : NULL,
                                                    perj_stride, NULL, 0, dmin_cut,
                                                    dmin_j ? dmin_j + (size_t)start * perj_stride : NULL,
                                                    subp, long_bs);
                if (rc1 != 0) return rc1;
                int off_cur = n_long;
                if (mid_thresh > 0 && mid_thresh < long_thresh && off_cur < count) {
                    int n_mid = 0;
                    while (off_cur + n_mid < count
                           && (windows[start + off_cur + n_mid].j0 - windows[start + off_cur + n_mid].i0 + 1) >= mid_thresh)
                        n_mid++;
                    if (n_mid > 0 && n_mid <= 528) {
                        int mid_bs = (n_mid <= 264) ? 512 : 256;
                        int rc_m = gpu_batch_cyk_fast_single(dev, ws, windows + start + off_cur, n_mid,
                                                             scores + start + off_cur,
                                                             bestsc_j ? bestsc_j + (size_t)(start + off_cur) * perj_stride : NULL,
                                                             perj_stride, NULL, 0, dmin_cut,
                                                             dmin_j ? dmin_j + (size_t)(start + off_cur) * perj_stride : NULL,
                                                             subp, mid_bs);
                        if (rc_m != 0) return rc_m;
                        off_cur += n_mid;
                    }
                }
                if (off_cur < count) {
                    int rc2 = gpu_batch_cyk_fast_single(dev, ws, windows + start + off_cur, count - off_cur,
                                                        scores + start + off_cur,
                                                        bestsc_j ? bestsc_j + (size_t)(start + off_cur) * perj_stride : NULL,
                                                        perj_stride, NULL, 0, dmin_cut,
                                                        dmin_j ? dmin_j + (size_t)(start + off_cur) * perj_stride : NULL,
                                                        subp, 128);
                    if (rc2 != 0) return rc2;
                }
                continue;
            }
        }
        int rc = gpu_batch_cyk_fast_single(dev, ws, windows + start, count, scores + start,
                                           bestsc_j ? bestsc_j + (size_t)start * perj_stride : NULL,
                                           perj_stride, NULL, 0, dmin_cut,
                                           dmin_j ? dmin_j + (size_t)start * perj_stride : NULL, subp);
        if (rc != 0) return rc;
    }
    return 0;
}

int
gpu_batch_cyk_fast_scan_alpha0(const GPU_CM_Device *dev, GPU_ScanWorkspace *ws,
                               const GPU_Window *windows, int n_windows,
                               float *scores, float *alpha0_jd, int perj_stride, int alpha0_dstride)
{
    return gpu_batch_cyk_fast_single(dev, ws, windows, n_windows, scores, NULL, perj_stride,
                                     alpha0_jd, alpha0_dstride, 0.0f, NULL, NULL);
}
