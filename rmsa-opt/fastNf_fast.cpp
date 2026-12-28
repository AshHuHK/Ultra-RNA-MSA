/*
 * fastNf_fast.cpp (V2) — Exact bit-packed AVX-512 VPOPCNTDQ + L2-blocked OpenMP
 * replacement for rMSA/src/fastNf.cpp.
 *
 * Preserves 100% bit-identical Nf output (exact character encoding, exact Hamming
 * threshold maxLdiff, exact sequential Nf accumulation order, and exact target_Nf
 * early exit).
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace std;

static const char *aa_list = "-ACDEFGHIKLMNPQRSTVWY";
static uint8_t aa_lut[256];

static void init_lut() {
    memset(aa_lut, 0, sizeof(aa_lut));
    for (int a = 0; a < 21; a++) aa_lut[(unsigned char)aa_list[a]] = (uint8_t)a;
}

static bool getupperseq_and_encode(const string &sequence, uint8_t *out, const size_t L, uint32_t &seen_mask) {
    size_t j = 0;
    uint32_t sm = seen_mask;
    for (size_t i = 0; i < sequence.size(); i++) {
        char c = sequence[i];
        if (c == '-' || ('A' <= c && c <= 'Z')) {
            if (j == L) return false;
            uint8_t v = aa_lut[(unsigned char)c];
            out[j++] = v;
            sm |= (1u << v);
        }
    }
    seen_mask = sm;
    return (j == L);
}

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
/* 4-way simultaneous 512-nt (<=8 uint64 words) 3-bitplane Hamming distance using ONE horizontal reduce */
static inline void hamming4_zmm1_b3(
    __m512i m0, __m512i m1, __m512i m2,
    const uint64_t *p0, const uint64_t *p1, const uint64_t *p2, const uint64_t *p3,
    int &d0, int &d1, int &d2, int &d3)
{
    __m512i x0 = _mm512_or_si512(_mm512_or_si512(_mm512_xor_si512(m0, _mm512_load_si512(p0)),
                                                 _mm512_xor_si512(m1, _mm512_load_si512(p0 + 8))),
                                 _mm512_xor_si512(m2, _mm512_load_si512(p0 + 16)));
    __m512i x1 = _mm512_or_si512(_mm512_or_si512(_mm512_xor_si512(m0, _mm512_load_si512(p1)),
                                                 _mm512_xor_si512(m1, _mm512_load_si512(p1 + 8))),
                                 _mm512_xor_si512(m2, _mm512_load_si512(p1 + 16)));
    __m512i x2 = _mm512_or_si512(_mm512_or_si512(_mm512_xor_si512(m0, _mm512_load_si512(p2)),
                                                 _mm512_xor_si512(m1, _mm512_load_si512(p2 + 8))),
                                 _mm512_xor_si512(m2, _mm512_load_si512(p2 + 16)));
    __m512i x3 = _mm512_or_si512(_mm512_or_si512(_mm512_xor_si512(m0, _mm512_load_si512(p3)),
                                                 _mm512_xor_si512(m1, _mm512_load_si512(p3 + 8))),
                                 _mm512_xor_si512(m2, _mm512_load_si512(p3 + 16)));
    __m512i c0 = _mm512_popcnt_epi64(x0);
    __m512i c1 = _mm512_popcnt_epi64(x1);
    __m512i c2 = _mm512_popcnt_epi64(x2);
    __m512i c3 = _mm512_popcnt_epi64(x3);
    /* Each lane <= 64, sum of 8 lanes <= 512 < 65536 -> zero carry across 16-bit subfields */
    __m512i s01 = _mm512_add_epi64(c0, _mm512_slli_epi64(c1, 16));
    __m512i s23 = _mm512_add_epi64(c2, _mm512_slli_epi64(c3, 16));
    __m512i all = _mm512_add_epi64(s01, _mm512_slli_epi64(s23, 32));
    uint64_t sum = (uint64_t)_mm512_reduce_add_epi64(all);
    d0 = (int)(sum & 0xFFFFu);
    d1 = (int)((sum >> 16) & 0xFFFFu);
    d2 = (int)((sum >> 32) & 0xFFFFu);
    d3 = (int)((sum >> 48) & 0xFFFFu);
}

static inline int hamming1_zmm1_b3(__m512i m0, __m512i m1, __m512i m2, const uint64_t *p) {
    __m512i x = _mm512_or_si512(_mm512_or_si512(_mm512_xor_si512(m0, _mm512_load_si512(p)),
                                                _mm512_xor_si512(m1, _mm512_load_si512(p + 8))),
                                _mm512_xor_si512(m2, _mm512_load_si512(p + 16)));
    return (int)_mm512_reduce_add_epi64(_mm512_popcnt_epi64(x));
}
#endif

static inline bool hamming_general_le(
    const uint64_t *a, const uint64_t *b,
    const int nbits, const int w512, const int maxLdiff)
{
    int diff = 0;
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    for (int w = 0; w < w512; w += 8) {
        __m512i x = _mm512_xor_si512(_mm512_load_si512(a + w), _mm512_load_si512(b + w));
        for (int p = 1; p < nbits; p++) {
            const size_t off = (size_t)p * (size_t)w512 + (size_t)w;
            x = _mm512_or_si512(x, _mm512_xor_si512(_mm512_load_si512(a + off), _mm512_load_si512(b + off)));
        }
        diff += (int)_mm512_reduce_add_epi64(_mm512_popcnt_epi64(x));
        if (diff > maxLdiff) return false;
    }
#else
    for (int w = 0; w < w512; w++) {
        uint64_t x = a[w] ^ b[w];
        for (int p = 1; p < nbits; p++) {
            const size_t off = (size_t)p * (size_t)w512 + (size_t)w;
            x |= (a[off] ^ b[off]);
        }
        diff += __builtin_popcountll(x);
        if (diff > maxLdiff) return false;
    }
#endif
    return true;
}

static double fastNf(const string &infile, const double id_cut = 0.8,
                     const int norm = 0, double target_Nf = 0.0) {
    init_lut();
    size_t L = 0;
    vector<uint8_t> msa_flat;
    size_t Nseq = 0;
    uint32_t seen_mask = 0;
    string sequence;
    ifstream fp;
    if (infile != "-") fp.open(infile.c_str(), ios::in);
    istream &in = (infile != "-") ? (istream &)fp : cin;

    while (getline(in, sequence)) {
        if (sequence.empty() || sequence[0] == '>') continue;
        if (L == 0) {
            for (char c : sequence) L += (c == '-' || ('A' <= c && c <= 'Z'));
        }
        size_t off = Nseq * L;
        msa_flat.resize(off + L);
        if (!getupperseq_and_encode(sequence, msa_flat.data() + off, L, seen_mask)) {
            cerr << "ERROR! length (L=" << L << " mismatch for sequence " << Nseq << endl;
            exit(0);
        }
        Nseq++;
    }
    if (fp.is_open()) fp.close();

    if (target_Nf > 0.0) {
        if (norm == 0) target_Nf *= sqrt((double)L);
        else if (norm == 1) target_Nf *= (double)L;
    }

    if (L == 0) {
        /* Degenerate empty-length case (matches native fastNf normalization including -nan/inf) */
        double Nf = 0.0;
        for (size_t n = 0; n < Nseq; n++) {
            Nf += 1.0 / (double)Nseq;
            if (target_Nf > 0.0 && Nf > target_Nf) break;
        }
        if (norm == 0) Nf /= sqrt((double)L);
        else if (norm == 1) Nf /= (double)L;
        return Nf;
    }

    const int maxLdiff = (int)((size_t)((1.0 - id_cut) * (double)L));
    int nthreads = 1;
#if defined(_OPENMP)
    nthreads = min(24, omp_get_max_threads());
    omp_set_num_threads(nthreads);
#endif

    /* Compress alphabet to minimum exact bitplanes (<=8 symbols -> 3 planes, else 5 planes) */
    uint8_t remap[32] = {0};
    int K = 0;
    for (int v = 0; v < 21; v++) {
        if (seen_mask & (1u << v)) remap[v] = (uint8_t)(K++);
    }
    const int nbits = (K <= 8) ? 3 : 5;
    const int w64   = (int)((L + 63) / 64);
    const int w512  = ((w64 + 7) / 8) * 8;
    const size_t stride_u64 = (size_t)nbits * (size_t)w512;

    /* 64-byte aligned bitplane matrix */
    uint64_t *planes = nullptr;
    if (posix_memalign((void **)&planes, 64, Nseq * stride_u64 * sizeof(uint64_t)) != 0) {
        cerr << "ERROR: fastNf out of memory\n";
        exit(1);
    }
    memset(planes, 0, Nseq * stride_u64 * sizeof(uint64_t));

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if (Nseq > 512)
#endif
    for (size_t s = 0; s < Nseq; s++) {
        const uint8_t *src = msa_flat.data() + s * L;
        uint64_t *dst = planes + s * stride_u64;
        for (size_t i = 0; i < L; i++) {
            uint8_t code = remap[src[i]];
            size_t wi = i >> 6;
            uint64_t bit = 1ULL << (i & 63);
            if (code & 1u) dst[0 * w512 + wi] |= bit;
            if (code & 2u) dst[1 * w512 + wi] |= bit;
            if (code & 4u) dst[2 * w512 + wi] |= bit;
            if (nbits > 3) {
                if (code & 8u)  dst[3 * w512 + wi] |= bit;
                if (code & 16u) dst[4 * w512 + wi] |= bit;
            }
        }
    }
    vector<uint8_t>().swap(msa_flat); /* free byte matrix early */

    vector<uint32_t> weight_list(Nseq, 1u);
    static constexpr size_t MAX_BLK = 512;
    vector<uint32_t> thr_lw((size_t)nthreads * MAX_BLK, 0u);
    double Nf = 0.0;

    const bool fast_w1_b3   = (nbits == 3 && w64 == 1);
    const bool fast_w2_b3   = (nbits == 3 && w64 == 2);
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
    const bool fast_zmm1_b3 = (nbits == 3 && w64 >= 3 && w64 <= 8);
#else
    const bool fast_zmm1_b3 = false;
#endif

    size_t blk_sz = (target_Nf > 0.0) ? 128 : MAX_BLK;
    size_t blk_idx = 0;

    for (size_t n0 = 0; n0 < Nseq; ) {
        size_t cur_blk = blk_sz;
        if (target_Nf > 0.0) {
            if (blk_idx == 2) blk_sz = 256;
            else if (blk_idx == 4) blk_sz = MAX_BLK;
            blk_idx++;
        }
        size_t n1 = min(n0 + cur_blk, Nseq);
        size_t B  = n1 - n0;

        int actual_nt = 1;
#if defined(_OPENMP)
        #pragma omp parallel if (Nseq - n0 > 128)
#endif
        {
            int tid = 0;
#if defined(_OPENMP)
            tid = omp_get_thread_num();
            #pragma omp single nowait
            actual_nt = omp_get_num_threads();
#endif
            uint32_t *lw = thr_lw.data() + (size_t)tid * MAX_BLK;
            memset(lw, 0, B * sizeof(uint32_t));

#if defined(_OPENMP)
            #pragma omp for schedule(static)
#endif
            for (size_t m = n0 + 1; m < Nseq; m++) {
                const size_t n_end = (m < n1) ? m : n1;
                const size_t cnt_n = n_end - n0;
                const uint64_t *pm = planes + m * stride_u64;
                uint32_t add_m = 0;

                if (fast_w1_b3) {
                    const uint64_t m0 = pm[0], m1 = pm[8], m2 = pm[16];
                    for (size_t b = 0; b < cnt_n; b++) {
                        const uint64_t *pn = planes + (n0 + b) * stride_u64;
                        uint64_t x = (m0 ^ pn[0]) | (m1 ^ pn[8]) | (m2 ^ pn[16]);
                        if (__builtin_popcountll(x) <= maxLdiff) { add_m++; lw[b]++; }
                    }
                } else if (fast_w2_b3) {
                    const uint64_t m0a = pm[0],  m0b = pm[1];
                    const uint64_t m1a = pm[8],  m1b = pm[9];
                    const uint64_t m2a = pm[16], m2b = pm[17];
                    for (size_t b = 0; b < cnt_n; b++) {
                        const uint64_t *pn = planes + (n0 + b) * stride_u64;
                        uint64_t xa = (m0a ^ pn[0]) | (m1a ^ pn[8]) | (m2a ^ pn[16]);
                        uint64_t xb = (m0b ^ pn[1]) | (m1b ^ pn[9]) | (m2b ^ pn[17]);
                        if (__builtin_popcountll(xa) + __builtin_popcountll(xb) <= maxLdiff) {
                            add_m++; lw[b]++;
                        }
                    }
                }
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
                else if (fast_zmm1_b3) {
                    const __m512i m0 = _mm512_load_si512(pm);
                    const __m512i m1 = _mm512_load_si512(pm + 8);
                    const __m512i m2 = _mm512_load_si512(pm + 16);
                    size_t b = 0;
                    const uint64_t *pbase = planes + n0 * 24;
                    for (; b + 4 <= cnt_n; b += 4) {
                        int d0, d1, d2, d3;
                        hamming4_zmm1_b3(m0, m1, m2,
                                         pbase + (b + 0) * 24, pbase + (b + 1) * 24,
                                         pbase + (b + 2) * 24, pbase + (b + 3) * 24,
                                         d0, d1, d2, d3);
                        if (d0 <= maxLdiff) { add_m++; lw[b + 0]++; }
                        if (d1 <= maxLdiff) { add_m++; lw[b + 1]++; }
                        if (d2 <= maxLdiff) { add_m++; lw[b + 2]++; }
                        if (d3 <= maxLdiff) { add_m++; lw[b + 3]++; }
                    }
                    for (; b < cnt_n; b++) {
                        if (hamming1_zmm1_b3(m0, m1, m2, pbase + b * 24) <= maxLdiff) {
                            add_m++; lw[b]++;
                        }
                    }
                }
#endif
                else {
                    for (size_t b = 0; b < cnt_n; b++) {
                        if (hamming_general_le(pm, planes + (n0 + b) * stride_u64, nbits, w512, maxLdiff)) {
                            add_m++; lw[b]++;
                        }
                    }
                }
                weight_list[m] += add_m;
            }
        }

        for (int t = 0; t < actual_nt; t++) {
            const uint32_t *lw = thr_lw.data() + (size_t)t * MAX_BLK;
            for (size_t b = 0; b < B; b++) weight_list[n0 + b] += lw[b];
        }

        for (size_t n = n0; n < n1; n++) {
            Nf += 1.0 / (double)weight_list[n];
            if (target_Nf > 0.0 && Nf > target_Nf) goto done_nf;
        }
        n0 = n1;
    }

done_nf:
    free(planes);
    if (norm == 0) Nf /= sqrt((double)L);
    else if (norm == 1) Nf /= (double)L;
    return Nf;
}

int main(int argc, char **argv) {
    ios::sync_with_stdio(false);
    double id_cut = 0.8;
    int norm = 0;
    double target_Nf = 0.0;
    if (argc < 2) {
        cerr << "Usage: fastNf seq.aln [id_cut] [norm] [target_Nf]\n";
        return 0;
    }
    string infile = argv[1];
    if (argc > 2) id_cut = atof(argv[2]);
    if (id_cut > 1.0) id_cut /= 100.0;
    if (argc > 3) norm = atoi(argv[3]);
    if (argc > 4) target_Nf = atof(argv[4]);
    double Nf = fastNf(infile, id_cut, norm, target_Nf);
    cout << Nf << endl;
    return 0;
}
