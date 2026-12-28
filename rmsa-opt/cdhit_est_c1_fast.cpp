/*
 * cdhit_est_c1_fast.cpp — Exact 24-thread C++ accelerator for CD-HIT-EST v4.8.1 `-c 1`
 * (100% identity global clustering on rMSA DNA/IUPAC inputs).
 *
 * Exits with code 42 on any unsupported option, non-1.0 threshold, l < 19, gzipped
 * input, 'U'/'u' residue, or malformed FASTA so the wrapper falls back seamlessly
 * to native repos/rMSA/bin/cd-hit-est.
 *
 * Exact semantics reproduced:
 *   - Drops sequences with length <= l_cut.
 *   - Normalizes A/C/G/T (case-insensitive) to 0/1/2/3 and all other letters to N (4).
 *   - Sorts candidates by (length DESC, input_order ASC).
 *   - A sequence is clustered (dropped) iff its normalized forward OR reverse-complement
 *     string is an exact contiguous substring of an earlier kept representative.
 *   - Outputs surviving representatives in original input order with verbatim headers
 *     and verbatim original sequence strings (single-line FASTA).
 */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace std;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static uint8_t norm_lut[256];
static uint8_t rc_code[5] = {3, 2, 1, 0, 4};

static void init_luts() {
    for (int i = 0; i < 256; i++) norm_lut[i] = 4;
    norm_lut[(unsigned char)'A'] = norm_lut[(unsigned char)'a'] = 0;
    norm_lut[(unsigned char)'C'] = norm_lut[(unsigned char)'c'] = 1;
    norm_lut[(unsigned char)'G'] = norm_lut[(unsigned char)'g'] = 2;
    norm_lut[(unsigned char)'T'] = norm_lut[(unsigned char)'t'] = 3;
}

static constexpr uint64_t ROLL_BASE = 1315423911ULL;

static inline uint64_t full_hash(const uint8_t *p, uint32_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ (uint64_t)len;
    for (uint32_t i = 0; i < len; i++) {
        h = (h ^ (uint64_t)(p[i] + 1u)) * 0x100000001b3ULL;
    }
    return mix64(h);
}

static inline void make_rc(const uint8_t *src, uint32_t len, uint8_t *dst) {
    for (uint32_t i = 0; i < len; i++) dst[i] = rc_code[src[len - 1u - i]];
}

struct Rec {
    uint32_t orig_idx;
    size_t   hdr_off;
    uint32_t hdr_len;
    size_t   seq_off; /* offset in orig_seq_buf */
    uint32_t seq_len;
    size_t   norm_off;
    uint64_t h_fwd;
    uint64_t h_rc;
};

/* Compact flat hash table mapping 64-bit key -> singly-linked list of uint64_t values */
struct FlatMultiHash {
    vector<uint64_t> keys;   /* 0 = empty (we never store key 0; remap 0 -> 1) */
    vector<uint32_t> heads;  /* 1-based index into vals/nexts, 0 = none */
    vector<uint64_t> vals;
    vector<uint32_t> nexts;
    size_t mask = 0;
    size_t n_keys = 0;

    void init(size_t init_cap_pow2, size_t reserve_vals) {
        size_t cap = 1024;
        while (cap < init_cap_pow2) cap <<= 1;
        keys.assign(cap, 0ULL);
        heads.assign(cap, 0u);
        mask = cap - 1;
        n_keys = 0;
        vals.clear();  vals.reserve(reserve_vals);
        nexts.clear(); nexts.reserve(reserve_vals);
    }

    void rehash() {
        size_t new_cap = keys.size() << 1;
        vector<uint64_t> nk(new_cap, 0ULL);
        vector<uint32_t> nh(new_cap, 0u);
        size_t nmask = new_cap - 1;
        for (size_t i = 0; i < keys.size(); i++) {
            uint64_t k = keys[i];
            if (k == 0ULL) continue;
            size_t slot = (size_t)k & nmask;
            while (nk[slot] != 0ULL) slot = (slot + 1) & nmask;
            nk[slot] = k;
            nh[slot] = heads[i];
        }
        keys.swap(nk);
        heads.swap(nh);
        mask = nmask;
    }

    inline void insert(uint64_t raw_key, uint64_t val) {
        if ((n_keys + 1) * 10 >= keys.size() * 7) rehash();
        uint64_t k = raw_key ? raw_key : 1ULL;
        size_t slot = (size_t)k & mask;
        while (keys[slot] != 0ULL && keys[slot] != k) slot = (slot + 1) & mask;
        if (keys[slot] == 0ULL) {
            keys[slot] = k;
            n_keys++;
        }
        uint32_t node = (uint32_t)vals.size() + 1u;
        vals.push_back(val);
        nexts.push_back(heads[slot]);
        heads[slot] = node;
    }

    inline uint32_t find_head(uint64_t raw_key) const {
        uint64_t k = raw_key ? raw_key : 1ULL;
        size_t slot = (size_t)k & mask;
        while (keys[slot] != 0ULL) {
            if (keys[slot] == k) return heads[slot];
            slot = (slot + 1) & mask;
        }
        return 0u;
    }
};

static inline bool check_exact_ht(const FlatMultiHash &ht, uint64_t h,
                                  const uint8_t *cand, uint32_t clen, uint32_t min_ki,
                                  const vector<uint32_t> &kept_idx,
                                  const vector<Rec> &recs, const vector<uint8_t> &norm_buf) {
    for (uint32_t nd = ht.find_head(h); nd != 0u; nd = ht.nexts[nd - 1u]) {
        uint32_t ki = (uint32_t)ht.vals[nd - 1u];
        if (ki < min_ki) break;
        const Rec &r = recs[kept_idx[ki]];
        if (r.seq_len == clen && memcmp(norm_buf.data() + r.norm_off, cand, clen) == 0)
            return true;
    }
    return false;
}

static inline bool check_kmer_ht(const FlatMultiHash &kht,
                                 const uint8_t *cand, uint32_t clen,
                                 uint32_t K, uint32_t S, uint64_t pow_bk, uint32_t min_ki,
                                 const vector<uint32_t> &kept_idx,
                                 const vector<Rec> &recs, const vector<uint8_t> &norm_buf) {
    /* Compute rolling hash for offsets 0 .. S-1 of cand (guaranteed S + K - 1 <= clen) */
    uint64_t rh = 0;
    for (uint32_t i = 0; i < K; i++) rh = rh * ROLL_BASE + (uint64_t)(cand[i] + 1u);
    const uint8_t c0 = cand[0], cmid = cand[clen >> 1], cend = cand[clen - 1u];
    for (uint32_t off = 0; off < S; off++) {
        uint64_t hk = mix64(rh);
        for (uint32_t nd = kht.find_head(hk); nd != 0u; nd = kht.nexts[nd - 1u]) {
            uint64_t packed = kht.vals[nd - 1u];
            uint32_t ki  = (uint32_t)(packed >> 28);
            if (ki < min_ki) break;
            uint32_t pos = (uint32_t)(packed & 0x0FFFFFFFu);
            if (pos < off) continue;
            uint32_t start = pos - off;
            const Rec &r = recs[kept_idx[ki]];
            if (start + clen > r.seq_len) continue;
            const uint8_t *hay = norm_buf.data() + r.norm_off + start;
            if (hay[0] == c0 && hay[clen - 1u] == cend && hay[clen >> 1] == cmid &&
                memcmp(hay, cand, clen) == 0) {
                return true;
            }
        }
        if (off + 1u < S) {
            rh = rh * ROLL_BASE + (uint64_t)(cand[off + K] + 1u)
                 - (uint64_t)(cand[off] + 1u) * pow_bk;
        }
    }
    return false;
}

static bool parse_is_one(const char *s) {
    if (!s || !s[0]) return false;
    char *end = nullptr;
    double v = strtod(s, &end);
    return (end != s && *end == '\0' && v == 1.0);
}

static bool parse_int_strict(const char *s, int &out) {
    if (!s || !s[0]) return false;
    char *end = nullptr;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0 || v > 100000000) return false;
    out = (int)v;
    return true;
}

int main(int argc, char **argv) {
    string in_path, out_path;
    bool has_i = false, has_o = false, has_c = false;
    int l_cut = 10;
    int nthr = 1;
    int dummy_m = 800;

    for (int a = 1; a < argc; a++) {
        string arg = argv[a];
        if (arg == "-i" && a + 1 < argc) { in_path = argv[++a]; has_i = true; }
        else if (arg == "-o" && a + 1 < argc) { out_path = argv[++a]; has_o = true; }
        else if (arg == "-c" && a + 1 < argc) {
            if (!parse_is_one(argv[++a])) return 42;
            has_c = true;
        }
        else if (arg == "-l" && a + 1 < argc) {
            if (!parse_int_strict(argv[++a], l_cut)) return 42;
        }
        else if (arg == "-T" && a + 1 < argc) {
            if (!parse_int_strict(argv[++a], nthr)) return 42;
        }
        else if (arg == "-M" && a + 1 < argc) {
            if (!parse_int_strict(argv[++a], dummy_m)) return 42;
        }
        else {
            return 42;
        }
    }
    if (!has_i || !has_o || !has_c) return 42;
    if (l_cut < 19) return 42; /* L_min = l_cut + 1 >= 20 required for K>=16 index */

    struct stat st;
    if (stat(in_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return 42;
    size_t fsz = (size_t)st.st_size;
    if (fsz == 0) {
        FILE *ofp = fopen(out_path.c_str(), "wb");
        if (!ofp) return 42;
        fclose(ofp);
        return 0;
    }

    FILE *ifp = fopen(in_path.c_str(), "rb");
    if (!ifp) return 42;
    vector<char> raw(fsz);
    if (fread(raw.data(), 1, fsz, ifp) != fsz) { fclose(ifp); return 42; }
    fclose(ifp);

    /* Reject gzipped or non-FASTA input */
    if (fsz >= 2 && (uint8_t)raw[0] == 0x1f && (uint8_t)raw[1] == 0x8b) return 42;
    if (raw[0] != '>') return 42;

    init_luts();

    /* Parse FASTA into contiguous orig_seq buffer + record descriptors */
    vector<Rec> recs;
    recs.reserve(fsz / 400 + 16);
    vector<char> orig_seq;
    orig_seq.reserve(fsz);

    size_t pos = 0;
    uint32_t orig_idx = 0;
    while (pos < fsz) {
        if (raw[pos] != '>') return 42;
        size_t h0 = pos;
        while (pos < fsz && raw[pos] != '\n') pos++;
        size_t hlen = pos - h0;
        if (hlen > 0 && raw[h0 + hlen - 1] == '\r') hlen--;
        if (pos < fsz && raw[pos] == '\n') pos++;

        size_t s0 = orig_seq.size();
        while (pos < fsz && raw[pos] != '>') {
            size_t l0 = pos;
            while (pos < fsz && raw[pos] != '\n') pos++;
            size_t llen = pos - l0;
            if (llen > 0 && raw[l0 + llen - 1] == '\r') llen--;
            if (pos < fsz && raw[pos] == '\n') pos++;
            for (size_t j = 0; j < llen; j++) {
                unsigned char ch = (unsigned char)raw[l0 + j];
                if (ch == ' ' || ch == '\t') continue;
                if (ch == 'U' || ch == 'u' || ch < 33 || ch > 126) return 42;
                orig_seq.push_back((char)ch);
            }
        }
        size_t slen = orig_seq.size() - s0;
        if (slen >= (1u << 28)) return 42; /* safety for 28-bit packed pos */
        if ((int)slen > l_cut) {
            Rec r;
            r.orig_idx = orig_idx;
            r.hdr_off  = h0;
            r.hdr_len  = (uint32_t)hlen;
            r.seq_off  = s0;
            r.seq_len  = (uint32_t)slen;
            r.norm_off = 0;
            r.h_fwd    = 0;
            r.h_rc     = 0;
            recs.push_back(r);
        }
        orig_idx++;
    }

    const size_t N = recs.size();
    if (N == 0) {
        FILE *ofp = fopen(out_path.c_str(), "wb");
        if (!ofp) return 42;
        fclose(ofp);
        return 0;
    }

    int use_thr = 1;
#if defined(_OPENMP)
    int max_t = omp_get_max_threads();
    if (nthr <= 0 || nthr > max_t) nthr = max_t;
    use_thr = min(24, nthr);
    omp_set_num_threads(use_thr);
#endif

    /* Allocate normalized byte array & compute offsets */
    size_t total_norm = 0;
    for (size_t i = 0; i < N; i++) {
        recs[i].norm_off = total_norm;
        total_norm += recs[i].seq_len;
    }
    vector<uint8_t> norm_buf(total_norm);

#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if (N > 1024)
#endif
    for (size_t i = 0; i < N; i++) {
        const char *src = orig_seq.data() + recs[i].seq_off;
        uint8_t *dst = norm_buf.data() + recs[i].norm_off;
        uint32_t L = recs[i].seq_len;
        for (uint32_t j = 0; j < L; j++) dst[j] = norm_lut[(unsigned char)src[j]];
        recs[i].h_fwd = full_hash(dst, L);
        uint64_t hrc = 0xcbf29ce484222325ULL ^ (uint64_t)L;
        for (uint32_t j = 0; j < L; j++) {
            uint8_t c = rc_code[dst[L - 1u - j]];
            hrc = (hrc ^ (uint64_t)(c + 1u)) * 0x100000001b3ULL;
        }
        recs[i].h_rc = mix64(hrc);
    }

    /* Sort indices by (seq_len DESC, orig_idx ASC) */
    vector<uint32_t> order(N);
    for (size_t i = 0; i < N; i++) order[i] = (uint32_t)i;
    sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (recs[a].seq_len != recs[b].seq_len) return recs[a].seq_len > recs[b].seq_len;
        return recs[a].orig_idx < recs[b].orig_idx;
    });

    /* Choose Pigeonhole-exact (K, S) such that K + S - 1 <= L_min = l_cut + 1.
     * Larger K maximizes specificity on conserved rRNA; S <= 75 keeps queries tiny. */
    const uint32_t L_min = (uint32_t)(l_cut + 1);
    uint32_t K, S;
    if (L_min >= 192u)     { K = 128u; S = L_min - 127u; if (S > 75u) S = 75u; }
    else if (L_min >= 95u) { K = 64u;  S = L_min - 63u;  if (S > 64u) S = 64u; }
    else if (L_min >= 47u) { K = 32u;  S = L_min - 31u; }
    else                   { K = 16u;  S = L_min - 15u; }

    uint64_t pow_bk = 1ULL;
    for (uint32_t i = 0; i < K; i++) pow_bk *= ROLL_BASE;

    FlatMultiHash exact_ht, kmer_ht;
    exact_ht.init(N * 2 + 64, N);
    size_t est_kmers = (total_norm / S) + N + 64;
    kmer_ht.init(est_kmers * 2, est_kmers);

    vector<uint32_t> kept_idx;
    kept_idx.reserve(N);
    vector<uint8_t> is_kept(N, 0);

    static constexpr size_t BATCH = 2048;
    vector<uint8_t> batch_alive(BATCH);

    /* Per-thread scratch for parallel read-only filtering */
    vector<vector<uint8_t>> thr_rc((size_t)use_thr);
    for (int t = 0; t < use_thr; t++) thr_rc[t].reserve(4096);

    auto insert_kept_kmer = [&](uint32_t ki, const uint8_t *ns, uint32_t L) {
        const uint64_t hi = (uint64_t)ki << 28;
        for (uint32_t p = 0; p + K <= L; p += S) {
            uint64_t rh = 0;
            for (uint32_t j = 0; j < K; j++) rh = rh * ROLL_BASE + (uint64_t)(ns[p + j] + 1u);
            kmer_ht.insert(mix64(rh), hi | (uint64_t)p);
        }
    };

    for (size_t b0 = 0; b0 < N; b0 += BATCH) {
        size_t bn = min(BATCH, N - b0);
        size_t n_old_kept = kept_idx.size();

        /* Phase A: parallel read-only check against all previously kept representatives */
        if (n_old_kept > 0) {
#if defined(_OPENMP)
            #pragma omp parallel for schedule(dynamic, 16) if (bn >= 64 && n_old_kept >= 256)
#endif
            for (size_t u = 0; u < bn; u++) {
                int tid = 0;
#if defined(_OPENMP)
                tid = omp_get_thread_num();
#endif
                const Rec &r = recs[order[b0 + u]];
                const uint8_t *ns = norm_buf.data() + r.norm_off;
                uint32_t L = r.seq_len;

                if (check_exact_ht(exact_ht, r.h_fwd, ns, L, 0u, kept_idx, recs, norm_buf)) {
                    batch_alive[u] = 0; continue;
                }
                auto &rc_buf = thr_rc[tid];
                rc_buf.resize(L);
                make_rc(ns, L, rc_buf.data());
                if (check_exact_ht(exact_ht, r.h_rc, rc_buf.data(), L, 0u, kept_idx, recs, norm_buf)) {
                    batch_alive[u] = 0; continue;
                }
                if (check_kmer_ht(kmer_ht, ns, L, K, S, pow_bk, 0u, kept_idx, recs, norm_buf)) {
                    batch_alive[u] = 0; continue;
                }
                if (check_kmer_ht(kmer_ht, rc_buf.data(), L, K, S, pow_bk, 0u, kept_idx, recs, norm_buf)) {
                    batch_alive[u] = 0; continue;
                }
                batch_alive[u] = 1;
            }
        } else {
            fill(batch_alive.begin(), batch_alive.begin() + bn, 1);
        }

        /* Phase B: exact sequential resolution among survivors in this batch */
        auto &rc_buf = thr_rc[0];
        for (size_t u = 0; u < bn; u++) {
            if (!batch_alive[u]) continue;
            uint32_t ridx = order[b0 + u];
            const Rec &r = recs[ridx];
            const uint8_t *ns = norm_buf.data() + r.norm_off;
            uint32_t L = r.seq_len;

            if (kept_idx.size() > n_old_kept) {
                uint32_t mki = (uint32_t)n_old_kept;
                if (check_exact_ht(exact_ht, r.h_fwd, ns, L, mki, kept_idx, recs, norm_buf)) continue;
                rc_buf.resize(L);
                make_rc(ns, L, rc_buf.data());
                if (check_exact_ht(exact_ht, r.h_rc, rc_buf.data(), L, mki, kept_idx, recs, norm_buf)) continue;
                if (check_kmer_ht(kmer_ht, ns, L, K, S, pow_bk, mki, kept_idx, recs, norm_buf)) continue;
                if (check_kmer_ht(kmer_ht, rc_buf.data(), L, K, S, pow_bk, mki, kept_idx, recs, norm_buf)) continue;
            }

            uint32_t ki = (uint32_t)kept_idx.size();
            kept_idx.push_back(ridx);
            is_kept[ridx] = 1;
            exact_ht.insert(r.h_fwd, (uint64_t)ki);
            insert_kept_kmer(ki, ns, L);
        }
    }

    /* Write output in exact original input order */
    FILE *ofp = fopen(out_path.c_str(), "wb");
    if (!ofp) return 42;
    static char io_buf[1 << 20];
    setvbuf(ofp, io_buf, _IOFBF, sizeof(io_buf));
    for (size_t i = 0; i < N; i++) {
        if (!is_kept[i]) continue;
        fwrite(raw.data() + recs[i].hdr_off, 1, recs[i].hdr_len, ofp);
        fputc('\n', ofp);
        fwrite(orig_seq.data() + recs[i].seq_off, 1, recs[i].seq_len, ofp);
        fputc('\n', ofp);
    }
    int bad = ferror(ofp);
    if (fclose(ofp) != 0) bad = 1;
    if (bad) { remove(out_path.c_str()); return 2; }
    return 0;
}
