// fp7_gpu_shadow.cpp — Exact Infernal 1.1.3 fp7 SSV -> Riboseek 2Di (libmarv sm_90) GPU Lossless Shadow Prefilter
//
// Proves and benchmarks Codex §33/§35 mathematical upper-envelope zero-miss (FN=0) guarantee:
//   - Extracts exact runtime Infernal 1.1.3 om->rbv[a,k], om->bias_b, xBv (B), sc_thresh (T), maxW, cur_F1
//   - Constructs 25-row 2Di signed int8 PSSM directly in memory (NO /4 profile loss, NO X=0 zeroing!)
//   - Verifies per-cell inequality m * q[s,c] >= w_upper[s,c] on ALL 25xM cells for both '+' and '-' strands
//   - Executes real libmarv H800 sm_90 Marv::GAPLESS with topN = dbSize (ZERO top-K truncation!) + handleOverflows=true
//   - Compares 1-to-1 per (model, pass, parent_seq, strand) against native CPU p7_SSVFilter_longtarget AND CPU scalar envelope
//   - Dumps GPU-passed parent FASTA in exact original order for Track A cmsearch -Z byte-identical replay verification

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "marv.h"

extern "C" {
#include "easel.h"
#include "esl_alphabet.h"
#include "esl_gumbel.h"
#include "esl_sq.h"
#include "esl_sqio.h"
#include "esl_vectorops.h"
#include "hmmer.h"
#include "infernal.h"
}

// Exact dinuc.out 25-symbol index order (verified against riboseek_b33c5c3/data/dinuc.out & DinucleotideMapping.cpp):
//  0:A(GC)  1:C(AA)  2:D(CA)  3:E(UA)  4:F(CC)  5:G(AC)  6:H(UG)  7:I(GU)
//  8:K(CU)  9:L(AG) 10:M(GA) 11:N(UC) 12:P(GG) 13:Q(AU) 14:R(CG) 15:S(UU)
// 16:T(AX) 17:V(CX) 18:W(GX) 19:Y(UX)
// 20:B(XA) 21:J(XC) 22:O(XG) 23:U(XU) 24:X(XX)
//
// In Easel eslRNA alphabet: A=0, C=1, G=2, U=3, degenerate/N in 4..Kp-1 (non-gap).
// -1 means 1st nucleotide is ambiguous/degenerate (must take max over all non-gap Easel RNA symbols!).
static constexpr int DINUC_FIRST_NT[25] = {
    2,  // 0  A = GC -> G
    0,  // 1  C = AA -> A
    1,  // 2  D = CA -> C
    3,  // 3  E = UA -> U
    1,  // 4  F = CC -> C
    0,  // 5  G = AC -> A
    3,  // 6  H = UG -> U
    2,  // 7  I = GU -> G
    1,  // 8  K = CU -> C
    0,  // 9  L = AG -> A
    2,  // 10 M = GA -> G
    3,  // 11 N = UC -> U
    2,  // 12 P = GG -> G
    0,  // 13 Q = AU -> A
    1,  // 14 R = CG -> C
    3,  // 15 S = UU -> U
    0,  // 16 T = AX -> A
    1,  // 17 V = CX -> C
    2,  // 18 W = GX -> G
    3,  // 19 Y = UX -> U
    -1, // 20 B = XA -> ambiguous 1st nt
    -1, // 21 J = XC -> ambiguous 1st nt
    -1, // 22 O = XG -> ambiguous 1st nt
    -1, // 23 U = XU -> ambiguous 1st nt
    -1  // 24 X = XX -> ambiguous 1st nt
};

static inline int ceil_div_signed(int a, int m) {
    if (a >= 0) return (a + m - 1) / m;
    return -((-a) / m);
}

struct MmapFile {
    void* ptr = nullptr;
    size_t size = 0;
    int fd = -1;
    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st {};
        if (fstat(fd, &st) != 0) { ::close(fd); fd = -1; return false; }
        size = static_cast<size_t>(st.st_size);
        if (size == 0) return true;
        ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) { ptr = nullptr; ::close(fd); fd = -1; return false; }
        return true;
    }
    ~MmapFile() {
        if (ptr && size > 0) munmap(ptr, size);
        if (fd >= 0) ::close(fd);
    }
};

struct RawSeqRec {
    std::string name;
    std::string desc;
    std::string raw_seq;
    ESL_SQ* sq_fwd = nullptr;
    ESL_SQ* sq_rev = nullptr;
};

static double now_sec() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

static double select_infernal_F1(const std::string& mode, double Z_Mb, int nbps, double f1_override) {
    if (f1_override > 0.0) return f1_override;
    if (mode == "hmmonly" || nbps == 0) return 0.02;
    if (mode == "rfam") return 0.06;
    // Exact cm_pipeline.c:622-666 default F1 table
    if (Z_Mb >= 20000.0 - 1e-5) return 0.06;
    if (Z_Mb >= 200.0   - 1e-5) return 0.15;
    return 0.35;
}

// Compute exact CPU scalar ungapped Kadane max score on a 2Di byte array using PSSM [25][M]
static int cpu_scalar_kadane_2di(const uint8_t* seq2di, int L, const int8_t* pssm, int M) {
    if (L <= 0 || M <= 0) return 0;
    std::vector<int> prev(M, 0), curr(M, 0);
    int best = 0;
    for (int i = 0; i < L; i++) {
        uint8_t sym = seq2di[i];
        if (sym >= 25) sym = 24;
        const int8_t* row = pssm + static_cast<size_t>(sym) * M;
        int v0 = row[0];
        curr[0] = v0 > 0 ? v0 : 0;
        if (curr[0] > best) best = curr[0];
        for (int c = 1; c < M; c++) {
            int v = prev[c - 1] + static_cast<int>(row[c]);
            curr[c] = v > 0 ? v : 0;
            if (curr[c] > best) best = curr[c];
        }
        prev.swap(curr);
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s <cm_file> <raw_fasta> <targetDB_gpu_prefix> "
            "[--mode default|rfam|hmmonly] [--F1 float] [--toponly] [--no-int8] "
            "[--raw-lookup path] [--warmup] [--skip-cpu-env] [--skip-cpu-oracle] "
            "[--out-json path] [--dump-passed-fa path] [--dump-chunk-scores path]\n", argv[0]);
        return 2;
    }

    std::string cm_path = argv[1];
    std::string raw_fa_path = argv[2];
    std::string gpu_db_prefix = argv[3];
    std::string mode = "default";
    double f1_override = -1.0;
    bool toponly = false;
    bool allow_int8 = true;
    std::string raw_lookup_path;
    bool do_warmup = false;
    bool skip_cpu_env = false;
    bool skip_cpu_oracle = false;
    std::string out_json_path;
    std::string dump_fa_path;
    std::string dump_chunk_scores_path;

    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--F1" && i + 1 < argc) f1_override = std::atof(argv[++i]);
        else if (a == "--toponly") toponly = true;
        else if (a == "--no-int8") allow_int8 = false;
        else if (a == "--raw-lookup" && i + 1 < argc) raw_lookup_path = argv[++i];
        else if (a == "--warmup") do_warmup = true;
        else if (a == "--skip-cpu-env") skip_cpu_env = true;
        else if (a == "--skip-cpu-oracle") skip_cpu_oracle = true;
        else if (a == "--out-json" && i + 1 < argc) out_json_path = argv[++i];
        else if (a == "--dump-passed-fa" && i + 1 < argc) dump_fa_path = argv[++i];
        else if (a == "--dump-chunk-scores" && i + 1 < argc) dump_chunk_scores_path = argv[++i];
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    // 1. Load raw FASTA via Easel (both raw ASCII for replay + digital RNA for p7_SSVFilter_longtarget)
    ESL_ALPHABET* abc = esl_alphabet_Create(eslRNA);
    std::vector<RawSeqRec> parents;
    std::unordered_map<std::string, std::vector<size_t>> name_to_parents;
    uint64_t total_residues = 0;

    {
        // Read raw FASTA text first to preserve exact ASCII sequences for Track A replay
        std::ifstream fin(raw_fa_path);
        if (!fin) { std::fprintf(stderr, "Failed to open raw FASTA: %s\n", raw_fa_path.c_str()); return 1; }
        std::string ln;
        RawSeqRec cur;
        bool in_rec = false;
        while (std::getline(fin, ln)) {
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            if (ln.empty()) continue;
            if (ln[0] == '>') {
                if (in_rec) parents.push_back(std::move(cur));
                cur = RawSeqRec{};
                in_rec = true;
                size_t sp = ln.find_first_of(" \t", 1);
                if (sp == std::string::npos) {
                    cur.name = ln.substr(1);
                    cur.desc = "";
                } else {
                    cur.name = ln.substr(1, sp - 1);
                    size_t d0 = ln.find_first_not_of(" \t", sp);
                    cur.desc = (d0 == std::string::npos) ? "" : ln.substr(d0);
                }
            } else if (in_rec) {
                cur.raw_seq += ln;
            }
        }
        if (in_rec) parents.push_back(std::move(cur));
    }

    // Also digitize via Easel esl_sqio so dsq is 100% identical to cmsearch!
    {
        ESL_SQFILE* sqfp = nullptr;
        int st = esl_sqfile_OpenDigital(abc, raw_fa_path.c_str(), eslSQFILE_FASTA, nullptr, &sqfp);
        if (st != eslOK) { std::fprintf(stderr, "esl_sqfile_OpenDigital failed: %d\n", st); return 1; }
        size_t idx = 0;
        while (true) {
            ESL_SQ* sq = esl_sq_CreateDigital(abc);
            st = esl_sqio_Read(sqfp, sq);
            if (st == eslEOF) { esl_sq_Destroy(sq); break; }
            if (st != eslOK) { std::fprintf(stderr, "esl_sqio_Read failed at %zu: %d\n", idx, st); return 1; }
            assert(idx < parents.size());
            parents[idx].sq_fwd = sq;
            total_residues += static_cast<uint64_t>(sq->n);
            if (!toponly) {
                ESL_SQ* rc = esl_sq_CreateDigital(abc);
                esl_sq_Copy(sq, rc);
                esl_sq_ReverseComplement(rc);
                parents[idx].sq_rev = rc;
            }
            name_to_parents[parents[idx].name].push_back(idx);
            idx++;
        }
        assert(idx == parents.size());
        esl_sqfile_Close(sqfp);
    }

    const size_t n_parents = parents.size();
    const double Z_Mb = (toponly ? 1.0 : 2.0) * static_cast<double>(total_residues) / 1e6;
    std::printf("Loaded %zu raw parent seqs (total_res=%llu, Z_Mb=%.4f, toponly=%d)\n",
                n_parents, (unsigned long long)total_residues, Z_Mb, (int)toponly);

    // 2. Load padded Riboseek GPU database + map every GPU entry -> parent_idx
    MmapFile db_data, hdr_data;
    if (!db_data.open(gpu_db_prefix)) {
        std::fprintf(stderr, "Failed to mmap GPU DB: %s\n", gpu_db_prefix.c_str());
        return 1;
    }
    if (!hdr_data.open(gpu_db_prefix + "_h")) {
        std::fprintf(stderr, "Failed to mmap GPU DB header: %s_h\n", gpu_db_prefix.c_str());
        return 1;
    }

    std::vector<size_t> offsets;
    std::vector<int32_t> lengths;
    std::vector<uint32_t> gpu_keys;
    {
        std::ifstream idx_in(gpu_db_prefix + ".index");
        if (!idx_in) { std::fprintf(stderr, "Failed to open %s.index\n", gpu_db_prefix.c_str()); return 1; }
        uint32_t key; size_t off, len;
        while (idx_in >> key >> off >> len) {
            gpu_keys.push_back(key);
            offsets.push_back(off);
            lengths.push_back(static_cast<int32_t>(len - 2));
        }
        if (!offsets.empty()) offsets.push_back(offsets.back() + lengths.back());
    }
    const size_t db_entries = lengths.size();

    // Read _h.index to map each GPU entry to parent_idx in parents[]
    std::vector<int64_t> entry_to_parent(db_entries, -1);
    std::vector<uint8_t> parent_covered(n_parents, 0);
    {
        std::unordered_map<uint32_t, std::pair<size_t, size_t>> hdr_map;
        hdr_map.reserve(db_entries * 2);
        std::ifstream hidx(gpu_db_prefix + "_h.index");
        if (!hidx) { std::fprintf(stderr, "Failed to open %s_h.index\n", gpu_db_prefix.c_str()); return 1; }
        uint32_t key; size_t off, len;
        while (hidx >> key >> off >> len) hdr_map[key] = {off, len};

        // If split DB is used, map raw_db internal key -> parent_idx via raw_db.lookup
        // (createdb shuffles keys by default, so split_h stores raw_db key, NOT FASTA row index!)
        std::unordered_map<int64_t, size_t> raw_key_to_parent;
        if (!raw_lookup_path.empty()) {
            std::ifstream lf(raw_lookup_path);
            if (!lf) { std::fprintf(stderr, "Failed to open --raw-lookup: %s\n", raw_lookup_path.c_str()); return 1; }
            std::unordered_map<std::string, size_t> ldup;
            std::string line;
            while (std::getline(lf, line)) {
                if (line.empty()) continue;
                std::istringstream iss(line);
                int64_t rkey = -1;
                std::string fname;
                if (!(iss >> rkey >> fname)) continue;
                auto mit = name_to_parents.find(fname);
                if (mit == name_to_parents.end()) {
                    std::fprintf(stderr, "raw-lookup entry '%s' (key=%lld) not found in raw FASTA\n",
                                 fname.c_str(), (long long)rkey);
                    return 1;
                }
                const auto& vec = mit->second;
                size_t ci = ldup[fname]++;
                raw_key_to_parent[rkey] = vec[std::min(ci, vec.size() - 1)];
            }
        }

        std::unordered_map<std::string, size_t> dup_cursor;
        const char* hbase = static_cast<const char*>(hdr_data.ptr);
        for (size_t id = 0; id < db_entries; id++) {
            auto it = hdr_map.find(gpu_keys[id]);
            if (it == hdr_map.end()) {
                std::fprintf(stderr, "Missing header for gpu entry %zu (key=%u)\n", id, gpu_keys[id]);
                return 1;
            }
            const char* hp = hbase + it->second.first;
            size_t hlen = it->second.second;
            while (hlen > 0 && (hp[hlen - 1] == '\0' || hp[hlen - 1] == '\n' || hp[hlen - 1] == '\r')) hlen--;
            std::string hstr(hp, hlen);
            size_t sp = hstr.find_first_of(" \t");
            std::string tok = (sp == std::string::npos) ? hstr : hstr.substr(0, sp);

            int64_t pidx = -1;
            if (!raw_lookup_path.empty()) {
                int64_t rkey = std::stoll(tok);
                auto rit = raw_key_to_parent.find(rkey);
                if (rit == raw_key_to_parent.end()) {
                    std::fprintf(stderr, "Split raw key %lld not found in %s\n", (long long)rkey, raw_lookup_path.c_str());
                    return 1;
                }
                pidx = static_cast<int64_t>(rit->second);
            } else {
                auto mit = name_to_parents.find(tok);
                if (mit == name_to_parents.end()) {
                    std::fprintf(stderr, "Header token '%s' not found in raw FASTA\n", tok.c_str());
                    return 1;
                }
                const auto& vec = mit->second;
                size_t cur_i = dup_cursor[tok]++;
                pidx = static_cast<int64_t>(vec[std::min(cur_i, vec.size() - 1)]);
            }
            // Length invariant: chunk length can never exceed parent sequence length
            if (lengths[id] > static_cast<int32_t>(parents[static_cast<size_t>(pidx)].sq_fwd->n)) {
                std::fprintf(stderr, "FATAL chunk length mismatch: gpu_entry=%zu len=%d > parent=%lld (%s) len=%lld\n",
                             id, lengths[id], (long long)pidx,
                             parents[static_cast<size_t>(pidx)].name.c_str(),
                             (long long)parents[static_cast<size_t>(pidx)].sq_fwd->n);
                return 1;
            }
            entry_to_parent[id] = pidx;
            parent_covered[static_cast<size_t>(pidx)] = 1;
        }
    }
    size_t uncovered = 0;
    for (size_t p = 0; p < n_parents; p++) if (!parent_covered[p]) uncovered++;
    if (uncovered > 0) {
        std::fprintf(stderr, "FATAL: %zu / %zu raw parent sequences missing from GPU DB!\n", uncovered, n_parents);
        return 1;
    }
    std::printf("Mapped %zu GPU DB entries -> %zu parents (100%% parent coverage verified)\n", db_entries, n_parents);

    // 3. Load DB onto H800 via libmarv ONCE
    double t_load0 = now_sec();
    Marv marv(db_entries, 25);
    void* db_handle = marv.loadDb(
        const_cast<char*>(static_cast<const char*>(db_data.ptr)),
        offsets.data(),
        lengths.data(),
        db_data.size
    );
    marv.setDb(db_handle);
    marv.prefetch();
    double gpu_load_s = now_sec() - t_load0;
    std::printf("libmarv H800 loadDb+prefetch: %.3fs\n", gpu_load_s);

    // Allocate full-DB result buffer (topN = db_entries -> ZERO top-K truncation!)
    std::vector<Marv::Result> marv_res(db_entries, Marv::Result(0, 0, -1, -1));

    double gpu_warmup_s = 0.0;
    if (do_warmup) {
        double tw0 = now_sec();
        std::vector<char> wq(16, 0);
        std::vector<int8_t> wp(25 * 16, 0);
        marv.search_scoreOnly(
            marv_res.data(), wq.data(), 16, wp.data(),
            static_cast<int>(db_entries), Marv::GAPLESS, 0, 0, allow_int8, true
        );
        gpu_warmup_s = now_sec() - tw0;
        std::printf("libmarv H800 warmup kernel: %.3fs\n", gpu_warmup_s);
    }

    // 4. Pre-scan CM file headers (Infernal 1.1.3 cm_file_Read can return eslEOF silently if a trailing CM lacks its HMMER3/f block!)
    int n_infernal_hdrs = 0, n_hmmer_hdrs = 0;
    {
        std::ifstream cm_scan(cm_path);
        if (!cm_scan) {
            std::fprintf(stderr, "Failed to open CM file for integrity check: %s\n", cm_path.c_str());
            return 1;
        }
        std::string ln;
        while (std::getline(cm_scan, ln)) {
            if (ln.rfind("INFERNAL1/", 0) == 0) n_infernal_hdrs++;
            else if (ln.rfind("HMMER3/", 0) == 0) n_hmmer_hdrs++;
        }
    }
    if (n_infernal_hdrs <= 0 || n_infernal_hdrs != n_hmmer_hdrs) {
        std::fprintf(stderr,
            "FATAL truncated/malformed CM file '%s': INFERNAL1/ headers=%d != HMMER3/ headers=%d\n",
            cm_path.c_str(), n_infernal_hdrs, n_hmmer_hdrs);
        return 1;
    }

    // Read and process every CM in cm_path
    CM_FILE* cmfp = nullptr;
    char errbuf[eslERRBUFSIZE];
    if (cm_file_Open(const_cast<char*>(cm_path.c_str()), nullptr, FALSE, &cmfp, errbuf) != eslOK) {
        std::fprintf(stderr, "cm_file_Open failed: %s\n", errbuf);
        return 1;
    }

    struct ModelReport {
        std::string name;
        std::string acc;
        int M = 0;
        int clen = 0;
        int cmW = 0;
        int maxW = 0;
        int nbps = 0;
        std::string pass_type;
        double F1 = 0.0;
        int B = 0;
        int T = 0;
        int bias_b = 0;
        int scale_m = 1;
        int G_thresh = 0;
        int min_w = 0;
        int max_w = 0;
        bool fallback_all = false;
        double gpu_fwd_s = 0.0;
        double gpu_rev_s = 0.0;
        double cpu_ssv_s = 0.0;
        uint64_t native_pos_fwd = 0, native_pos_rev = 0, native_pos_union = 0;
        uint64_t cpu_env_pos_fwd = 0, cpu_env_pos_rev = 0;
        uint64_t gpu_pos_fwd = 0, gpu_pos_rev = 0, gpu_pos_union = 0;
        uint64_t fn_gpu_vs_native_fwd = 0, fn_gpu_vs_native_rev = 0;
        uint64_t fn_gpu_vs_cpu_env_fwd = 0, fn_gpu_vs_cpu_env_rev = 0;
        int max_diff_gpu_vs_cpu_env_fwd = 0, max_diff_gpu_vs_cpu_env_rev = 0;
        int max_chunk_diff_fwd = 0, max_chunk_diff_rev = 0;
        bool chunk_perm_exact = true;
        int max_gpu_score_seen = 0;
        uint64_t overflow_gt255_seqs = 0;
        uint64_t overflow_gt2048_seqs = 0;
        std::string first_fn_witness;
    };
    std::vector<ModelReport> reports;

    std::ofstream chunk_fout;
    if (!dump_chunk_scores_path.empty()) {
        chunk_fout.open(dump_chunk_scores_path);
        if (!chunk_fout) {
            std::fprintf(stderr, "Failed to open --dump-chunk-scores: %s\n", dump_chunk_scores_path.c_str());
            return 1;
        }
        chunk_fout << "model_idx\tmodel_name\tM\tchunk_id\tparent_idx\tgpu_fwd\tgpu_rev\tcpu_env_fwd\tcpu_env_rev\tG_thresh\n";
    }

    CM_t* cm = nullptr;
    int cm_idx = 0;
    int rstat = eslOK;
    while ((rstat = cm_file_Read(cmfp, TRUE, &abc, &cm)) == eslOK) {
        cm_idx++;
        if (cm->fp7 == nullptr) {
            std::fprintf(stderr, "CM %s has no filter p7 HMM!\n", cm->name);
            return 1;
        }
        int nbps = CMCountNodetype(cm, MATP_nd);
        int maxW = std::max(cm->W, static_cast<int>(1.25 * cm->clen));
        double cur_F1 = select_infernal_F1(mode, Z_Mb, nbps, f1_override);
        bool is_hmmonly = (mode == "hmmonly" || nbps == 0);

        P7_BG* bg = p7_bg_Create(abc);
        P7_PROFILE* gm = p7_profile_Create(cm->fp7->M, abc);
        P7_OPROFILE* om = p7_oprofile_Create(cm->fp7->M, abc);
        p7_ProfileConfig(cm->fp7, bg, gm, 100, p7_LOCAL);
        p7_oprofile_Convert(gm, om);
        P7_SCOREDATA* msvdata = p7_hmm_ScoreDataCreate(om, FALSE);

        // Exact runtime MSV length & threshold computation matching cm_pipeline.c:2639 + msvfilter.c:312-333
        p7_bg_SetLength(bg, maxW);
        p7_oprofile_ReconfigMSVLength(om, maxW);
        om->max_length = maxW;

        float nullsc = 0.0f;
        p7_bg_NullOne(bg, nullptr, maxW, &nullsc);
        float invP = esl_gumbel_invsurv(cur_F1, om->evparam[p7_MMU], om->evparam[p7_MLAMBDA]);
        int T = static_cast<int>(std::ceil(
            ((nullsc + (invP * eslCONST_LOG2) + 3.0) * om->scale_b) + om->base_b + om->tec_b + om->tjb_b
        ));
        uint8_t tjbm = static_cast<uint8_t>(static_cast<int8_t>(om->tjb_b) + static_cast<int8_t>(om->tbm_b));
        int B = (om->base_b > tjbm) ? (static_cast<int>(om->base_b) - static_cast<int>(tjbm)) : 0;

        const int M = om->M;
        const int Kp = abc->Kp;
        const int Q = p7O_NQB(M);

        // Verify unstriped om->rbv[a] matches msvdata->ssv_scores[k * Kp + a] for ALL a, k!
        for (int a = 0; a < Kp; a++) {
            for (int k = 1; k <= M; k++) {
                int q = (k - 1) % Q;
                int lane = (k - 1) / Q;
                uint8_t rbv_val = reinterpret_cast<const uint8_t*>(&om->rbv[a][q])[lane];
                uint8_t ssv_val = msvdata->ssv_scores[k * Kp + a];
                if (rbv_val != ssv_val) {
                    std::fprintf(stderr, "FATAL rbv mismatch at a=%d k=%d: rbv=%u ssv=%u\n", a, k, rbv_val, ssv_val);
                    return 1;
                }
            }
        }

        // Compute exact signed weights w[a, k] = om->bias_b - ssv_scores[k * Kp + a]
        // and 2Di upper-envelope w_fwd[25][M], w_rev[25][M]
        std::vector<int> w_fwd(25 * M, 0), w_rev(25 * M, 0);
        int min_w = 1000000, max_w = -1000000;
        for (int k = 1; k <= M; k++) {
            int c_fwd = k - 1;
            int c_rev = M - k;
            // Max over all Easel alphabet symbols [0..Kp-1] (canonical + all IUPAC degeneracies + N + gap/missing)
            int max_deg = -1000000;
            for (int a = 0; a < Kp; a++) {
                int w = static_cast<int>(om->bias_b) - static_cast<int>(msvdata->ssv_scores[k * Kp + a]);
                if (w > max_deg) max_deg = w;
            }
            for (int s = 0; s < 25; s++) {
                int n1 = DINUC_FIRST_NT[s];
                int wf = (n1 >= 0)
                    ? (static_cast<int>(om->bias_b) - static_cast<int>(msvdata->ssv_scores[k * Kp + n1]))
                    : max_deg;
                int wr = (n1 >= 0)
                    ? (static_cast<int>(om->bias_b) - static_cast<int>(msvdata->ssv_scores[k * Kp + (3 - n1)]))
                    : max_deg;
                w_fwd[s * M + c_fwd] = wf;
                w_rev[s * M + c_rev] = wr;
                if (wf < min_w) min_w = wf;
                if (wf > max_w) max_w = wf;
                if (wr < min_w) min_w = wr;
                if (wr > max_w) max_w = wr;
            }
        }

        // Choose smallest positive integer scale m such that max_w <= 127 * m (always m=1 since bias_b <= 30)
        int m = (max_w <= 127) ? 1 : ((max_w + 126) / 127);
        std::vector<int8_t> q_fwd(25 * M, 0), q_rev(25 * M, 0);
        for (int idx = 0; idx < 25 * M; idx++) {
            int qf = ceil_div_signed(w_fwd[idx], m);
            int qr = ceil_div_signed(w_rev[idx], m);
            if (qf < -128) qf = -128; // clamping negative UPWARD preserves m * q >= w!
            if (qr < -128) qr = -128;
            assert(qf >= -128 && qf <= 127 && m * qf >= w_fwd[idx]);
            assert(qr >= -128 && qr <= 127 && m * qr >= w_rev[idx]);
            q_fwd[idx] = static_cast<int8_t>(qf);
            q_rev[idx] = static_cast<int8_t>(qr);
        }

        bool fallback_all = (T <= B || T > 255);
        int G_thresh = fallback_all ? 0 : ceil_div_signed(T - B, m);

        ModelReport rep;
        rep.name = cm->name ? cm->name : "";
        rep.acc = cm->acc ? cm->acc : "";
        rep.M = M; rep.clen = cm->clen; rep.cmW = cm->W; rep.maxW = maxW; rep.nbps = nbps;
        rep.pass_type = is_hmmonly ? "HMM_ONLY" : (mode == "rfam" ? "RFAM_CM" : "STD_CM");
        rep.F1 = cur_F1; rep.B = B; rep.T = T; rep.bias_b = om->bias_b;
        rep.scale_m = m; rep.G_thresh = G_thresh; rep.min_w = min_w; rep.max_w = max_w;
        rep.fallback_all = fallback_all;

        // Run GPU libmarv scans (FWD + REV) and verify exact full-DB chunk-key permutation!
        std::vector<char> dummy_q(M, 0);
        std::vector<int> gpu_score_fwd(n_parents, -1), gpu_score_rev(n_parents, -1);
        std::vector<int> gpu_chunk_fwd(db_entries, -1), gpu_chunk_rev(db_entries, -1);
        std::vector<uint8_t> gpu_pass_fwd(n_parents, fallback_all ? 1 : 0);
        std::vector<uint8_t> gpu_pass_rev(n_parents, (!toponly && fallback_all) ? 1 : 0);

        {
            double tg0 = now_sec();
            Marv::Stats st = marv.search_scoreOnly(
                marv_res.data(), dummy_q.data(), M, q_fwd.data(),
                static_cast<int>(db_entries), Marv::GAPLESS, 0, 0, allow_int8, true
            );
            rep.gpu_fwd_s = now_sec() - tg0;
            if (st.results != db_entries) {
                std::fprintf(stderr, "FATAL FWD topN truncated: got %zu != %zu\n", st.results, db_entries);
                return 1;
            }
            std::vector<uint8_t> seen(db_entries, 0);
            for (size_t r = 0; r < st.results; r++) {
                uint32_t cid = marv_res[r].id;
                if (cid >= db_entries || seen[cid]) {
                    std::fprintf(stderr, "FATAL FWD chunk key invalid/duplicate: id=%u\n", cid);
                    rep.chunk_perm_exact = false;
                    return 1;
                }
                seen[cid] = 1;
                size_t p = static_cast<size_t>(entry_to_parent[cid]);
                int sc = marv_res[r].score;
                gpu_chunk_fwd[cid] = sc;
                if (sc > gpu_score_fwd[p]) gpu_score_fwd[p] = sc;
                if (sc > rep.max_gpu_score_seen) rep.max_gpu_score_seen = sc;
                if (sc > 255) rep.overflow_gt255_seqs++;
                if (sc > 2048) rep.overflow_gt2048_seqs++;
                if (sc >= G_thresh) gpu_pass_fwd[p] = 1;
            }
        }
        if (!toponly) {
            double tg0 = now_sec();
            Marv::Stats st = marv.search_scoreOnly(
                marv_res.data(), dummy_q.data(), M, q_rev.data(),
                static_cast<int>(db_entries), Marv::GAPLESS, 0, 0, allow_int8, true
            );
            rep.gpu_rev_s = now_sec() - tg0;
            if (st.results != db_entries) {
                std::fprintf(stderr, "FATAL REV topN truncated: got %zu != %zu\n", st.results, db_entries);
                return 1;
            }
            std::vector<uint8_t> seen(db_entries, 0);
            for (size_t r = 0; r < st.results; r++) {
                uint32_t cid = marv_res[r].id;
                if (cid >= db_entries || seen[cid]) {
                    std::fprintf(stderr, "FATAL REV chunk key invalid/duplicate: id=%u\n", cid);
                    rep.chunk_perm_exact = false;
                    return 1;
                }
                seen[cid] = 1;
                size_t p = static_cast<size_t>(entry_to_parent[cid]);
                int sc = marv_res[r].score;
                gpu_chunk_rev[cid] = sc;
                if (sc > gpu_score_rev[p]) gpu_score_rev[p] = sc;
                if (sc > rep.max_gpu_score_seen) rep.max_gpu_score_seen = sc;
                if (sc > 255) rep.overflow_gt255_seqs++;
                if (sc > 2048) rep.overflow_gt2048_seqs++;
                if (sc >= G_thresh) gpu_pass_rev[p] = 1;
            }
        }

        // Optional CPU scalar upper-envelope verification directly on GPU DB bytes (per-chunk AND per-parent!)
        std::vector<int> cpu_env_fwd(n_parents, -1), cpu_env_rev(n_parents, -1);
        std::vector<int> cpu_chunk_fwd(db_entries, -1), cpu_chunk_rev(db_entries, -1);
        if (!skip_cpu_env) {
            const uint8_t* raw_gpu = static_cast<const uint8_t*>(db_data.ptr);
            for (size_t id = 0; id < db_entries; id++) {
                size_t p = static_cast<size_t>(entry_to_parent[id]);
                const uint8_t* s2di = raw_gpu + offsets[id];
                int slen = lengths[id];
                int sf = cpu_scalar_kadane_2di(s2di, slen, q_fwd.data(), M);
                cpu_chunk_fwd[id] = sf;
                int dcf = std::abs(gpu_chunk_fwd[id] - sf);
                if (dcf > rep.max_chunk_diff_fwd) rep.max_chunk_diff_fwd = dcf;
                if (sf > cpu_env_fwd[p]) cpu_env_fwd[p] = sf;
                if (!toponly) {
                    int sr = cpu_scalar_kadane_2di(s2di, slen, q_rev.data(), M);
                    cpu_chunk_rev[id] = sr;
                    int dcr = std::abs(gpu_chunk_rev[id] - sr);
                    if (dcr > rep.max_chunk_diff_rev) rep.max_chunk_diff_rev = dcr;
                    if (sr > cpu_env_rev[p]) cpu_env_rev[p] = sr;
                }
            }
        }
        if (chunk_fout.is_open()) {
            for (size_t id = 0; id < db_entries; id++) {
                chunk_fout << cm_idx << '\t' << rep.name << '\t' << M << '\t' << id << '\t'
                           << entry_to_parent[id] << '\t' << gpu_chunk_fwd[id] << '\t' << gpu_chunk_rev[id]
                           << '\t' << cpu_chunk_fwd[id] << '\t' << cpu_chunk_rev[id] << '\t' << G_thresh << '\n';
            }
        }

        // Run native CPU Infernal p7_SSVFilter_longtarget oracle on EVERY parent sequence (both strands)
        if (!skip_cpu_oracle) {
            P7_OMX* oxf = p7_omx_Create(M, 0, 0);
            double tc0 = now_sec();
            for (size_t p = 0; p < n_parents; p++) {
                // FWD
                P7_HMM_WINDOWLIST wlist_f;
                p7_hmmwindow_init(&wlist_f);
                int st_f = p7_SSVFilter_longtarget(parents[p].sq_fwd->dsq, parents[p].sq_fwd->n, om, oxf, msvdata, bg, cur_F1, &wlist_f);
                if (st_f != eslOK) {
                    std::fprintf(stderr, "FATAL p7_SSVFilter_longtarget FWD error %d at parent=%zu\n", st_f, p);
                    return 1;
                }
                bool nat_f = (wlist_f.count > 0);
                if (wlist_f.windows) free(wlist_f.windows);

                bool nat_r = false;
                if (!toponly) {
                    P7_HMM_WINDOWLIST wlist_r;
                    p7_hmmwindow_init(&wlist_r);
                    int st_r = p7_SSVFilter_longtarget(parents[p].sq_rev->dsq, parents[p].sq_rev->n, om, oxf, msvdata, bg, cur_F1, &wlist_r);
                    if (st_r != eslOK) {
                        std::fprintf(stderr, "FATAL p7_SSVFilter_longtarget REV error %d at parent=%zu\n", st_r, p);
                        return 1;
                    }
                    nat_r = (wlist_r.count > 0);
                    if (wlist_r.windows) free(wlist_r.windows);
                }

                if (nat_f) rep.native_pos_fwd++;
                if (nat_r) rep.native_pos_rev++;
                if (nat_f || nat_r) rep.native_pos_union++;
                if (gpu_pass_fwd[p]) rep.gpu_pos_fwd++;
                if (gpu_pass_rev[p]) rep.gpu_pos_rev++;
                if (gpu_pass_fwd[p] || gpu_pass_rev[p]) rep.gpu_pos_union++;

                if (nat_f && !gpu_pass_fwd[p]) {
                    rep.fn_gpu_vs_native_fwd++;
                    if (rep.first_fn_witness.empty()) {
                        std::ostringstream oss;
                        oss << "FWD parent=" << p << " (" << parents[p].name << ", L=" << parents[p].sq_fwd->n
                            << ") gpu_sc=" << gpu_score_fwd[p] << " cpu_env=" << cpu_env_fwd[p]
                            << " G_thresh=" << G_thresh << " T=" << T << " B=" << B;
                        rep.first_fn_witness = oss.str();
                    }
                }
                if (nat_r && !gpu_pass_rev[p]) {
                    rep.fn_gpu_vs_native_rev++;
                    if (rep.first_fn_witness.empty()) {
                        std::ostringstream oss;
                        oss << "REV parent=" << p << " (" << parents[p].name << ", L=" << parents[p].sq_fwd->n
                            << ") gpu_sc=" << gpu_score_rev[p] << " cpu_env=" << cpu_env_rev[p]
                            << " G_thresh=" << G_thresh << " T=" << T << " B=" << B;
                        rep.first_fn_witness = oss.str();
                    }
                }
                if (!skip_cpu_env) {
                    if (cpu_env_fwd[p] >= G_thresh) {
                        rep.cpu_env_pos_fwd++;
                        if (!gpu_pass_fwd[p]) rep.fn_gpu_vs_cpu_env_fwd++;
                    }
                    int df = std::abs(gpu_score_fwd[p] - cpu_env_fwd[p]);
                    if (df > rep.max_diff_gpu_vs_cpu_env_fwd) rep.max_diff_gpu_vs_cpu_env_fwd = df;
                    if (!toponly) {
                        if (cpu_env_rev[p] >= G_thresh) {
                            rep.cpu_env_pos_rev++;
                            if (!gpu_pass_rev[p]) rep.fn_gpu_vs_cpu_env_rev++;
                        }
                        int dr = std::abs(gpu_score_rev[p] - cpu_env_rev[p]);
                        if (dr > rep.max_diff_gpu_vs_cpu_env_rev) rep.max_diff_gpu_vs_cpu_env_rev = dr;
                    }
                }
            }
            rep.cpu_ssv_s = now_sec() - tc0;
            p7_omx_Destroy(oxf);
        } else {
            for (size_t p = 0; p < n_parents; p++) {
                if (gpu_pass_fwd[p]) rep.gpu_pos_fwd++;
                if (gpu_pass_rev[p]) rep.gpu_pos_rev++;
                if (gpu_pass_fwd[p] || gpu_pass_rev[p]) rep.gpu_pos_union++;
            }
        }

        // Dump GPU-passed parents in exact original order if requested (for Track A cmsearch -Z replay)
        if (!dump_fa_path.empty()) {
            std::string out_p = (cm_idx == 1) ? dump_fa_path : (dump_fa_path + "." + std::to_string(cm_idx) + ".fa");
            std::ofstream fout(out_p);
            for (size_t p = 0; p < n_parents; p++) {
                if (gpu_pass_fwd[p] || gpu_pass_rev[p]) {
                    fout << ">" << parents[p].name;
                    if (!parents[p].desc.empty()) fout << " " << parents[p].desc;
                    fout << "\n" << parents[p].raw_seq << "\n";
                }
            }
        }

        double pass_pct = 100.0 * static_cast<double>(rep.gpu_pos_union) / std::max<size_t>(1, n_parents);
        double nat_pct  = 100.0 * static_cast<double>(rep.native_pos_union) / std::max<size_t>(1, n_parents);
        std::printf(
            "[%2d] %-18s M=%3d F1=%.2f B=%2d T=%3d m=%d Gthr=%3d | "
            "nat=%5llu(%.2f%%) gpu=%5llu(%.2f%%) | FN_nat=(%llu,%llu) FN_env=(%llu,%llu) maxDiff=(%d,%d) | "
            "gpu=%.3fs cpu1c=%.3fs\n",
            cm_idx, rep.name.c_str(), M, cur_F1, B, T, m, G_thresh,
            (unsigned long long)rep.native_pos_union, nat_pct,
            (unsigned long long)rep.gpu_pos_union, pass_pct,
            (unsigned long long)rep.fn_gpu_vs_native_fwd, (unsigned long long)rep.fn_gpu_vs_native_rev,
            (unsigned long long)rep.fn_gpu_vs_cpu_env_fwd, (unsigned long long)rep.fn_gpu_vs_cpu_env_rev,
            rep.max_diff_gpu_vs_cpu_env_fwd, rep.max_diff_gpu_vs_cpu_env_rev,
            rep.gpu_fwd_s + rep.gpu_rev_s, rep.cpu_ssv_s
        );
        if (!rep.first_fn_witness.empty()) {
            std::printf("  !!! FN WITNESS: %s\n", rep.first_fn_witness.c_str());
        }
        std::fflush(stdout);

        reports.push_back(std::move(rep));
        p7_hmm_ScoreDataDestroy(msvdata);
        p7_oprofile_Destroy(om);
        p7_profile_Destroy(gm);
        p7_bg_Destroy(bg);
        FreeCM(cm);
    }
    if (rstat != eslEOF) {
        std::fprintf(stderr, "FATAL cm_file_Read ended with error rstat=%d (not eslEOF) after %d models: %s\n",
                     rstat, cm_idx, cmfp->errbuf);
        cm_file_Close(cmfp);
        return 1;
    }
    if (cm_idx != n_infernal_hdrs) {
        std::fprintf(stderr, "FATAL cm_file_Read parsed %d models, expected %d INFERNAL1/ headers in %s\n",
                     cm_idx, n_infernal_hdrs, cm_path.c_str());
        cm_file_Close(cmfp);
        return 1;
    }
    cm_file_Close(cmfp);

    // Aggregate summary
    uint64_t tot_fn_nat = 0, tot_fn_env = 0, tot_nat = 0, tot_gpu = 0;
    int max_diff_all = 0;
    int max_chunk_diff_all = 0;
    double tot_gpu_s = 0.0, tot_cpu_s = 0.0;
    for (const auto& r : reports) {
        tot_fn_nat += r.fn_gpu_vs_native_fwd + r.fn_gpu_vs_native_rev;
        tot_fn_env += r.fn_gpu_vs_cpu_env_fwd + r.fn_gpu_vs_cpu_env_rev;
        tot_nat += r.native_pos_union;
        tot_gpu += r.gpu_pos_union;
        max_diff_all = std::max(max_diff_all, std::max(r.max_diff_gpu_vs_cpu_env_fwd, r.max_diff_gpu_vs_cpu_env_rev));
        max_chunk_diff_all = std::max(max_chunk_diff_all, std::max(r.max_chunk_diff_fwd, r.max_chunk_diff_rev));
        tot_gpu_s += r.gpu_fwd_s + r.gpu_rev_s;
        tot_cpu_s += r.cpu_ssv_s;
    }
    std::printf(
        "\n=== SUMMARY (%zu models, %zu parents, Z_Mb=%.3f, allow_int8=%d) ===\n"
        "  TOTAL FN (GPU vs Native SSV): %llu\n"
        "  TOTAL FN (GPU vs CPU env):    %llu (max |G_gpu - G_env| = %d)\n"
        "  Total native union passes:    %llu | GPU union passes: %llu (extra ratio: %.4fx)\n"
        "  Total GPU scan time:          %.3fs | CPU 1-core SSV time: %.3fs (1c->GPU speedup: %.1fx)\n",
        reports.size(), n_parents, Z_Mb, (int)allow_int8,
        (unsigned long long)tot_fn_nat,
        (unsigned long long)tot_fn_env, max_diff_all,
        (unsigned long long)tot_nat, (unsigned long long)tot_gpu,
        tot_nat > 0 ? (double)tot_gpu / (double)tot_nat : 1.0,
        tot_gpu_s, tot_cpu_s,
        tot_gpu_s > 0.0 ? tot_cpu_s / tot_gpu_s : 0.0
    );

    if (!out_json_path.empty()) {
        std::ofstream jf(out_json_path);
        jf << "{\n"
           << "  \"cm_path\": \"" << json_escape(cm_path) << "\",\n"
           << "  \"raw_fasta\": \"" << json_escape(raw_fa_path) << "\",\n"
           << "  \"gpu_db_prefix\": \"" << json_escape(gpu_db_prefix) << "\",\n"
           << "  \"mode\": \"" << json_escape(mode) << "\",\n"
           << "  \"toponly\": " << (toponly ? "true" : "false") << ",\n"
           << "  \"allow_int8\": " << (allow_int8 ? "true" : "false") << ",\n"
           << "  \"n_parents\": " << n_parents << ",\n"
           << "  \"db_entries\": " << db_entries << ",\n"
           << "  \"total_residues\": " << total_residues << ",\n"
           << "  \"Z_Mb\": " << std::fixed << Z_Mb << ",\n"
           << "  \"cpu_env_checked\": " << (!skip_cpu_env ? "true" : "false") << ",\n"
           << "  \"gpu_load_s\": " << gpu_load_s << ",\n"
           << "  \"gpu_warmup_s\": " << gpu_warmup_s << ",\n"
           << "  \"total_fn_gpu_vs_native\": " << tot_fn_nat << ",\n"
           << "  \"total_fn_gpu_vs_cpu_env\": " << (skip_cpu_env ? std::string("null") : std::to_string(tot_fn_env)) << ",\n"
           << "  \"max_abs_diff_gpu_vs_cpu_env\": " << (skip_cpu_env ? std::string("null") : std::to_string(max_diff_all)) << ",\n"
           << "  \"max_chunk_abs_diff_gpu_vs_cpu_env\": " << (skip_cpu_env ? std::string("null") : std::to_string(max_chunk_diff_all)) << ",\n"
           << "  \"total_native_union\": " << tot_nat << ",\n"
           << "  \"total_gpu_union\": " << tot_gpu << ",\n"
           << "  \"total_gpu_scan_s\": " << tot_gpu_s << ",\n"
           << "  \"total_cpu_1c_ssv_s\": " << tot_cpu_s << ",\n"
           << "  \"models\": [\n";
        for (size_t i = 0; i < reports.size(); i++) {
            const auto& r = reports[i];
            jf << "    {\"name\": \"" << json_escape(r.name) << "\", \"acc\": \"" << json_escape(r.acc)
               << "\", \"M\": " << r.M << ", \"clen\": " << r.clen << ", \"cmW\": " << r.cmW
               << ", \"maxW\": " << r.maxW << ", \"nbps\": " << r.nbps
               << ", \"pass_type\": \"" << r.pass_type << "\", \"F1\": " << r.F1
               << ", \"B\": " << r.B << ", \"T\": " << r.T << ", \"bias_b\": " << r.bias_b
               << ", \"m\": " << r.scale_m << ", \"G_thresh\": " << r.G_thresh
               << ", \"min_w\": " << r.min_w << ", \"max_w\": " << r.max_w
               << ", \"fallback_all\": " << (r.fallback_all ? "true" : "false")
               << ", \"native_pos_fwd\": " << r.native_pos_fwd << ", \"native_pos_rev\": " << r.native_pos_rev
               << ", \"native_pos_union\": " << r.native_pos_union
               << ", \"gpu_pos_fwd\": " << r.gpu_pos_fwd << ", \"gpu_pos_rev\": " << r.gpu_pos_rev
               << ", \"gpu_pos_union\": " << r.gpu_pos_union
               << ", \"fn_gpu_vs_native_fwd\": " << r.fn_gpu_vs_native_fwd
               << ", \"fn_gpu_vs_native_rev\": " << r.fn_gpu_vs_native_rev
               << ", \"fn_gpu_vs_cpu_env_fwd\": " << r.fn_gpu_vs_cpu_env_fwd
               << ", \"fn_gpu_vs_cpu_env_rev\": " << r.fn_gpu_vs_cpu_env_rev
               << ", \"max_diff_gpu_vs_cpu_env_fwd\": " << r.max_diff_gpu_vs_cpu_env_fwd
               << ", \"max_diff_gpu_vs_cpu_env_rev\": " << r.max_diff_gpu_vs_cpu_env_rev
               << ", \"max_chunk_diff_fwd\": " << r.max_chunk_diff_fwd
               << ", \"max_chunk_diff_rev\": " << r.max_chunk_diff_rev
               << ", \"chunk_perm_exact\": " << (r.chunk_perm_exact ? "true" : "false")
               << ", \"max_gpu_score_seen\": " << r.max_gpu_score_seen
               << ", \"overflow_gt255_seqs\": " << r.overflow_gt255_seqs
               << ", \"overflow_gt2048_seqs\": " << r.overflow_gt2048_seqs
               << ", \"gpu_fwd_s\": " << r.gpu_fwd_s << ", \"gpu_rev_s\": " << r.gpu_rev_s
               << ", \"cpu_ssv_s\": " << r.cpu_ssv_s
               << ", \"first_fn_witness\": \"" << json_escape(r.first_fn_witness) << "\"}"
               << (i + 1 < reports.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    for (auto& rec : parents) {
        if (rec.sq_fwd) esl_sq_Destroy(rec.sq_fwd);
        if (rec.sq_rev) esl_sq_Destroy(rec.sq_rev);
    }
    esl_alphabet_Destroy(abc);
    // Cleanly destroy marv before freeDb
    return (tot_fn_nat == 0 && tot_fn_env == 0 && max_chunk_diff_all == 0) ? 0 : 1;
}
