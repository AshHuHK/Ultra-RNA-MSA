/*
 * hhfilter_fast.cpp — Exact multi-threaded SIMD/POPCNT accelerator for HHfilter 2.0.15
 * on the rMSA uppercase DNA/N subset ({A,C,G,T,N,-}).
 *
 * Exits with code 42 on any unsupported option, header syntax, alphabet character,
 * or width > 4096 so the wrapper seamlessly falls back to native rMSA/bin/hhfilter.
 * Preserves 100% byte-identical output order, QSortInt middle-pivot tie behavior,
 * MAXSEQ=65535 cap, and exact float rounding thresholds.
 */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace std;

static constexpr int HH_MAXSEQ = 65535;

struct Bits3 {
    uint64_t valid = 0, a = 0, b = 0, c = 0;
};

struct Row {
    string title, text;
    vector<Bits3> enc;
    int first = -1, last = -1, length = 0;
    bool encode(int w) {
        if ((int)text.size() != w) return false;
        enc.assign((w + 63) / 64, Bits3{});
        for (int i = 0; i < w; i++) {
            char ch = text[i];
            if (ch == '-') continue;
            uint32_t code;
            switch (ch) {
                case 'A': code = 0; break;
                case 'C': code = 1; break;
                case 'G': code = 2; break;
                case 'T': code = 3; break;
                case 'N': code = 4; break;
                default:  return false;
            }
            Bits3 &bk = enc[i >> 6];
            uint64_t m = 1ULL << (i & 63);
            bk.valid |= m;
            if (code & 1u) bk.a |= m;
            if (code & 2u) bk.b |= m;
            if (code & 4u) bk.c |= m;
            if (first < 0) first = i;
            last = i;
            length++;
        }
        return length > 0;
    }
};

/* Exact reproduction of HH-suite 2.0.15 util.C QSortInt middle-pivot descending sort */
static vector<int> hh2015_permutation(const vector<Row> &rows) {
    vector<int> p(rows.size());
    iota(p.begin(), p.end(), 0);
    vector<pair<int, int>> todo = {{1, (int)rows.size() - 1}};
    while (!todo.empty()) {
        auto [l, r] = todo.back();
        todo.pop_back();
        if (l >= r) continue;
        int pivot = (r + l) / 2;
        swap(p[pivot], p[l]);
        int thr = rows[p[l]].length;
        int j = l;
        bool equal = true;
        for (int k = l + 1; k <= r; k++) {
            int x = rows[p[k]].length;
            if (x != thr) equal = false;
            if (x > thr) { j++; swap(p[k], p[j]); }
        }
        if (equal) {
            for (int k = l + 1; k < r; k++) swap(p[k], p[(r + k) / 2]);
        } else {
            swap(p[l], p[j]);
            todo.emplace_back(j + 1, r);
            todo.emplace_back(l, j - 1);
        }
    }
    return p;
}

static inline bool hh2015_reject(const Row &k, const Row &j, float frac) {
    int lo = max(k.first, j.first);
    int hi = min(k.last, j.last);
    if (hi < lo) return false;
    int enough = (int)(frac * min(k.length, hi - lo + 1) + 0.999);
    int diff = 0, comp = 0;
    const int i0 = lo >> 6, i1 = hi >> 6;
    const Bits3 *xk = k.enc.data();
    const Bits3 *yj = j.enc.data();
    for (int i = i0; i <= i1; i++) {
        uint64_t shared = xk[i].valid & yj[i].valid;
        uint64_t neq = (xk[i].a ^ yj[i].a) | (xk[i].b ^ yj[i].b) | (xk[i].c ^ yj[i].c);
        diff += __builtin_popcountll(shared & neq);
        if (diff >= enough) return false;
        comp += __builtin_popcountll(shared);
    }
    return diff < enough && (float)diff <= frac * (float)comp;
}

int main(int argc, char **argv) {
    ios::sync_with_stdio(false);
#if defined(_OPENMP)
    omp_set_num_threads(min(24, omp_get_max_threads()));
#endif
    auto numeric = [](const char *p) {
        string s(p);
        return !s.empty() && s.size() <= 3 && s.find_first_not_of("0123456789") == string::npos;
    };
    string in_path, out_path;
    int id = 90, cov = 0;
    bool has_i = false, has_o = false;
    for (int a = 1; a < argc; a++) {
        string arg = argv[a];
        if (arg == "-i" && a + 1 < argc) { in_path = argv[++a]; has_i = true; }
        else if (arg == "-o" && a + 1 < argc) { out_path = argv[++a]; has_o = true; }
        else if (arg == "-id" && a + 1 < argc) { if (!numeric(argv[a + 1])) return 42; id = atoi(argv[++a]); }
        else if (arg == "-cov" && a + 1 < argc) { if (!numeric(argv[a + 1])) return 42; cov = atoi(argv[++a]); }
        else return 42;
    }
    if (!has_i || !has_o) return 42;
    if (id < 0 || id > 100 || cov < 0 || cov > 100) return 42;

    ifstream input(in_path);
    if (!input) return 42;
    vector<Row> r;
    r.reserve(8192);
    string s;
    while (getline(input, s)) {
        if (s.empty()) return 42;
        if (s[0] == '>') {
            if ((int)r.size() >= HH_MAXSEQ) break; /* exact HHfilter 2.0.15 MAXSEQ=65535 stop */
            if (s.size() < 2 || s.find_first_of(" \t\r@#") != string::npos ||
                s.rfind(">ss_", 0) == 0 || s.rfind(">sa_", 0) == 0 ||
                s.find("Consensus") != string::npos) return 42;
            for (unsigned char c : s) if (c < 33 || c > 126) return 42;
            r.emplace_back();
            r.back().title = move(s);
        } else {
            if (r.empty() || !r.back().text.empty()) return 42;
            r.back().text = move(s);
        }
    }
    if (input.bad() || (input.fail() && !input.eof())) return 42;
    if (r.size() < 2 || r.front().title != ">query") return 42;
    int w = (int)r.front().text.size();
    if (w <= 0 || w > 4096) return 42;

    int bad = 0;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) reduction(|:bad) if (r.size() > 512)
#endif
    for (int idx = 0; idx < (int)r.size(); idx++) {
        if (!r[idx].encode(w)) bad = 1;
    }
    if (bad) return 42;

    auto p = hh2015_permutation(r);
    vector<int> accepted = {0};
    vector<int> candidates;
    candidates.reserve(r.size());
    for (int k : p) {
        if (k && 100 * r[k].length >= cov * w) candidates.push_back(k);
    }

    float frac = (float)(0.9999 - 0.01 * id);
    const int batch = (candidates.size() > 2048) ? 512 : 256;
    vector<uint8_t> maybe(batch);
    for (int i = 0; i < (int)candidates.size(); i += batch) {
        int n = min(batch, (int)candidates.size() - i);
        int old = (int)accepted.size();
#if defined(_OPENMP)
        #pragma omp parallel for schedule(dynamic, 4) if (old > 24 && n > 16)
#endif
        for (int z = 0; z < n; z++) {
            const Row &x = r[candidates[i + z]];
            bool ok = true;
            if (id < 100) {
                for (int a = 0; a < old; a++) {
                    if (hh2015_reject(x, r[accepted[a]], frac)) { ok = false; break; }
                }
            }
            maybe[z] = ok ? 1 : 0;
        }
        for (int z = 0; z < n; z++) {
            if (!maybe[z]) continue;
            int k = candidates[i + z];
            bool ok = true;
            if (id < 100) {
                for (int t = old; t < (int)accepted.size(); t++) {
                    if (hh2015_reject(r[k], r[accepted[t]], frac)) { ok = false; break; }
                }
            }
            if (ok) accepted.push_back(k);
        }
    }

    sort(accepted.begin(), accepted.end());
    FILE *fp = (out_path == "-") ? stdout : fopen(out_path.c_str(), "wb");
    if (!fp) return 42;
    static char io_buf[1 << 20];
    if (fp != stdout) setvbuf(fp, io_buf, _IOFBF, sizeof(io_buf));
    for (int j : accepted) {
        fwrite(r[j].title.data(), 1, r[j].title.size(), fp);
        fputc('\n', fp);
        fwrite(r[j].text.data(), 1, r[j].text.size(), fp);
        fputc('\n', fp);
    }
    int bad_output = ferror(fp);
    if ((fp != stdout ? fclose(fp) : fflush(fp)) != 0) bad_output = 1;
    if (bad_output && out_path != "-") remove(out_path.c_str());
    return bad_output ? 2 : 0;
}
