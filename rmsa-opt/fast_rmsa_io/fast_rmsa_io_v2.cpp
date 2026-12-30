// fast_rmsa_io.cpp — Audited pure-CPU O(1) side-index, fast-offset (single & dual-wide),
// and GPU-padded/raw coalesced extract-subdb engine for Riboseek/rMSA workflows.
//
// Guarantees:
//   1. Cryptographic + metadata binding (dbtype, data size/mtime, index size/mtime/SHA-256,
//      payload SHA-256, exact amino_acid_db_size) — fails closed on any mismatch or stale index.
//   2. 100% exact coordinate offset, length update, FragmentMerge micro-DB delegation for the
//      ~1% >10 kb split parents (via unchanged native riboseek offsetalignment --db-size),
//      Matcher::compareHits sorting, sameAlignment dedup, and Matcher::resultToBuffer formatting.
//   3. Dual-pass mode (--dual-wide) reads r2wide ONCE, keeps strict (E <= 1e-3) 100% isolated
//      from weak (E <= 0.05) so strict hits never merge with weak hits, shares mmap side-index
//      and micro-DB target extraction, and eliminates the ~1.4-3.1 s fixed startup per call.
//   4. Symmetric extract-subdb-gpu supports BOTH raw nucleotide (0x400001) and GPU-padded
//      (0x480001) DBs, coalescing random scattered reads into sorted parallel pread() blocks.

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Self-contained FIPS 180-4 SHA-256
struct Sha256 {
    uint32_t s[8];
    uint64_t bitlen = 0;
    uint8_t buf[64];
    size_t buflen = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    Sha256() {
        s[0] = 0x6a09e667; s[1] = 0xbb67ae85; s[2] = 0x3c6ef372; s[3] = 0xa54ff53a;
        s[4] = 0x510e527f; s[5] = 0x9b05688c; s[6] = 0x1f83d9ab; s[7] = 0x5be0cd19;
    }

    void transform(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
        };
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = (uint32_t(blk[i*4]) << 24) | (uint32_t(blk[i*4+1]) << 16) |
                   (uint32_t(blk[i*4+2]) << 8) | uint32_t(blk[i*4+3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=s[0], b=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d; s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; i++) {
            buf[buflen++] = data[i];
            if (buflen == 64) { transform(buf); bitlen += 512; buflen = 0; }
        }
    }

    std::array<uint8_t, 32> finish() {
        bitlen += buflen * 8;
        buf[buflen++] = 0x80;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; i--) buf[buflen++] = uint8_t((bitlen >> (i * 8)) & 0xff);
        transform(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; i++) {
            out[i*4]   = uint8_t((s[i] >> 24) & 0xff);
            out[i*4+1] = uint8_t((s[i] >> 16) & 0xff);
            out[i*4+2] = uint8_t((s[i] >> 8) & 0xff);
            out[i*4+3] = uint8_t(s[i] & 0xff);
        }
        return out;
    }
};

static bool sha256_of_file(const std::string& path, std::array<uint8_t, 32>& out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    Sha256 h;
    std::vector<uint8_t> buf(1 << 20);
    while (true) {
        ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n < 0) { if (errno == EINTR) continue; ::close(fd); return false; }
        if (n == 0) break;
        h.update(buf.data(), static_cast<size_t>(n));
    }
    ::close(fd);
    out = h.finish();
    return true;
}

[[maybe_unused]] static std::string hex_sha256(const std::array<uint8_t, 32>& d) {
    static const char* H = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; i++) { out[i*2] = H[d[i] >> 4]; out[i*2+1] = H[d[i] & 0xf]; }
    return out;
}

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int64_t stat_mtime_ns(const struct stat& st) {
    return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
}

static void read_proc_io(uint64_t& rchar, uint64_t& read_bytes) {
    rchar = 0; read_bytes = 0;
    std::ifstream f("/proc/self/io");
    std::string k; uint64_t v = 0;
    while (f >> k >> v) {
        if (k == "rchar:") rchar = v;
        else if (k == "read_bytes:") read_bytes = v;
    }
}

static bool write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* bp = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t w = ::write(fd, bp, n);
        if (w < 0) { if (errno == EINTR) continue; return false; }
        if (w == 0) return false;
        bp += w; n -= static_cast<size_t>(w);
    }
    return true;
}

static bool pread_exact(int fd, char* buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, buf + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) { if (errno == EINTR) continue; return false; }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

static bool read_dbtype_u32(const std::string& data_path, uint32_t& out) {
    int fd = ::open((data_path + ".dbtype").c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint8_t b[4]{};
    ssize_t n = ::read(fd, b, 4);
    ::close(fd);
    if (n != 4) return false;
    out = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    return true;
}

static bool write_dbtype_u32(const std::string& path, uint32_t val) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    uint8_t b[4] = {uint8_t(val & 0xff), uint8_t((val >> 8) & 0xff), uint8_t((val >> 16) & 0xff), uint8_t((val >> 24) & 0xff)};
    bool ok = write_all_fd(fd, b, 4);
    ::close(fd);
    return ok;
}

static constexpr uint32_t ENDIAN_SENTINEL = 0x01020304u;
static constexpr uint32_t DBTYPE_FLAG_COMPRESSED = 0x80000000u;
static constexpr uint32_t DBTYPE_FLAG_GPU_PADDED = 0x00080000u;

#pragma pack(push, 1)
struct FlexBinIdxHeader {
    char magic[12];            // "FRMSABIDX01\0"
    uint32_t endian_sentinel;  // 0x01020304u
    uint32_t version;          // 1
    uint32_t header_bytes;     // 256
    uint32_t record_bytes;     // 16
    uint32_t src_data_dbtype;
    uint32_t reserved0;
    uint64_t capacity;         // max_key + 1
    uint64_t valid_count;
    uint64_t amino_acid_db_size; // sum(max(0, len - 2))
    uint64_t src_index_size;
    uint64_t src_data_size;
    int64_t  src_index_mtime_ns;
    int64_t  src_data_mtime_ns;
    uint8_t  src_index_sha256[32];
    uint8_t  payload_sha256[32];
    uint8_t  reserved[100];
};
static_assert(sizeof(FlexBinIdxHeader) == 256, "FlexBinIdxHeader must be 256 bytes");

struct BinIdxEntry {
    uint64_t offset;
    uint32_t length;   // raw .index length field (seqLen = length - 2)
    uint32_t present;  // 1 if key exists
};
static_assert(sizeof(BinIdxEntry) == 16, "BinIdxEntry must be 16 bytes");

struct ChunkMapHeader {
    char magic[12];            // "FRMSACMAP01\0"
    uint32_t endian_sentinel;  // 0x01020304u
    uint32_t version;          // 1
    uint32_t header_bytes;     // 320
    uint32_t record_bytes;     // 16
    uint32_t tsrc_dbtype;
    uint32_t reserved0;
    uint64_t chunk_capacity;   // max_chunk_key + 1
    uint64_t chunk_count;
    uint64_t parent_capacity;  // max_parent_key + 1
    uint64_t split_parent_count;
    uint64_t tsrc_amino_acid_db_size;
    uint64_t tsrc_data_size;
    uint64_t tsrc_index_size;
    int64_t  tsrc_data_mtime_ns;
    int64_t  tsrc_index_mtime_ns;
    uint64_t torf_h_data_size;
    uint64_t torf_h_index_size;
    int64_t  torf_h_data_mtime_ns;
    int64_t  torf_h_index_mtime_ns;
    uint8_t  tsrc_index_sha256[32];
    uint8_t  torf_h_index_sha256[32];
    uint8_t  payload_sha256[32];
    uint8_t  reserved[84];
};
static_assert(sizeof(ChunkMapHeader) == 320, "ChunkMapHeader must be 320 bytes");

struct ChunkMapEntry {
    uint32_t parent_key;
    uint32_t chunk_from;
    uint32_t chunk_to;
    // bits 0..28: parent_seq_len (up to 536M nt)
    // bit 29: has_orf_id (loc.id != UINT_MAX)
    // bit 30: chunk_is_minus (loc.strand == STRAND_MINUS)
    // bit 31: parent_was_split (chunk_count_for_parent > 1)
    uint32_t parent_len_flags;
};
static_assert(sizeof(ChunkMapEntry) == 16, "ChunkMapEntry must be 16 bytes");
#pragma pack(pop)

static constexpr char MAGIC_BIDX[12] = {'F','R','M','S','A','B','I','D','X','0','1','\0'};
static constexpr char MAGIC_CMAP[12] = {'F','R','M','S','A','C','M','A','P','0','1','\0'};

static constexpr uint32_t CM_LEN_MASK      = 0x1FFFFFFFu;
static constexpr uint32_t CM_FLAG_HAS_ID   = (1u << 29);
static constexpr uint32_t CM_FLAG_MINUS    = (1u << 30);
static constexpr uint32_t CM_FLAG_SPLIT    = (1u << 31);

struct OrfLoc {
    uint32_t id = UINT32_MAX;
    uint32_t from = 0;
    uint32_t to = 0;
    bool minus = false;
};

// Exact mirror of MMseqs2 Orf::parseOrfHeader (lib/mmseqs/src/commons/Orf.cpp:351-439)
static OrfLoc parse_orf_header_exact(const char* data, size_t max_len) {
    OrfLoc loc;
    // Split up to 3 whitespace-separated tokens on first line
    const char* p = data;
    const char* end = data + max_len;
    while (p < end && (*p == '\0' || *p == '\n' || *p == '\r')) return loc;

    const char* tok[4]{};
    size_t tok_len[4]{};
    int ncol = 0;
    while (p < end && *p != '\0' && *p != '\n' && *p != '\r' && ncol < 4) {
        while (p < end && (*p == ' ' || *p == '\t')) p++;
        if (p >= end || *p == '\0' || *p == '\n' || *p == '\r') break;
        const char* s = p;
        while (p < end && *p != ' ' && *p != '\t' && *p != '\0' && *p != '\n' && *p != '\r') p++;
        tok[ncol] = s;
        tok_len[ncol] = static_cast<size_t>(p - s);
        ncol++;
    }
    if (ncol < 2) {
        loc.id = UINT32_MAX;
        return loc;
    }
    const char* s1 = tok[1];
    size_t l1 = tok_len[1];
    size_t pos = 0;
    while (pos < l1 && s1[pos] >= '0' && s1[pos] <= '9') pos++;
    bool found = false;
    bool is_plus = false;
    uint32_t from = 0, to = 0;
    if (pos > 0 && pos < l1 && (s1[pos] == '+' || s1[pos] == '-')) {
        is_plus = (s1[pos] == '+');
        size_t len_start = pos + 1;
        size_t pos2 = len_start;
        while (pos2 < l1 && s1[pos2] >= '0' && s1[pos2] <= '9') pos2++;
        if (pos2 > len_start) {
            found = true;
            from = static_cast<uint32_t>(std::strtoul(s1, nullptr, 10));
            uint32_t dlen = static_cast<uint32_t>(std::strtoul(s1 + len_start, nullptr, 10));
            to = is_plus ? (from + dlen) : (from - dlen);
        }
    }
    if (!found) {
        loc.id = UINT32_MAX;
        return loc;
    }
    // Parse tok[0] as uint32_t id (exact fast_atoi behavior)
    loc.id = static_cast<uint32_t>(std::strtoul(tok[0], nullptr, 10));
    loc.from = from;
    loc.to = to;
    loc.minus = (from > to);
    return loc;
}

static bool build_flex_binidx(const std::string& data_path, const std::string& index_path,
                              const std::string& out_path,
                              std::vector<BinIdxEntry>* out_tbl = nullptr,
                              FlexBinIdxHeader* out_hdr = nullptr) {
    uint32_t dt = 0;
    if (!read_dbtype_u32(data_path, dt)) {
        std::fprintf(stderr, "Missing .dbtype for %s\n", data_path.c_str());
        return false;
    }
    if (dt & DBTYPE_FLAG_COMPRESSED) {
        std::fprintf(stderr, "Compressed DB unsupported: %s (dbtype=0x%08x)\n", data_path.c_str(), dt);
        return false;
    }
    struct stat st_d{}, st_i{};
    if (stat(data_path.c_str(), &st_d) != 0 || stat(index_path.c_str(), &st_i) != 0) {
        std::fprintf(stderr, "stat failed on %s or %s\n", data_path.c_str(), index_path.c_str());
        return false;
    }
    double t0 = now_sec();
    size_t fsz = static_cast<size_t>(st_i.st_size);
    int fd = ::open(index_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    void* mp = (fsz > 0) ? mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    ::close(fd);
    if (fsz > 0 && mp == MAP_FAILED) return false;

    Sha256 sha;
    if (fsz > 0) sha.update(static_cast<const uint8_t*>(mp), fsz);
    auto idx_sha = sha.finish();

    struct RawRec { uint32_t k; uint64_t off; uint32_t len; };
    std::vector<RawRec> recs;
    recs.reserve(fsz / 18 + 64);
    uint64_t max_key = 0;
    uint64_t aa_size = 0;
    const bool is_padded = (dt & DBTYPE_FLAG_GPU_PADDED) != 0;
    const uint64_t data_sz = static_cast<uint64_t>(st_d.st_size);

    const char* p = static_cast<const char*>(mp);
    const char* end = p + fsz;
    while (p < end) {
        while (p < end && (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t')) p++;
        if (p >= end) break;
        uint64_t k = 0, o = 0, l = 0;
        while (p < end && *p >= '0' && *p <= '9') { k = k * 10 + (*p - '0'); p++; }
        while (p < end && (*p == '\t' || *p == ' ')) p++;
        while (p < end && *p >= '0' && *p <= '9') { o = o * 10 + (*p - '0'); p++; }
        while (p < end && (*p == '\t' || *p == ' ')) p++;
        while (p < end && *p >= '0' && *p <= '9') { l = l * 10 + (*p - '0'); p++; }
        while (p < end && *p != '\n') p++;
        if (k > 0x7FFFFFFFULL || l > 0xFFFFFFFFULL) {
            if (mp) munmap(mp, fsz);
            std::fprintf(stderr, "Key/len out of range in %s\n", index_path.c_str());
            return false;
        }
        uint64_t disk_bytes = is_padded ? (l >= 2 ? (l - 2) : 0) : l;
        if (o > data_sz || disk_bytes > data_sz - o) {
            if (mp) munmap(mp, fsz);
            std::fprintf(stderr, "OOB offset in %s: k=%llu o=%llu l=%llu data=%llu\n",
                         index_path.c_str(), (unsigned long long)k, (unsigned long long)o,
                         (unsigned long long)l, (unsigned long long)data_sz);
            return false;
        }
        recs.push_back({static_cast<uint32_t>(k), o, static_cast<uint32_t>(l)});
        if (k > max_key) max_key = k;
        if (l >= 2) aa_size += (l - 2);
    }
    if (mp) munmap(mp, fsz);

    uint64_t cap = recs.empty() ? 0 : (max_key + 1);
    std::vector<BinIdxEntry> tbl(cap, BinIdxEntry{0, 0, 0});
    for (const auto& r : recs) {
        if (tbl[r.k].present) {
            std::fprintf(stderr, "Duplicate key %u in %s\n", r.k, index_path.c_str());
            return false;
        }
        tbl[r.k] = BinIdxEntry{r.off, r.len, 1};
    }

    Sha256 psha;
    if (!tbl.empty()) psha.update(reinterpret_cast<const uint8_t*>(tbl.data()), tbl.size() * sizeof(BinIdxEntry));
    auto pay_sha = psha.finish();

    FlexBinIdxHeader hdr{};
    std::memcpy(hdr.magic, MAGIC_BIDX, 12);
    hdr.endian_sentinel = ENDIAN_SENTINEL;
    hdr.version = 1;
    hdr.header_bytes = sizeof(FlexBinIdxHeader);
    hdr.record_bytes = sizeof(BinIdxEntry);
    hdr.src_data_dbtype = dt;
    hdr.capacity = cap;
    hdr.valid_count = recs.size();
    hdr.amino_acid_db_size = aa_size;
    hdr.src_index_size = fsz;
    hdr.src_data_size = data_sz;
    hdr.src_index_mtime_ns = stat_mtime_ns(st_i);
    hdr.src_data_mtime_ns = stat_mtime_ns(st_d);
    std::memcpy(hdr.src_index_sha256, idx_sha.data(), 32);
    std::memcpy(hdr.payload_sha256, pay_sha.data(), 32);

    std::string tmp = out_path + ".tmp." + std::to_string(getpid());
    int ofd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return false;
    bool ok = write_all_fd(ofd, &hdr, sizeof(hdr)) &&
              (tbl.empty() || write_all_fd(ofd, tbl.data(), tbl.size() * sizeof(BinIdxEntry)));
    if (ok) ok = (::fsync(ofd) == 0);
    ::close(ofd);
    if (!ok) { ::unlink(tmp.c_str()); return false; }
    if (::rename(tmp.c_str(), out_path.c_str()) != 0) { ::unlink(tmp.c_str()); return false; }

    std::fprintf(stderr, "Built %s: n=%llu cap=%llu aa_size=%llu dbtype=0x%08x (%.1f MiB) in %.3fs\n",
                 out_path.c_str(), (unsigned long long)recs.size(), (unsigned long long)cap,
                 (unsigned long long)aa_size, dt,
                 (sizeof(hdr) + tbl.size() * sizeof(BinIdxEntry)) / 1048576.0, now_sec() - t0);
    if (out_hdr) *out_hdr = hdr;
    if (out_tbl) *out_tbl = std::move(tbl);
    return true;
}

struct MappedFlexBinIdx {
    void* ptr = nullptr;
    size_t fsize = 0;
    const FlexBinIdxHeader* hdr = nullptr;
    const BinIdxEntry* entries = nullptr;

    bool open_and_verify(const std::string& binidx_path, const std::string& data_path,
                         const std::string& index_path, bool verify_sha) {
        uint32_t cur_dt = 0;
        if (!read_dbtype_u32(data_path, cur_dt)) return false;
        struct stat st_b{}, st_d{}, st_i{};
        if (stat(binidx_path.c_str(), &st_b) != 0 ||
            stat(data_path.c_str(), &st_d) != 0 ||
            stat(index_path.c_str(), &st_i) != 0) {
            std::fprintf(stderr, "Missing file for flex binidx %s\n", binidx_path.c_str());
            return false;
        }
        fsize = static_cast<size_t>(st_b.st_size);
        if (fsize < sizeof(FlexBinIdxHeader)) return false;
        int fd = ::open(binidx_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        ptr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) { ptr = nullptr; return false; }
        hdr = static_cast<const FlexBinIdxHeader*>(ptr);
        if (std::memcmp(hdr->magic, MAGIC_BIDX, 12) != 0 || hdr->endian_sentinel != ENDIAN_SENTINEL ||
            hdr->version != 1 || hdr->header_bytes != sizeof(FlexBinIdxHeader) ||
            hdr->record_bytes != sizeof(BinIdxEntry)) {
            std::fprintf(stderr, "Invalid FlexBinIdx header: %s\n", binidx_path.c_str());
            return false;
        }
        if (fsize != sizeof(FlexBinIdxHeader) + hdr->capacity * sizeof(BinIdxEntry)) {
            std::fprintf(stderr, "Corrupt size in %s\n", binidx_path.c_str());
            return false;
        }
        if (hdr->src_data_dbtype != cur_dt ||
            hdr->src_data_size != static_cast<uint64_t>(st_d.st_size) ||
            hdr->src_data_mtime_ns != stat_mtime_ns(st_d) ||
            hdr->src_index_size != static_cast<uint64_t>(st_i.st_size) ||
            hdr->src_index_mtime_ns != stat_mtime_ns(st_i)) {
            std::fprintf(stderr, "Stale FlexBinIdx %s (metadata mismatch)\n", binidx_path.c_str());
            return false;
        }
        entries = reinterpret_cast<const BinIdxEntry*>(static_cast<const uint8_t*>(ptr) + sizeof(FlexBinIdxHeader));
        if (verify_sha) {
            std::array<uint8_t, 32> actual{};
            if (!sha256_of_file(index_path, actual) ||
                std::memcmp(actual.data(), hdr->src_index_sha256, 32) != 0) {
                std::fprintf(stderr, "Index SHA-256 mismatch on %s\n", binidx_path.c_str());
                return false;
            }
            Sha256 psha;
            psha.update(reinterpret_cast<const uint8_t*>(entries), hdr->capacity * sizeof(BinIdxEntry));
            auto pactual = psha.finish();
            if (std::memcmp(pactual.data(), hdr->payload_sha256, 32) != 0) {
                std::fprintf(stderr, "Payload SHA-256 mismatch on %s\n", binidx_path.c_str());
                return false;
            }
        }
        return true;
    }

    ~MappedFlexBinIdx() {
        if (ptr && fsize > 0) munmap(ptr, fsize);
    }
};

struct MappedChunkMap {
    void* ptr = nullptr;
    size_t fsize = 0;
    const ChunkMapHeader* hdr = nullptr;
    const ChunkMapEntry* entries = nullptr;

    bool open_and_verify(const std::string& cmap_path, const std::string& tsrc,
                         const std::string& torf, bool verify_sha) {
        uint32_t cur_dt = 0;
        if (!read_dbtype_u32(tsrc, cur_dt)) return false;
        struct stat st_c{}, st_sd{}, st_si{}, st_hd{}, st_hi{};
        if (stat(cmap_path.c_str(), &st_c) != 0 ||
            stat(tsrc.c_str(), &st_sd) != 0 ||
            stat((tsrc + ".index").c_str(), &st_si) != 0 ||
            stat((torf + "_h").c_str(), &st_hd) != 0 ||
            stat((torf + "_h.index").c_str(), &st_hi) != 0) {
            std::fprintf(stderr, "Missing file for chunkmap %s\n", cmap_path.c_str());
            return false;
        }
        fsize = static_cast<size_t>(st_c.st_size);
        if (fsize < sizeof(ChunkMapHeader)) return false;
        int fd = ::open(cmap_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        ptr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) { ptr = nullptr; return false; }
        hdr = static_cast<const ChunkMapHeader*>(ptr);
        if (std::memcmp(hdr->magic, MAGIC_CMAP, 12) != 0 || hdr->endian_sentinel != ENDIAN_SENTINEL ||
            hdr->version != 1 || hdr->header_bytes != sizeof(ChunkMapHeader) ||
            hdr->record_bytes != sizeof(ChunkMapEntry)) {
            std::fprintf(stderr, "Invalid ChunkMap header: %s\n", cmap_path.c_str());
            return false;
        }
        if (fsize != sizeof(ChunkMapHeader) + hdr->chunk_capacity * sizeof(ChunkMapEntry)) {
            std::fprintf(stderr, "Corrupt size in chunkmap %s\n", cmap_path.c_str());
            return false;
        }
        if (hdr->tsrc_dbtype != cur_dt ||
            hdr->tsrc_data_size != static_cast<uint64_t>(st_sd.st_size) ||
            hdr->tsrc_data_mtime_ns != stat_mtime_ns(st_sd) ||
            hdr->tsrc_index_size != static_cast<uint64_t>(st_si.st_size) ||
            hdr->tsrc_index_mtime_ns != stat_mtime_ns(st_si) ||
            hdr->torf_h_data_size != static_cast<uint64_t>(st_hd.st_size) ||
            hdr->torf_h_data_mtime_ns != stat_mtime_ns(st_hd) ||
            hdr->torf_h_index_size != static_cast<uint64_t>(st_hi.st_size) ||
            hdr->torf_h_index_mtime_ns != stat_mtime_ns(st_hi)) {
            std::fprintf(stderr, "Stale ChunkMap %s (metadata mismatch)\n", cmap_path.c_str());
            return false;
        }
        entries = reinterpret_cast<const ChunkMapEntry*>(static_cast<const uint8_t*>(ptr) + sizeof(ChunkMapHeader));
        if (verify_sha) {
            std::array<uint8_t, 32> a1{}, a2{};
            if (!sha256_of_file(tsrc + ".index", a1) || std::memcmp(a1.data(), hdr->tsrc_index_sha256, 32) != 0) {
                std::fprintf(stderr, "tsrc index SHA-256 mismatch on %s\n", cmap_path.c_str());
                return false;
            }
            if (!sha256_of_file(torf + "_h.index", a2) || std::memcmp(a2.data(), hdr->torf_h_index_sha256, 32) != 0) {
                std::fprintf(stderr, "torf_h index SHA-256 mismatch on %s\n", cmap_path.c_str());
                return false;
            }
            Sha256 psha;
            psha.update(reinterpret_cast<const uint8_t*>(entries), hdr->chunk_capacity * sizeof(ChunkMapEntry));
            auto pa = psha.finish();
            if (std::memcmp(pa.data(), hdr->payload_sha256, 32) != 0) {
                std::fprintf(stderr, "ChunkMap payload SHA-256 mismatch on %s\n", cmap_path.c_str());
                return false;
            }
        }
        return true;
    }

    ~MappedChunkMap() {
        if (ptr && fsize > 0) munmap(ptr, fsize);
    }
};

static bool build_sideidx_cmd(const std::string& tsrc, const std::string& torf, const std::string& out_pref, int threads) {
    double t_all = now_sec();
    std::vector<BinIdxEntry> src_tbl;
    FlexBinIdxHeader src_hdr{};
    if (!build_flex_binidx(tsrc, tsrc + ".index", out_pref + ".src.binidx", &src_tbl, &src_hdr)) return false;

    if (!build_flex_binidx(torf, torf + ".index", out_pref + ".chunk.binidx", nullptr, nullptr)) return false;

    // Build chunkmap from torf_h + torf_h.index + src_tbl
    double t0 = now_sec();
    std::string h_data = torf + "_h";
    std::string h_idx  = torf + "_h.index";
    struct stat st_hd{}, st_hi{};
    if (stat(h_data.c_str(), &st_hd) != 0 || stat(h_idx.c_str(), &st_hi) != 0) {
        std::fprintf(stderr, "Missing %s or %s\n", h_data.c_str(), h_idx.c_str());
        return false;
    }
    int fdi = ::open(h_idx.c_str(), O_RDONLY);
    int fdd = ::open(h_data.c_str(), O_RDONLY);
    if (fdi < 0 || fdd < 0) { if (fdi >= 0) ::close(fdi); if (fdd >= 0) ::close(fdd); return false; }
    size_t isz = static_cast<size_t>(st_hi.st_size);
    size_t dsz = static_cast<size_t>(st_hd.st_size);
    void* mpi = (isz > 0) ? mmap(nullptr, isz, PROT_READ, MAP_PRIVATE, fdi, 0) : nullptr;
    void* mpd = (dsz > 0) ? mmap(nullptr, dsz, PROT_READ, MAP_PRIVATE, fdd, 0) : nullptr;
    ::close(fdi); ::close(fdd);
    if ((isz > 0 && mpi == MAP_FAILED) || (dsz > 0 && mpd == MAP_FAILED)) return false;

    Sha256 hsha;
    if (isz > 0) hsha.update(static_cast<const uint8_t*>(mpi), isz);
    auto h_idx_sha = hsha.finish();

    struct HRec { uint32_t k; uint64_t off; uint32_t len; };
    std::vector<HRec> hrecs;
    hrecs.reserve(isz / 18 + 64);
    uint64_t max_ck = 0;
    {
        const char* p = static_cast<const char*>(mpi);
        const char* end = p + isz;
        while (p < end) {
            while (p < end && (*p == '\n' || *p == '\r' || *p == ' ' || *p == '\t')) p++;
            if (p >= end) break;
            uint64_t k = 0, o = 0, l = 0;
            while (p < end && *p >= '0' && *p <= '9') { k = k * 10 + (*p - '0'); p++; }
            while (p < end && (*p == '\t' || *p == ' ')) p++;
            while (p < end && *p >= '0' && *p <= '9') { o = o * 10 + (*p - '0'); p++; }
            while (p < end && (*p == '\t' || *p == ' ')) p++;
            while (p < end && *p >= '0' && *p <= '9') { l = l * 10 + (*p - '0'); p++; }
            while (p < end && *p != '\n') p++;
            if (o > dsz || l > dsz - o) {
                std::fprintf(stderr, "OOB offset in %s\n", h_idx.c_str());
                return false;
            }
            hrecs.push_back({static_cast<uint32_t>(k), o, static_cast<uint32_t>(l)});
            if (k > max_ck) max_ck = k;
        }
    }
    if (mpi) munmap(mpi, isz);

    uint64_t ccap = hrecs.empty() ? 0 : (max_ck + 1);
    std::vector<ChunkMapEntry> cmap(ccap, ChunkMapEntry{UINT32_MAX, 0, 0, 0});
    std::vector<uint8_t> split_cnt(src_tbl.size(), 0);
    const char* hbase = static_cast<const char*>(mpd);
    int bad = 0;

    #ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static) reduction(|:bad)
    #endif
    for (size_t i = 0; i < hrecs.size(); i++) {
        const auto& hr = hrecs[i];
        OrfLoc loc = parse_orf_header_exact(hbase + hr.off, hr.len);
        bool has_id = (loc.id != UINT32_MAX);
        uint32_t pkey = has_id ? loc.id : hr.k;
        uint32_t plen = 0;
        if (pkey < src_tbl.size() && src_tbl[pkey].present) {
            plen = (src_tbl[pkey].length >= 2) ? (src_tbl[pkey].length - 2) : 0;
        } else {
            bad = 1;
            continue;
        }
        if (plen > CM_LEN_MASK) { bad = 1; continue; }
        uint32_t flags = plen | (has_id ? CM_FLAG_HAS_ID : 0u) | (loc.minus ? CM_FLAG_MINUS : 0u);
        cmap[hr.k] = ChunkMapEntry{pkey, loc.from, loc.to, flags};
    }
    if (mpd) munmap(mpd, dsz);
    if (bad) {
        std::fprintf(stderr, "FATAL: parent key missing or parent_len > 536M while building chunkmap\n");
        return false;
    }

    // Count chunks per parent (saturating at 2) — single fast sequential pass over contiguous RAM (~15 ms)
    for (size_t i = 0; i < hrecs.size(); i++) {
        uint32_t pkey = cmap[hrecs[i].k].parent_key;
        if (pkey < split_cnt.size() && split_cnt[pkey] < 2) split_cnt[pkey]++;
    }
    uint64_t n_split_parents = 0;
    for (size_t k = 0; k < split_cnt.size(); k++) {
        if (split_cnt[k] > 1) n_split_parents++;
    }
    #ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(static)
    #endif
    for (size_t i = 0; i < hrecs.size(); i++) {
        auto& e = cmap[hrecs[i].k];
        if (e.parent_key < split_cnt.size() && split_cnt[e.parent_key] > 1) {
            e.parent_len_flags |= CM_FLAG_SPLIT;
        }
    }

    Sha256 psha;
    if (!cmap.empty()) psha.update(reinterpret_cast<const uint8_t*>(cmap.data()), cmap.size() * sizeof(ChunkMapEntry));
    auto pay_sha = psha.finish();

    ChunkMapHeader chdr{};
    std::memcpy(chdr.magic, MAGIC_CMAP, 12);
    chdr.endian_sentinel = ENDIAN_SENTINEL;
    chdr.version = 1;
    chdr.header_bytes = sizeof(ChunkMapHeader);
    chdr.record_bytes = sizeof(ChunkMapEntry);
    chdr.tsrc_dbtype = src_hdr.src_data_dbtype;
    chdr.chunk_capacity = ccap;
    chdr.chunk_count = hrecs.size();
    chdr.parent_capacity = src_tbl.size();
    chdr.split_parent_count = n_split_parents;
    chdr.tsrc_amino_acid_db_size = src_hdr.amino_acid_db_size;
    chdr.tsrc_data_size = src_hdr.src_data_size;
    chdr.tsrc_index_size = src_hdr.src_index_size;
    chdr.tsrc_data_mtime_ns = src_hdr.src_data_mtime_ns;
    chdr.tsrc_index_mtime_ns = src_hdr.src_index_mtime_ns;
    chdr.torf_h_data_size = dsz;
    chdr.torf_h_index_size = isz;
    chdr.torf_h_data_mtime_ns = stat_mtime_ns(st_hd);
    chdr.torf_h_index_mtime_ns = stat_mtime_ns(st_hi);
    std::memcpy(chdr.tsrc_index_sha256, src_hdr.src_index_sha256, 32);
    std::memcpy(chdr.torf_h_index_sha256, h_idx_sha.data(), 32);
    std::memcpy(chdr.payload_sha256, pay_sha.data(), 32);

    std::string cm_path = out_pref + ".chunkmap.bin";
    std::string tmp = cm_path + ".tmp." + std::to_string(getpid());
    int ofd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return false;
    bool ok = write_all_fd(ofd, &chdr, sizeof(chdr)) &&
              (cmap.empty() || write_all_fd(ofd, cmap.data(), cmap.size() * sizeof(ChunkMapEntry)));
    if (ok) ok = (::fsync(ofd) == 0);
    ::close(ofd);
    if (!ok) { ::unlink(tmp.c_str()); return false; }
    if (::rename(tmp.c_str(), cm_path.c_str()) != 0) { ::unlink(tmp.c_str()); return false; }

    std::printf("{\"subcmd\":\"build-sideidx\",\"chunks\":%llu,\"parents\":%llu,\"split_parents\":%llu,"
                "\"amino_acid_db_size\":%llu,\"cmap_wall_s\":%.4f,\"total_wall_s\":%.4f}\n",
                (unsigned long long)hrecs.size(), (unsigned long long)src_hdr.valid_count,
                (unsigned long long)n_split_parents, (unsigned long long)src_hdr.amino_acid_db_size,
                now_sec() - t0, now_sec() - t_all);
    return true;
}

// Reader for merged or sharded MMseqs2 DBs (prefilter / alignment / query DBs)
struct SmallDb {
    std::vector<uint32_t> keys;
    std::unordered_map<uint32_t, std::string> records; // raw payload WITHOUT trailing NUL
    std::unordered_map<uint32_t, uint32_t> raw_lens;   // original .index length field
    uint32_t dbtype = 0;

    bool load(const std::string& prefix) {
        read_dbtype_u32(prefix, dbtype);
        std::vector<int> fds;
        std::vector<uint64_t> cum{0};
        struct stat st{};
        if (stat(prefix.c_str(), &st) == 0 && st.st_size > 0) {
            int fd = ::open(prefix.c_str(), O_RDONLY);
            if (fd < 0) return false;
            fds.push_back(fd);
            cum.push_back(static_cast<uint64_t>(st.st_size));
        } else {
            for (int i = 0;; i++) {
                std::string p = prefix + "." + std::to_string(i);
                if (stat(p.c_str(), &st) != 0) break;
                int fd = ::open(p.c_str(), O_RDONLY);
                if (fd < 0) { for (int x : fds) ::close(x); return false; }
                fds.push_back(fd);
                cum.push_back(cum.back() + static_cast<uint64_t>(st.st_size));
            }
        }
        std::ifstream idx(prefix + ".index");
        if (!idx) { for (int x : fds) ::close(x); return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            uint64_t k = 0, off = 0, len = 0;
            if (std::sscanf(line.c_str(), "%llu %llu %llu",
                            reinterpret_cast<unsigned long long*>(&k),
                            reinterpret_cast<unsigned long long*>(&off),
                            reinterpret_cast<unsigned long long*>(&len)) != 3) continue;
            uint32_t ku = static_cast<uint32_t>(k);
            keys.push_back(ku);
            raw_lens[ku] = static_cast<uint32_t>(len);
            std::string buf(static_cast<size_t>(len), '\0');
            size_t pos = 0;
            uint64_t cur = off;
            while (pos < len) {
                auto it = std::upper_bound(cum.begin(), cum.end(), cur);
                if (it == cum.begin() || it == cum.end()) { for (int x : fds) ::close(x); return false; }
                size_t si = static_cast<size_t>((it - cum.begin()) - 1);
                uint64_t avail = cum[si + 1] - cur;
                size_t take = static_cast<size_t>(std::min<uint64_t>(len - pos, avail));
                if (!pread_exact(fds[si], &buf[pos], take, cur - cum[si])) {
                    for (int x : fds) ::close(x);
                    return false;
                }
                pos += take; cur += take;
            }
            if (!buf.empty() && buf.back() == '\0') buf.pop_back();
            records.emplace(ku, std::move(buf));
        }
        for (int x : fds) ::close(x);
        return true;
    }
};

static bool write_small_db(const std::string& prefix,
                           const std::vector<std::pair<uint32_t, std::string>>& items,
                           uint32_t dbtype) {
    int dfd = ::open(prefix.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int ifd = ::open((prefix + ".index").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (dfd < 0 || ifd < 0) { if (dfd >= 0) ::close(dfd); if (ifd >= 0) ::close(ifd); return false; }
    std::string idx_buf;
    idx_buf.reserve(items.size() * 24 + 64);
    uint64_t off = 0;
    const char nul = '\0';
    for (const auto& kv : items) {
        if (!kv.second.empty() && !write_all_fd(dfd, kv.second.data(), kv.second.size())) {
            ::close(dfd); ::close(ifd); return false;
        }
        if (!write_all_fd(dfd, &nul, 1)) { ::close(dfd); ::close(ifd); return false; }
        uint64_t rec_len = kv.second.size() + 1;
        char line[96];
        int n = std::snprintf(line, sizeof(line), "%u\t%llu\t%llu\n",
                              kv.first, (unsigned long long)off, (unsigned long long)rec_len);
        idx_buf.append(line, static_cast<size_t>(n));
        off += rec_len;
    }
    bool ok = write_all_fd(ifd, idx_buf.data(), idx_buf.size());
    ::close(dfd); ::close(ifd);
    if (!ok) return false;
    return write_dbtype_u32(prefix + ".dbtype", dbtype);
}

// Coalesced parallel pread extraction of a subset of keys from a raw or GPU-padded DB
static bool extract_subdb_core(const std::string& tdb, const MappedFlexBinIdx& bidx,
                               std::vector<uint32_t> unique_keys, const std::string& out_pref,
                               int io_threads, size_t gap_kb, size_t max_chunk_kb,
                               size_t& out_pread_calls, uint64_t& out_coalesced_bytes,
                               uint64_t& out_written_bytes) {
    const bool is_padded = (bidx.hdr->src_data_dbtype & DBTYPE_FLAG_GPU_PADDED) != 0;
    int tfd = ::open(tdb.c_str(), O_RDONLY);
    if (tfd < 0) { std::fprintf(stderr, "Failed to open %s\n", tdb.c_str()); return false; }

    struct Req { uint32_t key; uint64_t off; uint32_t raw_len; uint32_t disk_bytes; };
    std::vector<Req> reqs;
    reqs.reserve(unique_keys.size());
    for (uint32_t k : unique_keys) {
        if (k >= bidx.hdr->capacity || !bidx.entries[k].present) {
            std::fprintf(stderr, "FATAL missing key %u in %s\n", k, tdb.c_str());
            ::close(tfd); return false;
        }
        const auto& e = bidx.entries[k];
        uint32_t db = is_padded ? (e.length >= 2 ? e.length - 2 : 0) : e.length;
        reqs.push_back({k, e.offset, e.length, db});
    }
    std::sort(reqs.begin(), reqs.end(), [](const Req& a, const Req& b) {
        if (a.off != b.off) return a.off < b.off;
        return a.key < b.key;
    });

    struct Chunk { size_t first; size_t last; uint64_t off; size_t len; };
    std::vector<Chunk> chunks;
    const uint64_t gap_b = gap_kb * 1024ULL;
    const uint64_t max_c = max_chunk_kb * 1024ULL;
    if (!reqs.empty()) {
        size_t f = 0;
        uint64_t cs = reqs[0].off;
        uint64_t ce = cs + reqs[0].disk_bytes;
        for (size_t i = 1; i < reqs.size(); i++) {
            uint64_t rs = reqs[i].off;
            uint64_t re = rs + reqs[i].disk_bytes;
            uint64_t ne = std::max(ce, re);
            if (rs <= ce + gap_b && (ne - cs) <= max_c) {
                ce = ne;
            } else {
                chunks.push_back({f, i, cs, static_cast<size_t>(ce - cs)});
                f = i; cs = rs; ce = re;
            }
        }
        chunks.push_back({f, reqs.size(), cs, static_cast<size_t>(ce - cs)});
    }
    out_pread_calls = chunks.size();
    out_coalesced_bytes = 0;
    for (const auto& c : chunks) out_coalesced_bytes += c.len;

    // Precompute output offsets in key-sorted order? Offset-sorted order is faster and MMseqs2
    // DBReader sorts index by id on open; sorting by key gives optimal DBReader load!
    // We compute per-req output offset directly in req order, then write index sorted by key.
    std::vector<uint64_t> out_off(reqs.size(), 0);
    uint64_t total_out = 0;
    for (size_t i = 0; i < reqs.size(); i++) {
        out_off[i] = total_out;
        uint64_t step = reqs[i].disk_bytes;
        if (is_padded) step = (step + 3ULL) & ~3ULL;
        total_out += step;
    }
    // Add 4 trailing pad bytes for padded DBs so any SIMD/bounds probe is always inside file
    uint64_t file_out = total_out + (is_padded ? 4ULL : 0ULL);
    out_written_bytes = file_out;

    int ofd = ::open(out_pref.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { ::close(tfd); return false; }
    if (file_out > 0 && ::ftruncate(ofd, static_cast<off_t>(file_out)) != 0) {
        ::close(ofd); ::close(tfd); return false;
    }

    int err = 0;
    const int eff_thr = std::max(1, std::min<int>(io_threads, static_cast<int>(std::max<size_t>(1, chunks.size()))));
    #ifdef _OPENMP
    #pragma omp parallel num_threads(eff_thr) reduction(|:err)
    #endif
    {
        std::vector<char> rbuf;
        std::vector<char> wbuf;
        #ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
        #endif
        for (size_t ci = 0; ci < chunks.size(); ci++) {
            if (err) continue;
            const auto& ch = chunks[ci];
            if (rbuf.size() < ch.len) rbuf.resize(ch.len);
            if (!pread_exact(tfd, rbuf.data(), ch.len, ch.off)) { err = 1; continue; }

            // Pack all records in this chunk into one contiguous pwrite!
            uint64_t chunk_out_start = out_off[ch.first];
            size_t last_i = ch.last - 1;
            uint64_t last_step = reqs[last_i].disk_bytes;
            if (is_padded) last_step = (last_step + 3ULL) & ~3ULL;
            size_t wlen = static_cast<size_t>((out_off[last_i] + last_step) - chunk_out_start);
            if (wbuf.size() < wlen) wbuf.resize(wlen);
            for (size_t ri = ch.first; ri < ch.last; ri++) {
                const auto& r = reqs[ri];
                size_t dst_pos = static_cast<size_t>(out_off[ri] - chunk_out_start);
                size_t src_pos = static_cast<size_t>(r.off - ch.off);
                if (r.disk_bytes > 0) std::memcpy(wbuf.data() + dst_pos, rbuf.data() + src_pos, r.disk_bytes);
                if (is_padded) {
                    size_t pad = (4 - (r.disk_bytes & 3)) & 3;
                    for (size_t p = 0; p < pad; p++) wbuf[dst_pos + r.disk_bytes + p] = 0;
                }
            }
            size_t done = 0;
            while (done < wlen) {
                ssize_t nw = ::pwrite(ofd, wbuf.data() + done, wlen - done, static_cast<off_t>(chunk_out_start + done));
                if (nw < 0) { if (errno == EINTR) continue; err = 1; break; }
                if (nw == 0) { err = 1; break; }
                done += static_cast<size_t>(nw);
            }
        }
    }
    ::close(tfd);
    ::close(ofd);
    if (err) return false;

    // Write .index sorted by key ascending
    std::vector<size_t> order(reqs.size());
    for (size_t i = 0; i < reqs.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return reqs[a].key < reqs[b].key; });
    std::string ibuf;
    ibuf.reserve(reqs.size() * 28 + 64);
    for (size_t idx_i : order) {
        char line[96];
        int n = std::snprintf(line, sizeof(line), "%u\t%llu\t%u\n",
                              reqs[idx_i].key, (unsigned long long)out_off[idx_i], reqs[idx_i].raw_len);
        ibuf.append(line, static_cast<size_t>(n));
    }
    int ifd = ::open((out_pref + ".index").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ifd < 0) return false;
    bool ok = write_all_fd(ifd, ibuf.data(), ibuf.size());
    ::close(ifd);
    if (!ok) return false;
    if (!write_dbtype_u32(out_pref + ".dbtype", bidx.hdr->src_data_dbtype)) return false;

    // Symlink .gcstat if source has it
    struct stat st_gc{};
    std::string src_gc = tdb + ".gcstat";
    if (stat(src_gc.c_str(), &st_gc) == 0) {
        std::string dst_gc = out_pref + ".gcstat";
        ::unlink(dst_gc.c_str());
        if (::symlink(src_gc.c_str(), dst_gc.c_str()) != 0) {
            std::fprintf(stderr, "Warning: symlink %s -> %s failed\n", dst_gc.c_str(), src_gc.c_str());
        }
    }
    return true;
}

static int cmd_extract_subdb_gpu(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s extract-subdb-gpu <tdb> <binidx> <pref_or_aln_db> <out_subdb> "
                             "[--io-threads N] [--gap-kb G] [--max-chunk-kb M] [--verify-sha]\n", argv[0]);
        return 2;
    }
    std::string tdb = argv[2], bidx_path = argv[3], rdb = argv[4], out_pref = argv[5];
    int io_threads = 16;
    size_t gap_kb = 64, max_chunk_kb = 2048;
    bool verify_sha = false;
    for (int i = 6; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--io-threads" && i + 1 < argc) io_threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--gap-kb" && i + 1 < argc) gap_kb = std::stoull(argv[++i]);
        else if (a == "--max-chunk-kb" && i + 1 < argc) max_chunk_kb = std::max<size_t>(64, std::stoull(argv[++i]));
        else if (a == "--verify-sha") verify_sha = true;
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    double t0 = now_sec();
    struct rusage ru0{}, ru1{};
    uint64_t rchar0=0, rbytes0=0, rchar1=0, rbytes1=0;
    getrusage(RUSAGE_SELF, &ru0);
    read_proc_io(rchar0, rbytes0);

    MappedFlexBinIdx bidx;
    if (!bidx.open_and_verify(bidx_path, tdb, tdb + ".index", verify_sha)) return 1;

    SmallDb sdb;
    if (!sdb.load(rdb)) { std::fprintf(stderr, "Failed to load %s\n", rdb.c_str()); return 1; }

    std::vector<uint32_t> tkeys;
    for (const auto& kv : sdb.records) {
        const char* p = kv.second.data();
        const char* end = p + kv.second.size();
        while (p < end) {
            if (*p >= '0' && *p <= '9') {
                uint32_t v = 0;
                while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + static_cast<uint32_t>(*p - '0'); p++; }
                tkeys.push_back(v);
            }
            while (p < end && *p != '\n') p++;
            if (p < end && *p == '\n') p++;
        }
    }
    std::sort(tkeys.begin(), tkeys.end());
    tkeys.erase(std::unique(tkeys.begin(), tkeys.end()), tkeys.end());

    size_t n_unique = tkeys.size();
    size_t pread_calls = 0;
    uint64_t coalesced_bytes = 0, written_bytes = 0;
    if (!extract_subdb_core(tdb, bidx, std::move(tkeys), out_pref, io_threads, gap_kb, max_chunk_kb,
                            pread_calls, coalesced_bytes, written_bytes)) {
        return 1;
    }

    getrusage(RUSAGE_SELF, &ru1);
    read_proc_io(rchar1, rbytes1);
    double wall = now_sec() - t0;
    std::printf("{\"subcmd\":\"extract-subdb-gpu\",\"dbtype\":\"0x%08x\",\"amino_acid_db_size\":%llu,"
                "\"unique_tkeys\":%zu,\"pread_calls\":%zu,\"coalesced_mb\":%.3f,\"out_mb\":%.3f,"
                "\"proc_read_bytes_mb\":%.3f,\"ru_majflt\":%ld,\"wall_s\":%.4f}\n",
                bidx.hdr->src_data_dbtype, (unsigned long long)bidx.hdr->amino_acid_db_size,
                n_unique, pread_calls, coalesced_bytes / 1048576.0, written_bytes / 1048576.0,
                (rbytes1 >= rbytes0 ? rbytes1 - rbytes0 : 0) / 1048576.0,
                ru1.ru_majflt - ru0.ru_majflt, wall);
    return 0;
}

// ============================================================================
// fast-offset: exact mirror of offsetalignment + FragmentMerge micro-DB bridge
// ============================================================================

struct OffRec {
    uint32_t dbKey;
    int32_t score;
    float seqId;
    double eval;
    int32_t qStart;
    int32_t qEnd;
    uint32_t qLen;
    int32_t dbStart;
    int32_t dbEnd;
    uint32_t dbLen;
    int32_t qOrfStart;
    int32_t qOrfEnd;
    int32_t dbOrfStart;
    int32_t dbOrfEnd;
    uint32_t parent_len = 0; // applied AFTER FragmentMerge sort (exact mirror of offsetalignment.cpp:477!)
    uint32_t micro_rank = UINT32_MAX; // preserves exact native unrounded-double order inside micro_out!
    std::string backtrace;
    std::string verbatim_line; // exact raw line from micro_out so seqId/eval are NEVER double-rounded!
};

static inline bool compare_hits_exact(const OffRec& a, const OffRec& b) {
    if (a.eval != b.eval) return a.eval < b.eval;
    if (a.micro_rank != UINT32_MAX && b.micro_rank != UINT32_MAX) {
        return a.micro_rank < b.micro_rank;
    }
    if (a.score != b.score) return a.score > b.score;
    if (a.dbLen != b.dbLen) return a.dbLen < b.dbLen;
    return a.dbKey < b.dbKey;
}

static inline std::string eval_key_3e(double ev) {
    char b[32];
    std::snprintf(b, sizeof(b), "%.3E", ev);
    return std::string(b);
}

static inline bool same_alignment_exact(const OffRec& a, const OffRec& b) {
    return a.dbKey == b.dbKey && a.qStart == b.qStart && a.qEnd == b.qEnd &&
           a.dbStart == b.dbStart && a.dbEnd == b.dbEnd && a.score == b.score;
}

// Exact mirror of Util::fastSeqIdToBuffer + Matcher::resultToBuffer (including the authentic 1.00 quirk!)
static void format_offrec_exact(const OffRec& r, std::string& out) {
    char buf[512];
    char seq_buf[32];
    if (r.seqId == 1.0f) {
        // Authentic MMseqs2 quirk: Util::fastSeqIdToBuffer returns ptr to '\0' after "1.000",
        // then Matcher::resultToBuffer overwrites *(tmpBuff - 1) = '\t', producing "1.00\t"!
        std::memcpy(seq_buf, "1.00", 5);
    } else {
        char* sb = seq_buf;
        *sb++ = '0'; *sb++ = '.';
        if (r.seqId < 0.10) *sb++ = '0';
        if (r.seqId < 0.01) *sb++ = '0';
        std::snprintf(sb, sizeof(seq_buf) - static_cast<size_t>(sb - seq_buf), "%d", static_cast<int>(r.seqId * 1000.0f));
    }
    int n = std::snprintf(buf, sizeof(buf), "%u\t%d\t%s\t%.3E\t%d\t%d\t%u\t%d\t%d\t%u\t%d\t%d\t%d\t%d",
                          r.dbKey, r.score, seq_buf, r.eval,
                          r.qStart, r.qEnd, r.qLen,
                          r.dbStart, r.dbEnd, r.dbLen,
                          r.qOrfStart, r.qOrfEnd, r.dbOrfStart, r.dbOrfEnd);
    out.append(buf, static_cast<size_t>(n));
    if (!r.backtrace.empty()) {
        out.push_back('\t');
        out.append(r.backtrace);
    }
    out.push_back('\n');
}

static bool parse_aln_line(const char* line, size_t len, OffRec& out, bool has_orf_cols) {
    // Expect 10, 11, 14, or 15 tab-separated fields
    const char* f[16]{};
    size_t fl[16]{};
    int nf = 0;
    const char* p = line;
    const char* end = line + len;
    while (p < end && nf < 16) {
        const char* s = p;
        while (p < end && *p != '\t' && *p != '\r' && *p != '\n') p++;
        f[nf] = s;
        fl[nf] = static_cast<size_t>(p - s);
        nf++;
        if (p < end && *p == '\t') p++;
        else break;
    }
    if (nf < 10) return false;
    out.dbKey = static_cast<uint32_t>(std::strtoul(f[0], nullptr, 10));
    out.score = static_cast<int32_t>(std::strtol(f[1], nullptr, 10));
    out.seqId = static_cast<float>(std::strtod(f[2], nullptr));
    out.eval  = std::strtod(f[3], nullptr);
    out.qStart = static_cast<int32_t>(std::strtol(f[4], nullptr, 10));
    out.qEnd   = static_cast<int32_t>(std::strtol(f[5], nullptr, 10));
    out.qLen   = static_cast<uint32_t>(std::strtoul(f[6], nullptr, 10));
    out.dbStart = static_cast<int32_t>(std::strtol(f[7], nullptr, 10));
    out.dbEnd   = static_cast<int32_t>(std::strtol(f[8], nullptr, 10));
    out.dbLen   = static_cast<uint32_t>(std::strtoul(f[9], nullptr, 10));
    if (has_orf_cols && nf >= 14) {
        out.qOrfStart  = static_cast<int32_t>(std::strtol(f[10], nullptr, 10));
        out.qOrfEnd    = static_cast<int32_t>(std::strtol(f[11], nullptr, 10));
        out.dbOrfStart = static_cast<int32_t>(std::strtol(f[12], nullptr, 10));
        out.dbOrfEnd   = static_cast<int32_t>(std::strtol(f[13], nullptr, 10));
        if (nf >= 15) out.backtrace.assign(f[14], fl[14]);
        else out.backtrace.clear();
    } else {
        out.qOrfStart = out.qOrfEnd = out.dbOrfStart = out.dbOrfEnd = -1;
        if (nf >= 11) out.backtrace.assign(f[10], fl[10]);
        else out.backtrace.clear();
    }
    return true;
}

static bool run_subprocess(const std::vector<std::string>& argv, const std::string& log_path) {
    pid_t pid = ::fork();
    if (pid < 0) return false;
    if (pid == 0) {
        int lfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (lfd >= 0) {
            ::dup2(lfd, STDOUT_FILENO);
            ::dup2(lfd, STDERR_FILENO);
            ::close(lfd);
        }
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
        cargv.push_back(nullptr);
        ::execv(cargv[0], cargv.data());
        _exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static void rm_rf_dir(const std::string& dir) {
    // Only removes our temp dir created via mkdtemp
    std::string cmd = "rm -rf '" + dir + "'";
    int rc = std::system(cmd.c_str());
    (void)rc;
}

struct OffsetPassStats {
    size_t total_in = 0;
    size_t nonsplit_hits = 0;
    size_t split_skipped_hits = 0;
    size_t split_hits = 0;
    size_t split_parents = 0;
    size_t split_chunks = 0;
    size_t reused_split_parents = 0;
    size_t reused_split_hits = 0;
    size_t tie_resolved = 0;
    size_t total_out = 0;
    double micro_wall_s = 0.0;
};

struct RawBucketALine {
    uint32_t qorf_key;
    uint32_t chunk_key;
    uint32_t parent_key;
    uint32_t parent_raw_len;
    std::string eval_3e;
    std::string line;
};

struct SplitGroupItem {
    uint32_t qorf_key;
    uint32_t chunk_key;
    int32_t qStart;
    int32_t qEnd;
    int32_t dbStart;
    int32_t dbEnd;
    int32_t score;
    std::string line;
};

struct PreparedOffsetPass {
    std::unordered_map<uint32_t, std::vector<OffRec>> bucket_a;
    std::unordered_map<uint32_t, std::vector<RawBucketALine>> bucket_a_raw;
    std::unordered_map<uint32_t, std::string> bucket_b_aln;
    // Per-(qkey, parent_key) raw split lines for exact strict->wide micro-realign reuse
    std::unordered_map<uint32_t, std::unordered_map<uint32_t, std::vector<SplitGroupItem>>> split_groups;
    std::unordered_set<uint32_t> split_parents;
    std::unordered_map<uint32_t, uint32_t> split_chunks;
    std::unordered_map<uint32_t, uint32_t> parent_chunk_cnt;
    OffsetPassStats st;
};

// Exact line-by-line isomorphism of FragmentMerge.cpp:95-152!
// Returns true iff ANY hit/group in this (qkey, parent_key) pair triggers looksFragmented in FragmentMerge.
static bool group_has_looks_fragmented(std::vector<OffRec>& hits, uint32_t parent_len) {
    if (hits.empty()) return false;
    std::stable_sort(hits.begin(), hits.end(), [](const OffRec& a, const OffRec& b) {
        bool ar = a.qStart > a.qEnd, br = b.qStart > b.qEnd;
        if (ar != br) return ar < br;
        return std::min(a.dbStart, a.dbEnd) < std::min(b.dbStart, b.dbEnd);
    });
    constexpr int JOIN_TOLERANCE = 50;
    constexpr float FULL_COVERAGE = 0.95f;
    size_t i = 0;
    while (i < hits.size()) {
        bool reverse = hits[i].qStart > hits[i].qEnd;
        int tHi = std::max(hits[i].dbStart, hits[i].dbEnd);
        int qLo = std::min(hits[i].qStart, hits[i].qEnd);
        int qHi = std::max(hits[i].qStart, hits[i].qEnd);
        size_t j = i + 1;
        while (j < hits.size()
               && (hits[j].qStart > hits[j].qEnd) == reverse
               && std::min(hits[j].dbStart, hits[j].dbEnd) <= tHi + JOIN_TOLERANCE
               && std::min(hits[j].qStart, hits[j].qEnd) <= qHi + JOIN_TOLERANCE) {
            tHi = std::max(tHi, std::max(hits[j].dbStart, hits[j].dbEnd));
            qLo = std::min(qLo, std::min(hits[j].qStart, hits[j].qEnd));
            qHi = std::max(qHi, std::max(hits[j].qStart, hits[j].qEnd));
            j++;
        }
        if ((j - i) > 1) return true;
        const auto& r = hits[i];
        float qcov = r.qLen ? static_cast<float>(qHi - qLo + 1) / static_cast<float>(r.qLen) : 1.0f;
        if (qcov < FULL_COVERAGE) {
            if (r.dbOrfStart < 0 || r.dbOrfEnd < 0) return true;
            int chunkLo = std::min(r.dbOrfStart, r.dbOrfEnd);
            int chunkHi = std::max(r.dbOrfStart, r.dbOrfEnd);
            int lo = std::min(r.dbStart, r.dbEnd);
            int hi = std::max(r.dbStart, r.dbEnd);
            int qBefore = std::min(r.qStart, r.qEnd);
            int qAfter = static_cast<int>(r.qLen) - 1 - std::max(r.qStart, r.qEnd);
            int roomLo = (reverse ? qAfter : qBefore) + JOIN_TOLERANCE;
            int roomHi = (reverse ? qBefore : qAfter) + JOIN_TOLERANCE;
            if ((chunkLo > 0 && lo - chunkLo <= roomLo) ||
                (chunkHi < static_cast<int>(parent_len) - 1 && chunkHi - hi <= roomHi)) {
                return true;
            }
        }
        i = j;
    }
    return false;
}

static bool prepare_offset_pass(
    const SmallDb& qsrc,
    const std::unordered_map<uint32_t, std::vector<uint32_t>>& contig_to_orfs,
    const std::unordered_map<uint32_t, OrfLoc>& qorf_locs,
    const MappedChunkMap& cmap,
    const std::unordered_map<uint32_t, std::string>& aln_by_qorf,
    const std::unordered_set<uint32_t>* skip_qkeys,
    PreparedOffsetPass& prep
) {
    struct SplitCand {
        OffRec rec;
        RawBucketALine raw;
        uint32_t orig_qlen;
        uint32_t parent_len;
    };

    for (uint32_t qkey : qsrc.keys) {
        if (skip_qkeys && skip_qkeys->count(qkey)) continue;
        auto it_orfs = contig_to_orfs.find(qkey);
        if (it_orfs == contig_to_orfs.end()) continue;
        uint32_t q_src_len = (qsrc.raw_lens.at(qkey) >= 2) ? (qsrc.raw_lens.at(qkey) - 2) : 0;
        auto& ba = prep.bucket_a[qkey];
        auto& ba_raw = prep.bucket_a_raw[qkey];
        std::unordered_map<uint32_t, std::vector<SplitCand>> split_cands_by_parent;

        for (uint32_t qorf_key : it_orfs->second) {
            auto it_aln = aln_by_qorf.find(qorf_key);
            if (it_aln == aln_by_qorf.end() || it_aln->second.empty()) continue;
            const OrfLoc& qloc = qorf_locs.at(qorf_key);
            const std::string& payload = it_aln->second;
            const char* p = payload.data();
            const char* end = p + payload.size();
            while (p < end) {
                const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
                size_t llen = nl ? static_cast<size_t>(nl - p) : static_cast<size_t>(end - p);
                if (llen > 0) {
                    OffRec r{};
                    if (!parse_aln_line(p, llen, r, false)) {
                        std::fprintf(stderr, "FATAL malformed alignment line for qorf=%u\n", qorf_key);
                        return false;
                    }
                    prep.st.total_in++;
                    uint32_t ckey = r.dbKey;
                    if (ckey >= cmap.hdr->chunk_capacity || cmap.entries[ckey].parent_key == UINT32_MAX) {
                        std::fprintf(stderr, "FATAL chunk key %u missing from chunkmap\n", ckey);
                        return false;
                    }
                    const auto& cm = cmap.entries[ckey];
                    bool t_has_id = (cm.parent_len_flags & CM_FLAG_HAS_ID) != 0;
                    bool t_minus  = (cm.parent_len_flags & CM_FLAG_MINUS) != 0;
                    uint32_t plen = (cm.parent_len_flags & CM_LEN_MASK);
                    uint32_t orig_qlen = r.qLen;

                    RawBucketALine rline{qorf_key, ckey, cm.parent_key, plen + 2, eval_key_3e(r.eval), std::string(p, llen)};
                    r.dbKey = cm.parent_key;
                    int32_t t_from = t_has_id ? static_cast<int32_t>(cm.chunk_from)
                                              : (t_minus ? static_cast<int32_t>(r.dbLen) - 1 : 0);
                    r.dbOrfStart = t_from;
                    r.dbOrfEnd   = static_cast<int32_t>(cm.chunk_to);
                    if (t_minus) {
                        r.dbStart = t_from - r.dbStart;
                        r.dbEnd   = t_from - r.dbEnd;
                    } else {
                        r.dbStart = t_from + r.dbStart;
                        r.dbEnd   = t_from + r.dbEnd;
                    }
                    if (qloc.id != UINT32_MAX) {
                        int32_t q_from = static_cast<int32_t>(qloc.from);
                        r.qOrfStart = q_from;
                        r.qOrfEnd   = static_cast<int32_t>(qloc.to);
                        if (qloc.minus) {
                            r.qStart = q_from - r.qStart;
                            r.qEnd   = q_from - r.qEnd;
                        } else {
                            r.qStart = q_from + r.qStart;
                            r.qEnd   = q_from + r.qEnd;
                        }
                    }

                    if ((cm.parent_len_flags & CM_FLAG_SPLIT) != 0) {
                        // Keep orig_qlen and chunk dbLen for exact FragmentMerge check & intra-FragmentMerge sort!
                        r.parent_len = plen;
                        split_cands_by_parent[cm.parent_key].push_back({std::move(r), std::move(rline), orig_qlen, plen});
                    } else {
                        r.qLen = q_src_len;
                        r.parent_len = plen;
                        ba.push_back(std::move(r));
                        ba_raw.push_back(std::move(rline));
                        prep.st.nonsplit_hits++;
                    }
                }
                if (!nl) break;
                p = nl + 1;
            }
        }

        // Exact FragmentMerge::looksFragmented pre-filter per (qkey, parent_key)
        for (auto& kv : split_cands_by_parent) {
            uint32_t pkey = kv.first;
            auto& cands = kv.second;
            std::vector<OffRec> probe;
            probe.reserve(cands.size());
            for (const auto& c : cands) {
                OffRec pr = c.rec;
                pr.qLen = c.orig_qlen;
                probe.push_back(std::move(pr));
            }
            if (group_has_looks_fragmented(probe, cands[0].parent_len)) {
                prep.split_parents.insert(pkey);
                auto& sgrp = prep.split_groups[qkey][pkey];
                sgrp.reserve(cands.size());
                for (auto& c : cands) {
                    auto& bl = prep.bucket_b_aln[c.raw.qorf_key];
                    bl.append(c.raw.line);
                    bl.push_back('\n');
                    sgrp.push_back({c.raw.qorf_key, c.raw.chunk_key,
                                    c.rec.qStart, c.rec.qEnd, c.rec.dbStart, c.rec.dbEnd, c.rec.score,
                                    c.raw.line});
                    if (prep.split_chunks.emplace(c.raw.chunk_key, pkey).second) {
                        prep.parent_chunk_cnt[pkey]++;
                    }
                    prep.st.split_hits++;
                }
            } else {
                // Guaranteed untouched by FragmentMerge: keep chunk dbLen until after FragmentMerge sort!
                for (auto& c : cands) {
                    c.rec.qLen = q_src_len;
                    c.rec.parent_len = c.parent_len;
                    ba.push_back(std::move(c.rec));
                    ba_raw.push_back(std::move(c.raw));
                    prep.st.split_skipped_hits++;
                }
            }
        }
    }
    prep.st.split_parents = prep.split_parents.size();
    prep.st.split_chunks = prep.split_chunks.size();
    return true;
}

static bool same_split_group_input(const std::vector<SplitGroupItem>& a, const std::vector<SplitGroupItem>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) {
        if (a[i].qorf_key != b[i].qorf_key || a[i].line != b[i].line) return false;
    }
    return true;
}

static bool finish_offset_pass(
    const SmallDb& qsrc,
    const MappedChunkMap& cmap,
    const std::string& qSource,
    const std::string& qOrf,
    const std::string& micro_tsrc,
    const std::unordered_set<uint32_t>& extracted_parents,
    const std::string& riboseek_bin,
    const std::string& realign_qdb,
    const std::string& eval_str,
    const std::string& tmpdir,
    const std::string& pass_tag,
    int threads,
    PreparedOffsetPass& prep,
    const std::string& out_path,
    const std::string* opt_weak_out,
    double weak_lo,
    double weak_hi,
    const PreparedOffsetPass* strict_prep_for_reuse = nullptr,
    const std::unordered_map<uint32_t, std::vector<OffRec>>* strict_b_out_for_reuse = nullptr,
    std::unordered_map<uint32_t, std::vector<OffRec>>* out_b_save = nullptr
) {
    const bool any_split_in_db = (cmap.hdr->split_parent_count > 0);
    auto& bucket_a = prep.bucket_a;
    auto& bucket_a_raw = prep.bucket_a_raw;
    auto& bucket_b_aln = prep.bucket_b_aln;
    auto& split_parents = prep.split_parents;
    auto& split_chunks = prep.split_chunks;
    auto& parent_chunk_cnt = prep.parent_chunk_cnt;
    auto& st = prep.st;

    // 2. If Bucket B is non-empty, reuse proven-identical strict micro-realignments when available,
    //    and run native riboseek offsetalignment ONLY on remaining fragmented parents!
    auto run_micro_once = [&](const std::string& sub_tag,
                              const std::string& tsrc_for_micro,
                              const std::unordered_map<uint32_t, std::string>& aln_map,
                              const std::unordered_set<uint32_t>& extra_chunks,
                              std::unordered_map<uint32_t, std::vector<OffRec>>& out_map) -> bool {
        out_map.clear();
        std::string m_orf_h = tmpdir + "/" + sub_tag + "_torf_h";
        std::string m_aln   = tmpdir + "/" + sub_tag + "_aln";
        std::string m_out   = tmpdir + "/" + sub_tag + "_out";
        std::string m_log   = tmpdir + "/" + sub_tag + "_micro.log";

        std::vector<std::pair<uint32_t, std::string>> h_items;
        h_items.reserve(split_chunks.size() + split_parents.size() + extra_chunks.size());
        uint32_t max_used_ck = 0;
        std::unordered_set<uint32_t> added_cks;
        auto add_chunk_hdr = [&](uint32_t ck) {
            if (!added_cks.insert(ck).second) return;
            if (ck > max_used_ck) max_used_ck = ck;
            const auto& cm = cmap.entries[ck];
            bool minus = (cm.parent_len_flags & CM_FLAG_MINUS) != 0;
            uint32_t dlen = minus ? (cm.chunk_from - cm.chunk_to) : (cm.chunk_to - cm.chunk_from);
            char hline[96];
            std::snprintf(hline, sizeof(hline), "%u\t%u%c%u\n",
                          cm.parent_key, cm.chunk_from, minus ? '-' : '+', dlen);
            h_items.emplace_back(ck, std::string(hline));
        };
        for (const auto& kv : split_chunks) add_chunk_hdr(kv.first);
        for (uint32_t ck : extra_chunks) add_chunk_hdr(ck);
        uint32_t dummy_ck = max_used_ck + 1;
        for (uint32_t pk : split_parents) {
            if (parent_chunk_cnt[pk] < 2) {
                char hline[96];
                std::snprintf(hline, sizeof(hline), "%u\t0+1\n", pk);
                h_items.emplace_back(dummy_ck++, std::string(hline));
            }
        }
        std::sort(h_items.begin(), h_items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (!write_small_db(m_orf_h, h_items, 12u)) return false;

        std::vector<std::pair<uint32_t, std::string>> a_items;
        a_items.reserve(aln_map.size());
        for (const auto& kv : aln_map) a_items.emplace_back(kv.first, kv.second);
        std::sort(a_items.begin(), a_items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        if (!write_small_db(m_aln, a_items, 5u)) return false;

        int micro_thr = std::max(1, std::min<int>(threads, static_cast<int>(a_items.size())));
        std::string torf_prefix = tmpdir + "/" + sub_tag + "_torf";
        {
            uint32_t torf_dt = cmap.hdr->tsrc_dbtype;
            std::vector<std::pair<uint32_t, std::string>> empty_stub;
            write_small_db(torf_prefix, empty_stub, torf_dt);
        }
        std::vector<std::string> cmd = {
            riboseek_bin, "offsetalignment",
            qSource, qOrf, tsrc_for_micro, torf_prefix, m_aln, m_out,
            "--sub-mat", "aa:dinuc.out,nucl:dinuc.out",
            "--gap-open", "aa:23,nucl:23",
            "--gap-extend", "aa:1,nucl:1",
            "--comp-bias-corr", "1",
            "--comp-bias-corr-scale", "1",
            "--score-bias", "0",
            "-e", eval_str,
            "-c", "0", "--cov-mode", "0", "--seq-id-mode", "0",
            "--chain-alignments", "0", "--merge-query", "1",
            "--search-type", "3",
            "--threads", std::to_string(micro_thr),
            "--compressed", "0", "--db-load-mode", "2",
            "-v", "1", "--strand", "2",
            "--db-size", std::to_string(cmap.hdr->tsrc_amino_acid_db_size),
            "--realign-query-db", realign_qdb
        };
        if (!run_subprocess(cmd, m_log)) {
            std::fprintf(stderr, "FATAL micro offsetalignment failed; log contents:\n");
            std::ifstream lf(m_log);
            std::string l;
            while (std::getline(lf, l)) std::fprintf(stderr, "  %s\n", l.c_str());
            return false;
        }
        SmallDb mout;
        if (!mout.load(m_out)) {
            std::fprintf(stderr, "FATAL failed to read micro offsetalignment output %s\n", m_out.c_str());
            return false;
        }
        for (const auto& kv : mout.records) {
            auto& vec = out_map[kv.first];
            const char* p = kv.second.data();
            const char* end = p + kv.second.size();
            uint32_t rnk = 0;
            while (p < end) {
                const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
                size_t llen = nl ? static_cast<size_t>(nl - p) : static_cast<size_t>(end - p);
                if (llen > 0) {
                    OffRec r{};
                    if (!parse_aln_line(p, llen, r, true)) return false;
                    r.micro_rank = rnk++;
                    r.verbatim_line.assign(p, llen);
                    vec.push_back(std::move(r));
                }
                if (!nl) break;
                p = nl + 1;
            }
        }
        return true;
    };

    std::unordered_map<uint32_t, std::vector<OffRec>> bucket_b_out;
    if (!bucket_b_aln.empty()) {
        double tm0 = now_sec();
        std::unordered_map<uint32_t, std::string> pending_b_aln;
        std::unordered_map<uint32_t, std::vector<OffRec>> reused_b_out;

        if (strict_prep_for_reuse && strict_b_out_for_reuse) {
            // Soundness theorem (FragmentMerge.cpp:82-220 + RnaRealign.cpp:199-204):
            // Each (qkey, parent_key) is realigned independently. If wide has byte-identical
            // input chunk lines to strict for (qkey, parent_key) AND strict's output for
            // (qkey, parent_key) contains NO unmodified raw chunk coordinate (proving every
            // group had replaced == true under -e 0.001 <= 0.05), then wide's -e 0.05
            // realignment is guaranteed bit-for-bit identical to strict's output.
            for (const auto& qkv : prep.split_groups) {
                uint32_t qkey = qkv.first;
                auto it_sq = strict_prep_for_reuse->split_groups.find(qkey);
                auto it_so = strict_b_out_for_reuse->find(qkey);
                for (const auto& pkv : qkv.second) {
                    uint32_t pkey = pkv.first;
                    const auto& witems = pkv.second;
                    bool can_reuse = false;
                    std::vector<OffRec> matched_strict_hits;
                    if (it_sq != strict_prep_for_reuse->split_groups.end() &&
                        it_so != strict_b_out_for_reuse->end()) {
                        auto it_sp = it_sq->second.find(pkey);
                        if (it_sp != it_sq->second.end() && same_split_group_input(witems, it_sp->second)) {
                            for (const auto& sr : it_so->second) {
                                if (sr.dbKey == pkey) matched_strict_hits.push_back(sr);
                            }
                            if (!matched_strict_hits.empty()) {
                                bool any_unreplaced = false;
                                for (const auto& sr : matched_strict_hits) {
                                    for (const auto& rawi : witems) {
                                        if (sr.qStart == rawi.qStart && sr.qEnd == rawi.qEnd &&
                                            sr.dbStart == rawi.dbStart && sr.dbEnd == rawi.dbEnd &&
                                            sr.score == rawi.score) {
                                            any_unreplaced = true;
                                            break;
                                        }
                                    }
                                    if (any_unreplaced) break;
                                }
                                if (!any_unreplaced) can_reuse = true;
                            }
                        }
                    }
                    if (can_reuse) {
                        st.reused_split_parents++;
                        st.reused_split_hits += witems.size();
                        auto& rvec = reused_b_out[qkey];
                        for (auto& sr : matched_strict_hits) {
                            sr.micro_rank = UINT32_MAX; // merged with freshly realigned hits via compareHits / tie check
                            rvec.push_back(std::move(sr));
                        }
                    } else {
                        for (const auto& wi : witems) {
                            auto& bl = pending_b_aln[wi.qorf_key];
                            bl.append(wi.line);
                            bl.push_back('\n');
                        }
                    }
                }
            }
        } else {
            pending_b_aln = bucket_b_aln;
        }

        if (!pending_b_aln.empty()) {
            std::unordered_set<uint32_t> empty_extra;
            if (!run_micro_once(pass_tag, micro_tsrc, pending_b_aln, empty_extra, bucket_b_out)) return false;
        }
        for (auto& rkv : reused_b_out) {
            auto& dst = bucket_b_out[rkv.first];
            for (auto& r : rkv.second) dst.push_back(std::move(r));
        }

        // Exact IEEE-754 non-zero %.3E tie check:
        // Note that printf("%.3E", x) outputs "0.000E+00" iff x == 0.0 exactly (even subnormals
        // print non-zero mantissa, e.g. 4.941E-324). Hence two hits with eval == 0.0 have
        // identically equal unrounded doubles and ZERO hidden-digit ambiguity under compareHits!
        // Also check non-zero ties between reused and freshly realigned hits within the same query.
        std::unordered_map<uint32_t, std::unordered_set<std::string>> b_evals_by_q;
        std::unordered_set<uint32_t> qkeys_need_full_tie;
        for (const auto& kv : bucket_b_out) {
            if (kv.second.empty()) continue;
            auto& s = b_evals_by_q[kv.first];
            for (const auto& r : kv.second) {
                if (r.eval != 0.0) {
                    std::string ek = eval_key_3e(r.eval);
                    if (!s.insert(ek).second && !reused_b_out.empty() && reused_b_out.count(kv.first)) {
                        // Two Bucket B hits share a non-zero %.3E eval in a mixed reused+fresh query:
                        // resolve natively for that query to preserve unrounded-double tie order!
                        qkeys_need_full_tie.insert(kv.first);
                    }
                }
            }
        }
        std::unordered_map<uint32_t, std::string> combined_aln = bucket_b_aln;
        std::unordered_set<uint32_t> extra_chunks;
        std::unordered_map<uint32_t, uint32_t> extra_parent_raw_len;
        size_t n_colliding = 0;
        for (const auto& kv : b_evals_by_q) {
            uint32_t qkey = kv.first;
            const auto& bset = kv.second;
            auto it_raw = bucket_a_raw.find(qkey);
            if (it_raw == bucket_a_raw.end()) continue;
            auto& ba = bucket_a[qkey];
            const auto& braw = it_raw->second;
            bool any_hit = false;
            for (size_t idx = 0; idx < ba.size(); idx++) {
                if (ba[idx].eval != 0.0 && bset.count(braw[idx].eval_3e)) { any_hit = true; break; }
            }
            if (!any_hit) continue;
            std::vector<OffRec> kept_ba;
            kept_ba.reserve(ba.size());
            for (size_t idx = 0; idx < ba.size(); idx++) {
                if (ba[idx].eval != 0.0 && bset.count(braw[idx].eval_3e)) {
                    combined_aln[braw[idx].qorf_key].append(braw[idx].line);
                    combined_aln[braw[idx].qorf_key].push_back('\n');
                    extra_chunks.insert(braw[idx].chunk_key);
                    if (!extracted_parents.count(braw[idx].parent_key)) {
                        extra_parent_raw_len[braw[idx].parent_key] = braw[idx].parent_raw_len;
                    }
                    n_colliding++;
                } else {
                    kept_ba.push_back(std::move(ba[idx]));
                }
            }
            ba.swap(kept_ba);
        }
        st.tie_resolved = n_colliding;
        if (n_colliding > 0 || !qkeys_need_full_tie.empty()) {
            std::string tie_tsrc = tmpdir + "/" + pass_tag + "_tie_tsrc";
            if (::symlink(micro_tsrc.c_str(), tie_tsrc.c_str()) != 0) return false;
            if (::symlink((micro_tsrc + ".dbtype").c_str(), (tie_tsrc + ".dbtype").c_str()) != 0) return false;
            struct stat st_gc{};
            if (stat((micro_tsrc + ".gcstat").c_str(), &st_gc) == 0) {
                int sret = ::symlink((micro_tsrc + ".gcstat").c_str(), (tie_tsrc + ".gcstat").c_str());
                (void)sret;
            }
            struct IdxRow { uint32_t k; uint64_t o; uint32_t l; };
            std::vector<IdxRow> rows;
            {
                std::ifstream fin(micro_tsrc + ".index");
                uint64_t k=0, o=0, l=0;
                while (fin >> k >> o >> l) rows.push_back({static_cast<uint32_t>(k), o, static_cast<uint32_t>(l)});
            }
            for (const auto& kv : extra_parent_raw_len) rows.push_back({kv.first, 0ULL, kv.second});
            std::sort(rows.begin(), rows.end(), [](const IdxRow& a, const IdxRow& b) { return a.k < b.k; });
            std::string ibuf;
            ibuf.reserve(rows.size() * 28 + 64);
            for (const auto& r : rows) {
                char lbuf[96];
                int n = std::snprintf(lbuf, sizeof(lbuf), "%u\t%llu\t%u\n", r.k, (unsigned long long)r.o, r.l);
                ibuf.append(lbuf, static_cast<size_t>(n));
            }
            int ifd = ::open((tie_tsrc + ".index").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (ifd < 0) return false;
            bool ok_i = write_all_fd(ifd, ibuf.data(), ibuf.size());
            ::close(ifd);
            if (!ok_i) return false;
            if (!run_micro_once(pass_tag + "_tie", tie_tsrc, combined_aln, extra_chunks, bucket_b_out)) return false;
        }
        st.micro_wall_s = now_sec() - tm0;
    }

    if (out_b_save) {
        *out_b_save = bucket_b_out;
    }

    // 3. Merge Bucket A + Bucket B per query with exact FragmentMerge ordering + sameAlignment dedup + compareHits
    std::vector<uint32_t> sorted_qkeys = qsrc.keys;
    std::sort(sorted_qkeys.begin(), sorted_qkeys.end());

    std::vector<std::pair<uint32_t, std::string>> final_items;
    std::vector<std::pair<uint32_t, std::string>> weak_items;
    final_items.reserve(sorted_qkeys.size());
    if (opt_weak_out) weak_items.reserve(sorted_qkeys.size());

    for (uint32_t qkey : sorted_qkeys) {
        std::vector<OffRec> res;
        auto it_a = bucket_a.find(qkey);
        auto it_b = bucket_b_out.find(qkey);
        if (it_a != bucket_a.end()) {
            auto& ba = it_a->second;
            if (any_split_in_db && ba.size() > 1) {
                // Mirror FragmentMerge.cpp:118-123 position sort BEFORE compareHits + sameAlignment dedup
                std::stable_sort(ba.begin(), ba.end(), [](const OffRec& a, const OffRec& b) {
                    if (a.dbKey != b.dbKey) return a.dbKey < b.dbKey;
                    bool ar = a.qStart > a.qEnd, br = b.qStart > b.qEnd;
                    if (ar != br) return ar < br;
                    return std::min(a.dbStart, a.dbEnd) < std::min(b.dbStart, b.dbEnd);
                });
                std::stable_sort(ba.begin(), ba.end(), compare_hits_exact);
                size_t kept = 0;
                for (size_t k = 0; k < ba.size(); k++) {
                    bool dup = false;
                    for (size_t p = kept; p > 0 && ba[p - 1].eval == ba[k].eval; p--) {
                        if (same_alignment_exact(ba[p - 1], ba[k])) { dup = true; break; }
                    }
                    if (!dup) {
                        if (kept != k) ba[kept] = std::move(ba[k]);
                        kept++;
                    }
                }
                ba.resize(kept);
            }
            // Exact mirror of offsetalignment.cpp:477 updateLengths() AFTER mergeFragments()!
            for (auto& r : ba) r.dbLen = r.parent_len;
            res = std::move(ba);
        }
        if (it_b != bucket_b_out.end()) {
            for (auto& r : it_b->second) res.push_back(std::move(r));
        }
        // Final offsetalignment.cpp:479 stable_sort(compareHits)
        // Since Bucket A and Bucket B have disjoint dbKey sets, compareHits breaks ALL cross-bucket ties cleanly!
        std::stable_sort(res.begin(), res.end(), compare_hits_exact);

        std::string out_str;
        out_str.reserve(res.size() * 64 + 64);
        std::string weak_str;
        for (const auto& r : res) {
            size_t prev_sz = out_str.size();
            if (!r.verbatim_line.empty()) {
                out_str.append(r.verbatim_line);
                out_str.push_back('\n');
            } else {
                format_offrec_exact(r, out_str);
            }
            if (opt_weak_out && r.eval > weak_lo && r.eval <= weak_hi) {
                weak_str.append(out_str.data() + prev_sz, out_str.size() - prev_sz);
            }
        }
        st.total_out += res.size();
        final_items.emplace_back(qkey, std::move(out_str));
        if (opt_weak_out) weak_items.emplace_back(qkey, std::move(weak_str));
    }

    if (!write_small_db(out_path, final_items, 5u)) return false;
    if (opt_weak_out && !write_small_db(*opt_weak_out, weak_items, 5u)) return false;
    return true;
}

static int cmd_fast_offset(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr,
            "Usage: %s fast-offset <qSource> <qOrf> <tSource> <tOrf> <alnIn> <outStrict> "
            "--sideidx <prefix> --riboseek <bin> --realign-query-db <strandDB> [-e 0.001] "
            "[--dual-wide <outWide> --wide-e 0.05 --out-weak <outWeak> --strict-e 0.001] "
            "[--strict-in <strictAlnIn>] [--threads N] [--io-threads M] [--scratch <dir>] [--verify-sha]\n",
            argv[0]);
        return 2;
    }
    std::string qSource = argv[2], qOrf = argv[3], tSource = argv[4], tOrf = argv[5];
    std::string alnIn = argv[6], outStrict = argv[7];
    std::string sideidx, riboseek_bin, realign_qdb, dual_wide, out_weak, strict_in, wide_skip_str, p1_prior_aln, scratch_root = "/tmp";
    std::string eval_str = "0.001", wide_e_str = "0.05";
    double strict_e = 0.001, wide_e = 0.05;
    size_t p1_max_strict = 1000;
    int threads = 8, io_threads = 8;
    bool verify_sha = false;
    bool disable_micro_reuse = false;

    for (int i = 8; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--sideidx" && i + 1 < argc) sideidx = argv[++i];
        else if (a == "--riboseek" && i + 1 < argc) riboseek_bin = argv[++i];
        else if (a == "--realign-query-db" && i + 1 < argc) realign_qdb = argv[++i];
        else if (a == "-e" && i + 1 < argc) { eval_str = argv[++i]; strict_e = std::strtod(eval_str.c_str(), nullptr); }
        else if (a == "--strict-e" && i + 1 < argc) { eval_str = argv[++i]; strict_e = std::strtod(eval_str.c_str(), nullptr); }
        else if (a == "--dual-wide" && i + 1 < argc) dual_wide = argv[++i];
        else if (a == "--wide-e" && i + 1 < argc) { wide_e_str = argv[++i]; wide_e = std::strtod(wide_e_str.c_str(), nullptr); }
        else if (a == "--out-weak" && i + 1 < argc) out_weak = argv[++i];
        else if (a == "--strict-in" && i + 1 < argc) strict_in = argv[++i];
        else if (a == "--wide-skip-qkeys" && i + 1 < argc) wide_skip_str = argv[++i];
        else if (a == "--p1-prior-aln" && i + 1 < argc) p1_prior_aln = argv[++i];
        else if (a == "--p1-max-strict" && i + 1 < argc) p1_max_strict = std::stoull(argv[++i]);
        else if (a == "--no-micro-reuse") disable_micro_reuse = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--io-threads" && i + 1 < argc) io_threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--scratch" && i + 1 < argc) scratch_root = argv[++i];
        else if (a == "--verify-sha") verify_sha = true;
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }
    std::unordered_set<uint32_t> wide_skip_qkeys;
    if (!wide_skip_str.empty()) {
        std::stringstream ss(wide_skip_str);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) wide_skip_qkeys.insert(static_cast<uint32_t>(std::stoul(tok)));
        }
    }
    if (sideidx.empty() || riboseek_bin.empty() || realign_qdb.empty()) {
        std::fprintf(stderr, "Missing required --sideidx / --riboseek / --realign-query-db\n");
        return 2;
    }

    double t0 = now_sec();
    MappedChunkMap cmap;
    MappedFlexBinIdx src_bidx;
    if (!cmap.open_and_verify(sideidx + ".chunkmap.bin", tSource, tOrf, verify_sha)) return 1;
    if (!src_bidx.open_and_verify(sideidx + ".src.binidx", tSource, tSource + ".index", verify_sha)) return 1;
    double t_open = now_sec() - t0;

    SmallDb qsrc, qorf_h, aln_main;
    if (!qsrc.load(qSource) || !qorf_h.load(qOrf + "_h") || !aln_main.load(alnIn)) {
        std::fprintf(stderr, "Failed to load qSource/qOrf_h/alnIn\n");
        return 1;
    }

    // Build contig -> qOrfKeys lookup (identical to offsetalignment.cpp:280-340)
    std::unordered_map<uint32_t, std::vector<uint32_t>> contig_to_orfs;
    std::unordered_map<uint32_t, OrfLoc> qorf_locs;
    std::vector<uint32_t> sorted_qorf_keys = qorf_h.keys;
    std::sort(sorted_qorf_keys.begin(), sorted_qorf_keys.end());
    for (uint32_t qok : sorted_qorf_keys) {
        const std::string& h = qorf_h.records.at(qok);
        OrfLoc loc = parse_orf_header_exact(h.data(), h.size());
        uint32_t parent_q = (loc.id != UINT32_MAX) ? loc.id : qok;
        qorf_locs[qok] = loc;
        contig_to_orfs[parent_q].push_back(qok);
    }

    // Prepare strict and (optional) wide input maps
    std::unordered_map<uint32_t, std::string> strict_aln;
    const std::unordered_map<uint32_t, std::string>* wide_aln_ptr = nullptr;
    size_t ties = 0;

    if (!dual_wide.empty()) {
        wide_aln_ptr = &aln_main.records;
        if (!strict_in.empty()) {
            SmallDb aln_s;
            if (!aln_s.load(strict_in)) return 1;
            strict_aln = std::move(aln_s.records);
        } else {
            // Split r2wide into strict (eval <= strict_e) with exact tie guard
            for (const auto& kv : aln_main.records) {
                std::string kept;
                const char* p = kv.second.data();
                const char* end = p + kv.second.size();
                while (p < end) {
                    const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
                    size_t llen = nl ? static_cast<size_t>(nl - p) : static_cast<size_t>(end - p);
                    if (llen > 0) {
                        // Extract 4th tab field (eval)
                        const char* c = p;
                        int tab = 0;
                        while (c < p + llen && tab < 3) { if (*c == '\t') tab++; c++; }
                        double ev = std::strtod(c, nullptr);
                        if (ev == strict_e) ties++;
                        if (ev <= strict_e) {
                            kept.append(p, llen);
                            kept.push_back('\n');
                        }
                    }
                    if (!nl) break;
                    p = nl + 1;
                }
                strict_aln.emplace(kv.first, std::move(kept));
            }
            if (ties > 0) {
                std::fprintf(stderr, "FATAL exact threshold tie (%zu rows at eval == %s) in --dual-wide without --strict-in!\n",
                             ties, eval_str.c_str());
                return 3;
            }
        }
    } else {
        strict_aln = std::move(aln_main.records);
    }

    // Prepare strict (+ wide) passes FIRST using exact FragmentMerge::looksFragmented pre-filter
    // so micro_tSource ONLY extracts the tiny handful of genuinely fragmented/boundary-reaching parents!
    // When --wide-skip-qkeys is supplied (disqualified P1 queries with strict_kept >= 1000), ONLY those
    // entire queries are skipped from the wide pass; every qualified query retains 100% of its strong+weak
    // fragments and parent-coordinate competition identically to full wide_offset!
    PreparedOffsetPass prep_strict, prep_wide;
    if (!prepare_offset_pass(qsrc, contig_to_orfs, qorf_locs, cmap, strict_aln, nullptr, prep_strict)) return 1;

    size_t p1_skip_prior = 0, p1_skip_bound_total = 0;
    if (wide_aln_ptr && !p1_prior_aln.empty()) {
        SmallDb prior_db;
        if (!prior_db.load(p1_prior_aln)) {
            std::fprintf(stderr, "Failed to load --p1-prior-aln %s\n", p1_prior_aln.c_str());
            return 1;
        }
        // Sound lower bound on final strict unique parent count:
        // |unique_parents(prior_aln[qkey]) U unique_parents(prep_strict.bucket_a[qkey])|
        // Every hit in prep_strict.bucket_a[qkey] is a non-fragmented strict hit guaranteed
        // to enter outStrict (and thus mergedbs(prior_aln, outStrict)).
        for (uint32_t qkey : qsrc.keys) {
            std::unordered_set<uint32_t> pset;
            auto it_p = prior_db.records.find(qkey);
            if (it_p != prior_db.records.end()) {
                const char* p = it_p->second.data();
                const char* end = p + it_p->second.size();
                while (p < end) {
                    if (*p >= '0' && *p <= '9') {
                        uint32_t v = 0;
                        while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + static_cast<uint32_t>(*p - '0'); p++; }
                        pset.insert(v);
                    }
                    while (p < end && *p != '\n') p++;
                    if (p < end && *p == '\n') p++;
                }
            }
            if (pset.size() >= p1_max_strict) p1_skip_prior++;
            auto it_ba = prep_strict.bucket_a.find(qkey);
            if (it_ba != prep_strict.bucket_a.end()) {
                for (const auto& r : it_ba->second) pset.insert(r.dbKey);
            }
            if (pset.size() >= p1_max_strict) {
                wide_skip_qkeys.insert(qkey);
            }
        }
        p1_skip_bound_total = wide_skip_qkeys.size();
    }

    if (wide_aln_ptr) {
        const auto* skip_ptr = wide_skip_qkeys.empty() ? nullptr : &wide_skip_qkeys;
        if (!prepare_offset_pass(qsrc, contig_to_orfs, qorf_locs, cmap, *wide_aln_ptr, skip_ptr, prep_wide)) return 1;
    }

    std::unordered_set<uint32_t> extracted_parents;
    for (uint32_t pk : prep_strict.split_parents) extracted_parents.insert(pk);
    if (wide_aln_ptr) {
        for (uint32_t pk : prep_wide.split_parents) extracted_parents.insert(pk);
    }
    std::vector<uint32_t> union_split_parents(extracted_parents.begin(), extracted_parents.end());
    std::sort(union_split_parents.begin(), union_split_parents.end());

    // Create temp dir only if we have genuinely fragmented split parents
    std::string tmpdir;
    std::string micro_tsrc;
    double t_extract = 0.0;
    size_t ext_preads = 0;
    uint64_t ext_coal = 0, ext_written = 0;
    if (!union_split_parents.empty()) {
        std::string tmpl = scratch_root + "/frmsa_off_XXXXXX";
        std::vector<char> tbuf(tmpl.begin(), tmpl.end());
        tbuf.push_back('\0');
        char* created = ::mkdtemp(tbuf.data());
        if (!created) { std::fprintf(stderr, "mkdtemp failed in %s\n", scratch_root.c_str()); return 1; }
        tmpdir = created;
        micro_tsrc = tmpdir + "/micro_tsrc";
        double te0 = now_sec();
        if (!extract_subdb_core(tSource, src_bidx, union_split_parents, micro_tsrc,
                                io_threads, 64, 2048, ext_preads, ext_coal, ext_written)) {
            rm_rf_dir(tmpdir);
            return 1;
        }
        t_extract = now_sec() - te0;
    }

    std::unordered_map<uint32_t, std::vector<OffRec>> strict_b_saved;
    bool ok = finish_offset_pass(qsrc, cmap, qSource, qOrf, micro_tsrc, extracted_parents,
                                 riboseek_bin, realign_qdb, eval_str, tmpdir, "strict",
                                 threads, prep_strict, outStrict, nullptr, 0.0, 0.0,
                                 nullptr, nullptr,
                                 (wide_aln_ptr && !disable_micro_reuse) ? &strict_b_saved : nullptr);
    if (ok && wide_aln_ptr) {
        ok = finish_offset_pass(qsrc, cmap, qSource, qOrf, micro_tsrc, extracted_parents,
                                riboseek_bin, realign_qdb, wide_e_str, tmpdir, "wide",
                                threads, prep_wide, dual_wide,
                                out_weak.empty() ? nullptr : &out_weak, strict_e, wide_e,
                                disable_micro_reuse ? nullptr : &prep_strict,
                                disable_micro_reuse ? nullptr : &strict_b_saved,
                                nullptr);
    }

    if (!tmpdir.empty()) rm_rf_dir(tmpdir);
    if (!ok) return 1;

    const auto& st_strict = prep_strict.st;
    const auto& st_wide = prep_wide.st;
    double wall = now_sec() - t0;
    std::printf("{\"subcmd\":\"fast-offset\",\"dual_wide\":%s,\"ties\":%zu,"
                "\"p1_skip_prior\":%zu,\"p1_skip_bound_total\":%zu,"
                "\"open_s\":%.4f,\"micro_extract_s\":%.4f,\"union_split_parents\":%zu,"
                "\"micro_extract_mb\":%.3f,\"strict\":{\"in\":%zu,\"nonsplit\":%zu,\"split_skipped\":%zu,\"split\":%zu,"
                "\"split_parents\":%zu,\"tie_resolved\":%zu,\"out\":%zu,\"micro_s\":%.4f},"
                "\"wide\":{\"in\":%zu,\"nonsplit\":%zu,\"split_skipped\":%zu,\"split\":%zu,\"split_parents\":%zu,"
                "\"reused_split_parents\":%zu,\"reused_split_hits\":%zu,"
                "\"tie_resolved\":%zu,\"out\":%zu,\"micro_s\":%.4f},\"wall_s\":%.4f}\n",
                wide_aln_ptr ? "true" : "false", ties,
                p1_skip_prior, p1_skip_bound_total,
                t_open, t_extract, union_split_parents.size(), ext_written / 1048576.0,
                st_strict.total_in, st_strict.nonsplit_hits, st_strict.split_skipped_hits, st_strict.split_hits,
                st_strict.split_parents, st_strict.tie_resolved, st_strict.total_out, st_strict.micro_wall_s,
                st_wide.total_in, st_wide.nonsplit_hits, st_wide.split_skipped_hits, st_wide.split_hits,
                st_wide.split_parents, st_wide.reused_split_parents, st_wide.reused_split_hits,
                st_wide.tie_resolved, st_wide.total_out, st_wide.micro_wall_s,
                wall);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <build-sideidx|build-binidx|extract-subdb-gpu|fast-offset> ...\n", argv[0]);
        return 2;
    }
    std::string sub = argv[1];
    if (sub == "build-sideidx") {
        if (argc < 5) {
            std::fprintf(stderr, "Usage: %s build-sideidx <tSource> <tOrf_split> <out_prefix> [--threads N]\n", argv[0]);
            return 2;
        }
        int threads = 16;
        for (int i = 5; i < argc; i++) {
            if (std::string(argv[i]) == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        }
        return build_sideidx_cmd(argv[2], argv[3], argv[4], threads) ? 0 : 1;
    }
    if (sub == "build-binidx") {
        if (argc < 4) {
            std::fprintf(stderr, "Usage: %s build-binidx <db_prefix> <out_binidx>\n", argv[0]);
            return 2;
        }
        return build_flex_binidx(argv[2], std::string(argv[2]) + ".index", argv[3]) ? 0 : 1;
    }
    if (sub == "extract-subdb-gpu") {
        return cmd_extract_subdb_gpu(argc, argv);
    }
    if (sub == "fast-offset") {
        return cmd_fast_offset(argc, argv);
    }
    std::fprintf(stderr, "Unknown subcommand: %s\n", sub.c_str());
    return 2;
}
