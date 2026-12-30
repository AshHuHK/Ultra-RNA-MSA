// fast_resdb2a3m.cpp — Ultra-fast O(1) binidx + pread() CIGAR replay A3M/AFA exporter for Riboseek resDB.
//
// Eliminates the 16-19s full-DB scan bottleneck in `result2msa` / `convertalis qaln,taln` by:
//   1. Building compact fixed-width binary offset tables (`targetDB.binidx`, `targetDB_h.binidx`)
//      bound to source `.index` size, mtime_ns, data size, and full SHA-256 digest.
//   2. Reading `resDB` alignments directly and `pread()`-ing ONLY the aligned target slices
//      (e.g. ~6.5 MB for 13,174 hits instead of scanning 18 GB `targetDB`).
//   3. Replaying exact MMseqs2 backtrace CIGAR (M/I/D) with exact 4-strand orientation
//      `(qStart0 > qEnd0) XOR (tStart0 > tEnd0)`, full IUPAC reverse-complementation,
//      and explicit rejection of ambiguous single-point hits.
//   4. Emitting RNA `.a3m`, RNA `.afa`, and optional `trackb_dna_v1` `.dna.afa` in a single pass.

#include <algorithm>
#include <array>
#include <cassert>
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
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Self-contained FIPS 180-4 SHA-256 (zero external library dependency)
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
        if (n < 0) { ::close(fd); return false; }
        if (n == 0) break;
        h.update(buf.data(), static_cast<size_t>(n));
    }
    ::close(fd);
    out = h.finish();
    return true;
}

static std::string hex_sha256(const std::array<uint8_t, 32>& d) {
    static const char* H = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; i++) { out[i*2] = H[d[i] >> 4]; out[i*2+1] = H[d[i] & 0xf]; }
    return out;
}

// Fixed 192-byte binary index header + 16-byte little-endian entries
// Binds full source snapshot: dbtype, data size/mtime, index size/mtime/sha256, AND payload sha256!
#pragma pack(push, 1)
struct BinIdxHeader {
    char magic[12];            // "URMSABIDX02\0"
    uint32_t endian_sentinel;  // 0x01020304u
    uint32_t version;          // 2
    uint32_t header_bytes;     // 192
    uint32_t record_bytes;     // 16
    uint32_t src_data_dbtype;  // exact .dbtype uint32 (rejects compressed & GPU-padded DBs!)
    uint64_t capacity;         // max_key + 1
    uint64_t valid_count;      // populated keys
    uint64_t src_index_size;   // exact .index byte size
    uint64_t src_data_size;    // exact data file byte size
    int64_t  src_index_mtime_ns;
    int64_t  src_data_mtime_ns;
    uint8_t  src_index_sha256[32];
    uint8_t  payload_sha256[32];
    uint8_t  reserved[48];
};
static_assert(sizeof(BinIdxHeader) == 192, "BinIdxHeader must be 192 bytes");

struct BinIdxEntry {
    uint64_t offset;
    uint32_t length;
    uint32_t present; // 1 if key exists, 0 if absent
};
static_assert(sizeof(BinIdxEntry) == 16, "BinIdxEntry must be 16 bytes");
#pragma pack(pop)

static constexpr char MAGIC[12] = {'U','R','M','S','A','B','I','D','X','0','2','\0'};
static constexpr uint32_t ENDIAN_SENTINEL = 0x01020304u;
static constexpr uint32_t DBTYPE_FLAG_COMPRESSED = 0x80000000u;
static constexpr uint32_t DBTYPE_FLAG_GPU_PADDED = 0x00080000u;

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

static bool validate_source_dbtype(const std::string& data_path, bool is_header, uint32_t& out_dt) {
    if (!read_dbtype_u32(data_path, out_dt)) {
        std::fprintf(stderr, "Missing or unreadable .dbtype for %s\n", data_path.c_str());
        return false;
    }
    if (out_dt & DBTYPE_FLAG_COMPRESSED) {
        std::fprintf(stderr, "FATAL: compressed DB unsupported (%s, dbtype=0x%08x)\n", data_path.c_str(), out_dt);
        return false;
    }
    if (out_dt & DBTYPE_FLAG_GPU_PADDED) {
        std::fprintf(stderr, "FATAL: GPU-padded dinuc DB cannot be indexed as raw parent DB (%s, dbtype=0x%08x)\n",
                     data_path.c_str(), out_dt);
        return false;
    }
    uint32_t base = out_dt & 0xFFFFu;
    if (!is_header && base != 1u) {
        std::fprintf(stderr, "FATAL: expected nucleotide sequence DB (base type 1), got %u (%s)\n", base, data_path.c_str());
        return false;
    }
    if (is_header && base != 12u) {
        std::fprintf(stderr, "FATAL: expected header generic DB (base type 12), got %u (%s)\n", base, data_path.c_str());
        return false;
    }
    return true;
}

static int64_t stat_mtime_ns(const struct stat& st) {
    return static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + static_cast<int64_t>(st.st_mtim.tv_nsec);
}

static double now_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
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

static bool build_one_binidx(const std::string& data_path, const std::string& index_path,
                             const std::string& out_path, bool is_header) {
    uint32_t src_dt = 0;
    if (!validate_source_dbtype(data_path, is_header, src_dt)) return false;
    struct stat st_data{}, st_idx{};
    if (stat(data_path.c_str(), &st_data) != 0) {
        std::fprintf(stderr, "stat failed on data file: %s\n", data_path.c_str());
        return false;
    }
    if (stat(index_path.c_str(), &st_idx) != 0) {
        std::fprintf(stderr, "stat failed on index file: %s\n", index_path.c_str());
        return false;
    }

    double t0 = now_sec();
    int fd = ::open(index_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    size_t fsz = static_cast<size_t>(st_idx.st_size);
    void* mp = (fsz > 0) ? mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    ::close(fd);
    if (fsz > 0 && mp == MAP_FAILED) return false;

    Sha256 sha;
    if (fsz > 0) sha.update(static_cast<const uint8_t*>(mp), fsz);
    auto digest = sha.finish();

    struct RawRec { uint32_t key; uint64_t off; uint32_t len; };
    std::vector<RawRec> recs;
    recs.reserve(fsz / 18 + 64);
    uint64_t max_key = 0;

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
            std::fprintf(stderr, "Key/len out of range in %s: key=%llu len=%llu\n",
                         index_path.c_str(), (unsigned long long)k, (unsigned long long)l);
            if (mp) munmap(mp, fsz);
            return false;
        }
        recs.push_back({static_cast<uint32_t>(k), o, static_cast<uint32_t>(l)});
        if (k > max_key) max_key = k;
    }
    if (mp) munmap(mp, fsz);

    uint64_t cap = recs.empty() ? 0 : (max_key + 1);
    std::vector<BinIdxEntry> tbl(cap, BinIdxEntry{0, 0, 0});
    for (const auto& r : recs) {
        if (r.off > static_cast<uint64_t>(st_data.st_size) ||
            r.len > static_cast<uint64_t>(st_data.st_size) - r.off) {
            std::fprintf(stderr, "FATAL out-of-bounds offset in %s: key=%u off=%llu len=%u > data_size=%llu\n",
                         index_path.c_str(), r.key, (unsigned long long)r.off, r.len, (unsigned long long)st_data.st_size);
            return false;
        }
        if (tbl[r.key].present) {
            std::fprintf(stderr, "FATAL duplicate key %u in %s\n", r.key, index_path.c_str());
            return false;
        }
        tbl[r.key] = BinIdxEntry{r.off, r.len, 1};
    }

    Sha256 psha;
    if (!tbl.empty()) psha.update(reinterpret_cast<const uint8_t*>(tbl.data()), tbl.size() * sizeof(BinIdxEntry));
    auto pay_digest = psha.finish();

    BinIdxHeader hdr{};
    std::memcpy(hdr.magic, MAGIC, 12);
    hdr.endian_sentinel = ENDIAN_SENTINEL;
    hdr.version = 2;
    hdr.header_bytes = sizeof(BinIdxHeader);
    hdr.record_bytes = sizeof(BinIdxEntry);
    hdr.src_data_dbtype = src_dt;
    hdr.capacity = cap;
    hdr.valid_count = recs.size();
    hdr.src_index_size = fsz;
    hdr.src_data_size = static_cast<uint64_t>(st_data.st_size);
    hdr.src_index_mtime_ns = stat_mtime_ns(st_idx);
    hdr.src_data_mtime_ns = stat_mtime_ns(st_data);
    std::memcpy(hdr.src_index_sha256, digest.data(), 32);
    std::memcpy(hdr.payload_sha256, pay_digest.data(), 32);

    std::string tmp_path = out_path + ".tmp." + std::to_string(getpid());
    int ofd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { std::fprintf(stderr, "Failed to create %s\n", tmp_path.c_str()); return false; }

    auto write_all = [ofd](const void* buf, size_t n) -> bool {
        const uint8_t* bp = static_cast<const uint8_t*>(buf);
        while (n > 0) {
            ssize_t w = ::write(ofd, bp, n);
            if (w < 0) { if (errno == EINTR) continue; return false; }
            if (w == 0) return false;
            bp += w; n -= static_cast<size_t>(w);
        }
        return true;
    };
    bool ok = write_all(&hdr, sizeof(hdr)) &&
              (tbl.empty() || write_all(tbl.data(), tbl.size() * sizeof(BinIdxEntry)));
    if (ok) ok = (::fsync(ofd) == 0);
    ::close(ofd);
    if (!ok) { ::unlink(tmp_path.c_str()); return false; }
    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) { ::unlink(tmp_path.c_str()); return false; }

    std::printf("Built %s: %llu entries (cap=%llu, %.1f MB, dbtype=0x%08x) in %.3fs | idx_sha=%s | pay_sha=%s\n",
                out_path.c_str(), (unsigned long long)recs.size(), (unsigned long long)cap,
                (sizeof(hdr) + tbl.size() * sizeof(BinIdxEntry)) / 1048576.0,
                src_dt, now_sec() - t0, hex_sha256(digest).c_str(), hex_sha256(pay_digest).c_str());
    return true;
}

struct MappedBinIdx {
    void* ptr = nullptr;
    size_t fsize = 0;
    const BinIdxHeader* hdr = nullptr;
    const BinIdxEntry* entries = nullptr;

    bool open_and_verify(const std::string& binidx_path, const std::string& data_path,
                         const std::string& index_path, bool is_header, bool verify_sha) {
        uint32_t cur_dt = 0;
        if (!validate_source_dbtype(data_path, is_header, cur_dt)) return false;
        struct stat st_b{}, st_d{}, st_i{};
        if (stat(binidx_path.c_str(), &st_b) != 0 ||
            stat(data_path.c_str(), &st_d) != 0 ||
            stat(index_path.c_str(), &st_i) != 0) {
            std::fprintf(stderr, "Missing binidx/data/index file for %s\n", binidx_path.c_str());
            return false;
        }
        fsize = static_cast<size_t>(st_b.st_size);
        if (fsize < sizeof(BinIdxHeader)) return false;
        int fd = ::open(binidx_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        ptr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) { ptr = nullptr; return false; }
        hdr = static_cast<const BinIdxHeader*>(ptr);
        if (std::memcmp(hdr->magic, MAGIC, 12) != 0 || hdr->endian_sentinel != ENDIAN_SENTINEL ||
            hdr->version != 2 || hdr->header_bytes != sizeof(BinIdxHeader) || hdr->record_bytes != sizeof(BinIdxEntry)) {
            std::fprintf(stderr, "Invalid header/magic/endian/version in %s\n", binidx_path.c_str());
            return false;
        }
        if (fsize != sizeof(BinIdxHeader) + hdr->capacity * sizeof(BinIdxEntry)) {
            std::fprintf(stderr, "Corrupt size in %s\n", binidx_path.c_str());
            return false;
        }
        if (hdr->src_data_dbtype != cur_dt ||
            hdr->src_data_size != static_cast<uint64_t>(st_d.st_size) ||
            hdr->src_data_mtime_ns != stat_mtime_ns(st_d) ||
            hdr->src_index_size != static_cast<uint64_t>(st_i.st_size) ||
            hdr->src_index_mtime_ns != stat_mtime_ns(st_i)) {
            std::fprintf(stderr, "Stale binidx %s: source dbtype/data/index size or mtime mismatch!\n", binidx_path.c_str());
            return false;
        }
        entries = reinterpret_cast<const BinIdxEntry*>(static_cast<const uint8_t*>(ptr) + sizeof(BinIdxHeader));
        if (verify_sha) {
            std::array<uint8_t, 32> actual{};
            if (!sha256_of_file(index_path, actual) ||
                std::memcmp(actual.data(), hdr->src_index_sha256, 32) != 0) {
                std::fprintf(stderr, "SHA-256 mismatch on %s vs %s!\n", binidx_path.c_str(), index_path.c_str());
                return false;
            }
            Sha256 psha;
            psha.update(reinterpret_cast<const uint8_t*>(entries), hdr->capacity * sizeof(BinIdxEntry));
            auto pactual = psha.finish();
            if (std::memcmp(pactual.data(), hdr->payload_sha256, 32) != 0) {
                std::fprintf(stderr, "Payload SHA-256 mismatch on %s!\n", binidx_path.c_str());
                return false;
            }
        }
        return true;
    }

    ~MappedBinIdx() {
        if (ptr && fsize > 0) munmap(ptr, fsize);
    }
};

static inline char comp_iupac_char(char c, bool rna) {
    switch (c) {
        case 'A': return rna ? 'U' : 'T';
        case 'a': return rna ? 'u' : 't';
        case 'T': case 'U': return 'A';
        case 't': case 'u': return 'a';
        case 'C': return 'G'; case 'c': return 'g';
        case 'G': return 'C'; case 'g': return 'c';
        case 'R': return 'Y'; case 'r': return 'y';
        case 'Y': return 'R'; case 'y': return 'r';
        case 'S': return 'S'; case 's': return 's';
        case 'W': return 'W'; case 'w': return 'w';
        case 'K': return 'M'; case 'k': return 'm';
        case 'M': return 'K'; case 'm': return 'k';
        case 'B': return 'V'; case 'b': return 'v';
        case 'V': return 'B'; case 'v': return 'b';
        case 'D': return 'H'; case 'd': return 'h';
        case 'H': return 'D'; case 'h': return 'd';
        case 'N': return 'N'; case 'n': return 'n';
        default: return c;
    }
}

static inline char to_rna_upper(char c) {
    if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
    return (c == 'T') ? 'U' : c;
}

static inline char to_rna_lower(char c) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return (c == 't') ? 'u' : c;
}

static inline char to_trackb_dna_char(char c) {
    if (c == '-' || c == '.' || c == '~') return '-';
    if (c >= 'a' && c <= 'z') c = char(c - 'a' + 'A');
    if (c == 'U') return 'T';
    if (c == 'A' || c == 'C' || c == 'G' || c == 'T') return c;
    return 'N';
}

static bool pread_exact(int fd, char* buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, buf + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false; // unexpected EOF / short read
        done += static_cast<size_t>(n);
    }
    return true;
}

static bool parse_u64_strict(const std::string& tok, uint64_t& out) {
    if (tok.empty()) return false;
    uint64_t v = 0;
    for (char c : tok) {
        if (c < '0' || c > '9') return false;
        uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
        v = v * 10 + d;
    }
    out = v;
    return true;
}

static bool parse_i32_strict(const std::string& tok, int& out) {
    if (tok.empty()) return false;
    size_t idx = 0;
    try {
        long long v = std::stoll(tok, &idx, 10);
        if (idx != tok.size()) return false;
        if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) return false;
        out = static_cast<int>(v);
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_double_strict(const std::string& tok, double& out) {
    if (tok.empty()) return false;
    // Reject leading/trailing whitespace so tokens are strictly tight
    if (std::isspace(static_cast<unsigned char>(tok.front())) ||
        std::isspace(static_cast<unsigned char>(tok.back()))) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    double v = std::strtod(tok.c_str(), &end);
    if (end != tok.c_str() + tok.size() || !std::isfinite(v)) return false;
    // Allow IEEE-754 subnormal / underflow-to-zero (e.g. 3.660E-315 or 1E-400 on long RNAs),
    // while strictly rejecting overflow (ERANGE with |v| >= 1.0 or HUGE_VAL).
    if (errno == ERANGE && std::fabs(v) >= 1.0) return false;
    out = v;
    return true;
}

static bool split_index_line_3u64(const std::string& line, uint64_t& a, uint64_t& b, uint64_t& c) {
    std::vector<std::string> toks;
    size_t i = 0, n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) i++;
        if (i >= n) break;
        size_t j = i;
        while (j < n && line[j] != ' ' && line[j] != '\t' && line[j] != '\r') j++;
        toks.emplace_back(line, i, j - i);
        i = j;
    }
    if (toks.size() != 3) return false;
    return parse_u64_strict(toks[0], a) && parse_u64_strict(toks[1], b) && parse_u64_strict(toks[2], c);
}

// Read all records from a small MMseqs DB (query DB or query header DB) with strict index parsing
static bool load_small_mmseqs_db(const std::string& prefix, std::vector<std::string>& out_by_key,
                                 std::vector<uint8_t>& present) {
    std::ifstream idx(prefix + ".index");
    if (!idx) return false;
    struct stat st{};
    if (stat(prefix.c_str(), &st) != 0) return false;
    uint64_t dsz = static_cast<uint64_t>(st.st_size);
    int fd = ::open(prefix.c_str(), O_RDONLY);
    if (fd < 0) return false;
    std::string line;
    while (std::getline(idx, line)) {
        uint64_t key64 = 0, off = 0, len = 0;
        if (!split_index_line_3u64(line, key64, off, len) || key64 > 0x7FFFFFFFULL) {
            std::fprintf(stderr, "Malformed line in %s.index: '%s'\n", prefix.c_str(), line.c_str());
            ::close(fd);
            return false;
        }
        if (off > dsz || len > dsz - off || len == 0) {
            std::fprintf(stderr, "Out-of-bounds or empty record in %s.index for key=%llu\n",
                         prefix.c_str(), (unsigned long long)key64);
            ::close(fd);
            return false;
        }
        uint32_t key = static_cast<uint32_t>(key64);
        if (key >= out_by_key.size()) {
            out_by_key.resize(key + 1);
            present.resize(key + 1, 0);
        }
        if (present[key]) {
            std::fprintf(stderr, "Duplicate key %u in %s.index\n", key, prefix.c_str());
            ::close(fd);
            return false;
        }
        std::string s(static_cast<size_t>(len), '\0');
        if (!pread_exact(fd, &s[0], static_cast<size_t>(len), off)) { ::close(fd); return false; }
        if (s.back() != '\0') {
            std::fprintf(stderr, "Missing trailing NUL terminator in %s for key=%u\n", prefix.c_str(), key);
            ::close(fd);
            return false;
        }
        while (!s.empty() && (s.back() == '\0' || s.back() == '\n' || s.back() == '\r')) s.pop_back();
        out_by_key[key] = std::move(s);
        present[key] = 1;
    }
    ::close(fd);
    return true;
}

// Read resDB payload for a given logical offset & length across either merged `resDB` or sharded `resDB.0..N`
struct ResDbReader {
    std::vector<int> fds;
    std::vector<uint64_t> cum_sizes; // size = fds.size() + 1

    bool open(const std::string& prefix) {
        struct stat st{};
        if (stat(prefix.c_str(), &st) == 0 && st.st_size > 0) {
            int fd = ::open(prefix.c_str(), O_RDONLY);
            if (fd < 0) return false;
            fds.push_back(fd);
            cum_sizes = {0, static_cast<uint64_t>(st.st_size)};
            return true;
        }
        // Sharded MMseqs2 DB: prefix.0, prefix.1, ...
        cum_sizes.push_back(0);
        for (int i = 0; ; i++) {
            std::string p = prefix + "." + std::to_string(i);
            if (stat(p.c_str(), &st) != 0) break;
            int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) return false;
            fds.push_back(fd);
            cum_sizes.push_back(cum_sizes.back() + static_cast<uint64_t>(st.st_size));
        }
        return !fds.empty();
    }

    bool read_record(uint64_t off, size_t len, std::string& out) const {
        out.resize(len);
        size_t pos = 0;
        uint64_t cur = off;
        while (pos < len) {
            auto it = std::upper_bound(cum_sizes.begin(), cum_sizes.end(), cur);
            if (it == cum_sizes.begin() || it == cum_sizes.end()) return false;
            size_t shard = static_cast<size_t>((it - cum_sizes.begin()) - 1);
            uint64_t local_off = cur - cum_sizes[shard];
            uint64_t avail = cum_sizes[shard + 1] - cur;
            size_t take = static_cast<size_t>(std::min<uint64_t>(len - pos, avail));
            if (!pread_exact(fds[shard], &out[pos], take, local_off)) return false;
            pos += take;
            cur += take;
        }
        return true;
    }

    uint64_t total_size() const {
        return cum_sizes.empty() ? 0 : cum_sizes.back();
    }

    ~ResDbReader() {
        for (int fd : fds) ::close(fd);
    }
};

struct AlnRow {
    uint32_t tkey = 0;
    double bits = 0.0;
    double seqid = 0.0;
    double evalue = 0.0;
    int qStart0 = 0, qEnd0 = 0, qLen = 0;
    int tStart0 = 0, tEnd0 = 0, tLen = 0;
    std::string cigar;
    std::string acc;
    size_t orig_idx = 0;
};

static bool replay_cigar_to_a3m(
    const AlnRow& r,
    const std::string& t_slice_raw,
    std::string& a3m_out,
    std::string& afa_out,
    std::string* dna_afa_out,
    std::string& err
) {
    // Reject ambiguous single-point endpoints (never silently force '+')!
    if (r.qStart0 == r.qEnd0 || r.tStart0 == r.tEnd0) {
        err = "Ambiguous single-point orientation in resDB (q=" + std::to_string(r.qStart0) + ".." +
              std::to_string(r.qEnd0) + ", t=" + std::to_string(r.tStart0) + ".." + std::to_string(r.tEnd0) + ")";
        return false;
    }
    const bool q_rev = (r.qStart0 > r.qEnd0);
    const bool t_rev = (r.tStart0 > r.tEnd0);
    const int q_lo = std::min(r.qStart0, r.qEnd0);
    const int q_hi = std::max(r.qStart0, r.qEnd0);
    const int expected_q_span = q_hi - q_lo + 1;
    const int expected_t_span = std::abs(r.tEnd0 - r.tStart0) + 1;

    if (static_cast<int>(t_slice_raw.size()) != expected_t_span) {
        err = "Target slice length mismatch: got " + std::to_string(t_slice_raw.size()) +
              " expected " + std::to_string(expected_t_span);
        return false;
    }

    // Orient target slice in alignment direction: if t_rev, reverse-complement target slice first
    std::string t_aln_seq;
    if (!t_rev) {
        t_aln_seq = t_slice_raw;
    } else {
        t_aln_seq.resize(t_slice_raw.size());
        for (size_t i = 0; i < t_slice_raw.size(); i++) {
            t_aln_seq[i] = comp_iupac_char(t_slice_raw[t_slice_raw.size() - 1 - i], false);
        }
    }

    // Replay CIGAR in alignment direction (strict validation matching Codex §41 10 negative cases):
    //   M: 1 query + 1 target -> uppercase target base
    //   D: 0 query + 1 target -> lowercase target base (insertion relative to query)
    //   I: 1 query + 0 target -> '-' (deletion relative to query)
    if (r.cigar.empty()) { err = "Empty CIGAR string"; return false; }
    std::string core;
    core.reserve(t_aln_seq.size() + 16);
    int64_t q_consumed = 0;
    int64_t t_pos = 0;
    size_t ci = 0;
    const size_t cn = r.cigar.size();
    while (ci < cn) {
        bool has_digits = false;
        uint64_t count = 0;
        while (ci < cn && r.cigar[ci] >= '0' && r.cigar[ci] <= '9') {
            has_digits = true;
            count = count * 10 + static_cast<uint64_t>(r.cigar[ci] - '0');
            if (count > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                err = "CIGAR count overflow in " + r.cigar; return false;
            }
            ci++;
        }
        if (ci >= cn) { err = "Truncated CIGAR (trailing digits): " + r.cigar; return false; }
        if (has_digits && count == 0) { err = "Zero count forbidden in CIGAR: " + r.cigar; return false; }
        if (!has_digits) count = 1;
        char op = r.cigar[ci++];
        if (op == 'M') {
            if (t_pos + static_cast<int64_t>(count) > static_cast<int64_t>(t_aln_seq.size())) {
                err = "CIGAR M exceeds target slice in " + r.cigar; return false;
            }
            for (uint64_t k = 0; k < count; k++) core.push_back(to_rna_upper(t_aln_seq[static_cast<size_t>(t_pos++)]));
            q_consumed += static_cast<int64_t>(count);
        } else if (op == 'D') {
            if (t_pos + static_cast<int64_t>(count) > static_cast<int64_t>(t_aln_seq.size())) {
                err = "CIGAR D exceeds target slice in " + r.cigar; return false;
            }
            for (uint64_t k = 0; k < count; k++) core.push_back(to_rna_lower(t_aln_seq[static_cast<size_t>(t_pos++)]));
        } else if (op == 'I') {
            for (uint64_t k = 0; k < count; k++) core.push_back('-');
            q_consumed += static_cast<int64_t>(count);
        } else {
            err = std::string("Unsupported CIGAR op '") + op + "' in " + r.cigar;
            return false;
        }
    }

    if (q_consumed != expected_q_span || t_pos != expected_t_span) {
        err = "CIGAR span mismatch: q=" + std::to_string(q_consumed) + "/" + std::to_string(expected_q_span) +
              " t=" + std::to_string(t_pos) + "/" + std::to_string(expected_t_span) + " cigar=" + r.cigar;
        return false;
    }

    // If query was reversed in alignment, reverse-complement the entire core A3M string
    // (preserves case: uppercase match stays uppercase, lowercase insertion stays lowercase, '-' stays '-')
    if (q_rev) {
        std::string flipped(core.size(), '\0');
        for (size_t i = 0; i < core.size(); i++) {
            flipped[i] = comp_iupac_char(core[core.size() - 1 - i], true);
        }
        core.swap(flipped);
    }

    // Pad leading and trailing unaligned query positions
    const int lead = q_lo;
    const int trail = r.qLen - 1 - q_hi;
    if (lead < 0 || trail < 0) { err = "Negative query pad"; return false; }

    a3m_out.clear();
    a3m_out.reserve(static_cast<size_t>(lead) + core.size() + static_cast<size_t>(trail));
    a3m_out.append(static_cast<size_t>(lead), '-');
    a3m_out.append(core);
    a3m_out.append(static_cast<size_t>(trail), '-');

    afa_out.clear();
    afa_out.reserve(static_cast<size_t>(r.qLen));
    if (dna_afa_out) { dna_afa_out->clear(); dna_afa_out->reserve(static_cast<size_t>(r.qLen)); }
    for (char ch : a3m_out) {
        if (!(ch >= 'a' && ch <= 'z')) {
            afa_out.push_back(ch);
            if (dna_afa_out) dna_afa_out->push_back(to_trackb_dna_char(ch));
        }
    }
    if (static_cast<int>(afa_out.size()) != r.qLen) {
        err = "Projected AFA length mismatch: " + std::to_string(afa_out.size()) + " != " + std::to_string(r.qLen);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
            "Usage:\n"
            "  %s build-index <targetDB_prefix>\n"
            "  %s extract-subdb <targetDB_prefix> <alnDB_prefix> <out_sub_tdb_prefix> "
            "[--io-threads N] [--gap-kb G] [--max-chunk-kb M] [--verify-sha]\n"
            "  %s export <qDB_prefix> <targetDB_prefix> <resDB_prefix> <out_dir> "
            "[--mode all|dedup] [--max-seqs K] [--also-dna-afa] [--verify-sha] [--threads T] "
            "[--io-threads N] [--hdr-gap-kb G] [--seq-gap-kb G]\n",
            argv[0], argv[0], argv[0]);
        return 2;
    }

    std::string subcmd = argv[1];
    if (subcmd == "build-index") {
        std::string tdb = argv[2];
        bool ok1 = build_one_binidx(tdb, tdb + ".index", tdb + ".binidx", false);
        bool ok2 = build_one_binidx(tdb + "_h", tdb + "_h.index", tdb + "_h.binidx", true);
        return (ok1 && ok2) ? 0 : 1;
    }

    if (subcmd == "extract-subdb") {
        if (argc < 5) {
            std::fprintf(stderr, "Usage: %s extract-subdb <targetDB> <alnDB> <out_sub_tdb> [--io-threads N] [--gap-kb G] [--max-chunk-kb M] [--verify-sha]\n", argv[0]);
            return 2;
        }
        std::string tdb = argv[2];
        std::string rdb = argv[3];
        std::string out_pref = argv[4];
        int io_threads = 32;
        size_t gap_kb = 64;
        size_t max_chunk_kb = 2048;
        bool verify_sha = false;
        for (int i = 5; i < argc; i++) {
            std::string a = argv[i];
            if (a == "--io-threads" && i + 1 < argc) io_threads = std::max(1, std::atoi(argv[++i]));
            else if (a == "--gap-kb" && i + 1 < argc) gap_kb = std::stoull(argv[++i]);
            else if (a == "--max-chunk-kb" && i + 1 < argc) max_chunk_kb = std::max<size_t>(64, std::stoull(argv[++i]));
            else if (a == "--verify-sha") verify_sha = true;
            else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
        }
        double t0 = now_sec();
        MappedBinIdx seq_idx;
        if (!seq_idx.open_and_verify(tdb + ".binidx", tdb, tdb + ".index", false, verify_sha)) return 1;
        {
            int dt_fd = ::open((rdb + ".dbtype").c_str(), O_RDONLY);
            uint32_t dbtype = 0;
            if (dt_fd < 0 || ::read(dt_fd, &dbtype, 4) != 4 || dbtype != 5) {
                std::fprintf(stderr, "Invalid or non-alignment alnDB.dbtype (expected 5, got %u)\n", dbtype);
                if (dt_fd >= 0) ::close(dt_fd);
                return 1;
            }
            ::close(dt_fd);
        }
        ResDbReader res_reader;
        if (!res_reader.open(rdb)) { std::fprintf(stderr, "Failed to open alnDB: %s\n", rdb.c_str()); return 1; }
        std::vector<uint32_t> tkeys;
        {
            std::ifstream ridx(rdb + ".index");
            if (!ridx) { std::fprintf(stderr, "Failed to open %s.index\n", rdb.c_str()); return 1; }
            std::string line, payload;
            const uint64_t res_total = res_reader.total_size();
            while (std::getline(ridx, line)) {
                uint64_t qk = 0, off = 0, len = 0;
                if (!split_index_line_3u64(line, qk, off, len) || len == 0 || off > res_total || len > res_total - off) {
                    std::fprintf(stderr, "FATAL malformed line in %s.index\n", rdb.c_str());
                    return 1;
                }
                if (!res_reader.read_record(off, static_cast<size_t>(len), payload)) return 1;
                const char* p = payload.data();
                const char* end = payload.empty() ? p : (p + payload.size());
                while (p < end) {
                    while (p < end && (*p == '\0' || *p == '\n' || *p == '\r')) p++;
                    if (p >= end) break;
                    const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
                    const char* lend = nl ? nl : end;
                    const char* tab = static_cast<const char*>(std::memchr(p, '\t', static_cast<size_t>(lend - p)));
                    if (tab && tab > p) {
                        uint64_t tk64 = 0;
                        if (!parse_u64_strict(std::string(p, static_cast<size_t>(tab - p)), tk64) || tk64 > 0x7FFFFFFFULL) {
                            std::fprintf(stderr, "FATAL invalid tkey in %s\n", rdb.c_str());
                            return 1;
                        }
                        tkeys.push_back(static_cast<uint32_t>(tk64));
                    }
                    p = nl ? (nl + 1) : end;
                }
            }
        }
        std::sort(tkeys.begin(), tkeys.end());
        tkeys.erase(std::unique(tkeys.begin(), tkeys.end()), tkeys.end());

        struct SubReq { uint32_t tkey; uint64_t off; uint32_t len; };
        std::vector<SubReq> reqs;
        reqs.reserve(tkeys.size());
        uint64_t total_out_bytes = 0;
        for (uint32_t tk : tkeys) {
            if (tk >= seq_idx.hdr->capacity || !seq_idx.entries[tk].present) {
                std::fprintf(stderr, "FATAL missing tkey %u in %s.binidx\n", tk, tdb.c_str());
                return 1;
            }
            const auto& se = seq_idx.entries[tk];
            reqs.push_back({tk, se.offset, se.length});
            total_out_bytes += se.length;
        }
        std::sort(reqs.begin(), reqs.end(), [](const SubReq& a, const SubReq& b) { return a.off < b.off; });

        struct ChunkSpan { size_t first; size_t last; uint64_t off; size_t len; };
        std::vector<ChunkSpan> chunks;
        const uint64_t gap = gap_kb * 1024ULL;
        const uint64_t max_c = max_chunk_kb * 1024ULL;
        if (!reqs.empty()) {
            size_t f = 0;
            uint64_t cs = reqs[0].off, ce = cs + reqs[0].len;
            for (size_t i = 1; i < reqs.size(); i++) {
                uint64_t rs = reqs[i].off, re = rs + reqs[i].len;
                uint64_t ne = std::max(ce, re);
                if (rs <= ce + gap && (ne - cs) <= max_c) {
                    ce = ne;
                } else {
                    chunks.push_back({f, i, cs, static_cast<size_t>(ce - cs)});
                    f = i; cs = rs; ce = re;
                }
            }
            chunks.push_back({f, reqs.size(), cs, static_cast<size_t>(ce - cs)});
        }

        // Precompute output offsets per req (in offset order) and write out_sub_tdb directly in parallel via pwrite!
        std::vector<uint64_t> out_offs(reqs.size(), 0);
        uint64_t cur_out = 0;
        for (size_t i = 0; i < reqs.size(); i++) {
            out_offs[i] = cur_out;
            cur_out += reqs[i].len;
        }
        int tseq_fd = ::open(tdb.c_str(), O_RDONLY);
        int out_fd = ::open(out_pref.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (tseq_fd < 0 || out_fd < 0) {
            std::fprintf(stderr, "FATAL open failed for extract-subdb\n");
            if (tseq_fd >= 0) ::close(tseq_fd);
            if (out_fd >= 0) ::close(out_fd);
            return 1;
        }
        if (total_out_bytes > 0 && ::ftruncate(out_fd, static_cast<off_t>(total_out_bytes)) != 0) {
            std::fprintf(stderr, "FATAL ftruncate failed on %s\n", out_pref.c_str());
            ::close(tseq_fd); ::close(out_fd);
            return 1;
        }
        uint64_t coalesced_bytes = 0;
        for (const auto& c : chunks) coalesced_bytes += c.len;

        int io_err = 0;
        const int eff_t = std::max(1, std::min<int>(io_threads, static_cast<int>(std::max<size_t>(1, chunks.size()))));
        #ifdef _OPENMP
        #pragma omp parallel num_threads(eff_t) reduction(|:io_err)
        #endif
        {
            std::vector<char> rbuf, wbuf;
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 4)
            #endif
            for (size_t ci = 0; ci < chunks.size(); ci++) {
                if (io_err) continue;
                const auto& ch = chunks[ci];
                if (rbuf.size() < ch.len) rbuf.resize(ch.len);
                if (!pread_exact(tseq_fd, rbuf.data(), ch.len, ch.off)) { io_err = 1; continue; }
                // Pack contiguous output slice for all reqs in this chunk into wbuf -> 1 pwrite per chunk!
                size_t pack_len = 0;
                for (size_t ri = ch.first; ri < ch.last; ri++) pack_len += reqs[ri].len;
                wbuf.resize(pack_len);
                size_t wp = 0;
                for (size_t ri = ch.first; ri < ch.last; ri++) {
                    std::memcpy(wbuf.data() + wp, rbuf.data() + static_cast<size_t>(reqs[ri].off - ch.off), reqs[ri].len);
                    wp += reqs[ri].len;
                }
                uint64_t woff = out_offs[ch.first];
                const char* ptr = wbuf.data();
                size_t rem = pack_len;
                while (rem > 0) {
                    ssize_t w = ::pwrite(out_fd, ptr, rem, static_cast<off_t>(woff));
                    if (w < 0) { if (errno == EINTR) continue; io_err = 1; break; }
                    if (w == 0) { io_err = 1; break; }
                    ptr += w; woff += static_cast<uint64_t>(w); rem -= static_cast<size_t>(w);
                }
            }
        }
        ::close(tseq_fd);
        ::close(out_fd);
        if (io_err) { std::fprintf(stderr, "FATAL I/O error in extract-subdb\n"); return 1; }

        // Write .index sorted strictly ascending by tkey (MMseqs2 DBReader requirement)
        struct IdxRow { uint32_t tk; uint64_t off; uint32_t len; };
        std::vector<IdxRow> irows;
        irows.reserve(reqs.size());
        for (size_t i = 0; i < reqs.size(); i++) irows.push_back({reqs[i].tkey, out_offs[i], reqs[i].len});
        std::sort(irows.begin(), irows.end(), [](const IdxRow& a, const IdxRow& b) { return a.tk < b.tk; });
        {
            std::ofstream fidx(out_pref + ".index", std::ios::binary | std::ios::trunc);
            if (!fidx) { std::fprintf(stderr, "FATAL failed writing %s.index\n", out_pref.c_str()); return 1; }
            for (const auto& r : irows) fidx << r.tk << '\t' << r.off << '\t' << r.len << '\n';
            fidx.flush();
            if (!fidx) return 1;
        }
        // Copy .dbtype verbatim from parent targetDB
        {
            uint32_t dt = seq_idx.hdr->src_data_dbtype;
            uint8_t b[4] = { uint8_t(dt & 0xff), uint8_t((dt >> 8) & 0xff), uint8_t((dt >> 16) & 0xff), uint8_t((dt >> 24) & 0xff) };
            std::ofstream fdt(out_pref + ".dbtype", std::ios::binary | std::ios::trunc);
            fdt.write(reinterpret_cast<const char*>(b), 4);
            if (!fdt) return 1;
        }
        double wall_s = now_sec() - t0;
        std::printf(
            "{\"subcmd\": \"extract-subdb\", \"unique_tkeys\": %zu, \"pread_calls\": %zu, "
            "\"coalesced_mb\": %.3f, \"out_mb\": %.3f, \"wall_s\": %.4f}\n",
            reqs.size(), chunks.size(), coalesced_bytes / 1048576.0, total_out_bytes / 1048576.0, wall_s
        );
        return 0;
    }

    if (subcmd != "export" || argc < 6) {
        std::fprintf(stderr, "Invalid command or missing args.\n");
        return 2;
    }

    std::string qdb = argv[2];
    std::string tdb = argv[3];
    std::string rdb = argv[4];
    std::string out_dir = argv[5];
    std::string weak_db;
    bool rescore=false, explicit_cap=false;
    size_t p1_cap=100;
    std::string mode = "dedup";
    size_t max_seqs = 0; // 0 = unlimited
    bool also_dna_afa = false;
    bool verify_sha = false;
    bool sort_io = true;
    bool allow_sparse = false;
    int threads = 8;
    int io_threads = 32;
    size_t hdr_gap_kb = 64;
    size_t seq_gap_kb = 64;
    size_t max_chunk_kb = 2048;

    for (int i = 6; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--p1-rescore" && !rescore) rescore=true;
        else if (a == "--p1-cap" && i+1 < argc && !explicit_cap) {
            const std::string cap=argv[++i];
            if (cap!="100" && cap!="300") return 2;
            explicit_cap=true; p1_cap=cap=="300"?300:100;
        }
        else if (a == "--p1-weak" && i+1 < argc && weak_db.empty()) weak_db = argv[++i];
        else if (a == "--max-seqs" && i + 1 < argc) max_seqs = std::stoull(argv[++i]);
        else if (a == "--also-dna-afa") also_dna_afa = true;
        else if (a == "--verify-sha") verify_sha = true;
        else if (a == "--no-sort-io") sort_io = false;
        else if (a == "--allow-sparse") allow_sparse = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--io-threads" && i + 1 < argc) io_threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--hdr-gap-kb" && i + 1 < argc) hdr_gap_kb = std::stoull(argv[++i]);
        else if (a == "--seq-gap-kb" && i + 1 < argc) seq_gap_kb = std::stoull(argv[++i]);
        else if (a == "--max-chunk-kb" && i + 1 < argc) max_chunk_kb = std::max<size_t>(64, std::stoull(argv[++i]));
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }
    const bool overlay = !weak_db.empty();
    if ((rescore && !overlay) || (explicit_cap && !rescore)) return 2;
    if (overlay && (allow_sparse || (mode != "dedup" && !rescore) || max_seqs || weak_db==rdb)) {
        std::fprintf(stderr, "P1 requires two separate, complete inputs, --mode dedup and no truncation\n");
        return 2;
    }
    if (mode != "all" && mode != "dedup") {
        std::fprintf(stderr, "Invalid --mode '%s' (expected 'all' or 'dedup')\n", mode.c_str());
        return 2;
    }

    struct rusage ru0{}, ru1{};
    getrusage(RUSAGE_SELF, &ru0);
    uint64_t rchar0 = 0, rbytes0 = 0, rchar1 = 0, rbytes1 = 0;
    read_proc_io(rchar0, rbytes0);
    double t_start = now_sec();
    MappedBinIdx seq_idx, hdr_idx;
    if (!seq_idx.open_and_verify(tdb + ".binidx", tdb, tdb + ".index", false, verify_sha) ||
        !hdr_idx.open_and_verify(tdb + "_h.binidx", tdb + "_h", tdb + "_h.index", true, verify_sha)) {
        return 1;
    }
    int tseq_fd = ::open(tdb.c_str(), O_RDONLY);
    int thdr_fd = ::open((tdb + "_h").c_str(), O_RDONLY);
    if (tseq_fd < 0 || thdr_fd < 0) {
        std::fprintf(stderr, "Failed to open targetDB / targetDB_h\n");
        return 1;
    }
    // Hint RANDOM on sequence DB when gap coalescing is small; keep kernel adaptive for coalesced chunks
    if (!sort_io || seq_gap_kb == 0) ::posix_fadvise(tseq_fd, 0, 0, POSIX_FADV_RANDOM);
    if (!sort_io || hdr_gap_kb == 0) ::posix_fadvise(thdr_fd, 0, 0, POSIX_FADV_RANDOM);

    std::vector<std::string> q_seqs, q_hdrs;
    std::vector<uint8_t> q_present, qh_present;
    if (!load_small_mmseqs_db(qdb, q_seqs, q_present) || !load_small_mmseqs_db(qdb + "_h", q_hdrs, qh_present)) {
        std::fprintf(stderr, "Failed to load query DB: %s\n", qdb.c_str());
        return 1;
    }
    if (q_present != qh_present) {
        std::fprintf(stderr, "FATAL: query DB and query header DB key sets do not match\n");
        return 1;
    }

    struct ResEntry { uint32_t qkey; uint64_t off; size_t len; bool has_rec; };
    auto load_alignment = [&](const std::string& rdb, ResDbReader& res_reader,
                              std::vector<ResEntry>& q_entries) -> int {
        // Verify resDB.dbtype == 5 (alignment DB)
        {
            int dt_fd = ::open((rdb + ".dbtype").c_str(), O_RDONLY);
            uint32_t dbtype = 0;
            if (dt_fd < 0 || ::read(dt_fd, &dbtype, 4) != 4 || dbtype != 5) {
                std::fprintf(stderr, "Invalid or non-alignment resDB.dbtype (expected 5, got %u)\n", dbtype);
                if (dt_fd >= 0) ::close(dt_fd);
                return 1;
            }
            ::close(dt_fd);
        }

        if (!res_reader.open(rdb)) {
            std::fprintf(stderr, "Failed to open resDB: %s\n", rdb.c_str());
            return 1;
        }

        {
            std::unordered_set<uint32_t> seen_q;
            std::ifstream ridx(rdb + ".index");
            if (!ridx) { std::fprintf(stderr, "Failed to open %s.index\n", rdb.c_str()); return 1; }
            std::string line;
            size_t lineno = 0;
            const uint64_t res_total = res_reader.total_size();
            while (std::getline(ridx, line)) {
                lineno++;
                uint64_t qk64 = 0, off = 0, len = 0;
                if (!split_index_line_3u64(line, qk64, off, len) || qk64 > 0x7FFFFFFFULL) {
                    std::fprintf(stderr, "FATAL malformed line %zu in %s.index: '%s'\n",
                                 lineno, rdb.c_str(), line.c_str());
                    return 1;
                }
                uint32_t qk = static_cast<uint32_t>(qk64);
                if (qk >= q_present.size() || !q_present[qk]) {
                    std::fprintf(stderr, "FATAL unknown query key %u in %s.index\n", qk, rdb.c_str());
                    return 1;
                }
                if (!seen_q.insert(qk).second) {
                    std::fprintf(stderr, "FATAL duplicate query key %u in %s.index\n", qk, rdb.c_str());
                    return 1;
                }
                if (len == 0 || off > res_total || len > res_total - off) {
                    std::fprintf(stderr, "FATAL invalid record range for qkey=%u in %s.index (off=%llu len=%llu total=%llu)\n",
                                 qk, rdb.c_str(), (unsigned long long)off, (unsigned long long)len, (unsigned long long)res_total);
                    return 1;
                }
                q_entries.push_back({qk, off, static_cast<size_t>(len), true});
            }
            if (ridx.bad()) {
                std::fprintf(stderr, "FATAL I/O error reading %s.index\n", rdb.c_str());
                return 1;
            }
            for (uint32_t qk_all = 0; qk_all < q_present.size(); qk_all++) {
                if (q_present[qk_all] && !seen_q.count(qk_all)) {
                    if (!allow_sparse) {
                        std::fprintf(stderr, "FATAL missing query key %u in %s.index (strict completeness enforced)\n",
                                     qk_all, rdb.c_str());
                        return 1;
                    }
                    q_entries.push_back({qk_all, 0, 0, false});
                }
            }
        }

        if (overlay) {
            std::vector<std::pair<uint64_t,size_t>> spans;
            for (const auto& e : q_entries) spans.emplace_back(e.off, e.len);
            std::sort(spans.begin(),spans.end());
            uint64_t pos=0;
            for (const auto& x : spans) {
                if (x.first!=pos) { std::fprintf(stderr,"Bad packed alignment range\n"); return 1; }
                pos+=x.second;
            }
            if (pos!=res_reader.total_size()) { std::fprintf(stderr,"Bad alignment length\n"); return 1; }
        }
        return 0;
    };
    ResDbReader res_reader, supplement;
    std::vector<ResEntry> q_entries, weak_entries;
    if (load_alignment(rdb,res_reader,q_entries)) return 1;
    std::unordered_map<uint32_t,ResEntry> by_key;
    if (overlay) {
        if (load_alignment(weak_db,supplement,weak_entries)) return 1;
        for (const auto& e : weak_entries) by_key.emplace(e.qkey,e);
        if (by_key.size()!=q_entries.size()) return 1;
    }

    if (::mkdir(out_dir.c_str(), 0755) != 0) {
        if (errno == EEXIST) {
            struct stat st_out{};
            if (stat(out_dir.c_str(), &st_out) != 0 || !S_ISDIR(st_out.st_mode)) {
                std::fprintf(stderr, "FATAL output path exists and is not a directory: %s\n", out_dir.c_str());
                return 1;
            }
        } else {
            std::fprintf(stderr, "FATAL failed to create output directory %s: %s\n",
                         out_dir.c_str(), std::strerror(errno));
            return 1;
        }
    }

    std::vector<std::string> created_outputs;
    bool export_committed = false;
    struct CleanupGuard {
        std::vector<std::string>& paths;
        bool& committed;
        ~CleanupGuard() {
            if (!committed) {
                for (const auto& p : paths) ::unlink(p.c_str());
            }
        }
    } cleanup_guard{created_outputs, export_committed};

    // Pre-validate all query stems and output paths before creating any file
    const size_t nq = q_entries.size();
    struct QueryWork {
        uint32_t qkey = 0;
        std::string qname;
        std::string qseq_rna;
        std::string qseq_dna;
        std::vector<AlnRow> rows;
        size_t strict_raw=0, strict_kept=0;
        std::vector<AlnRow> kept;
        size_t raw_intervals = 0;
        size_t unique_targets = 0;
        size_t pread_bytes = 0;
        std::vector<std::string> out_hdrs;
        std::vector<std::string> out_a3ms;
        std::vector<std::string> out_afas;
        std::vector<std::string> out_dnas;
    };
    std::vector<QueryWork> qworks(nq);
    {
        std::unordered_set<std::string> seen_qnames;
        auto check_not_dir = [](const std::string& path) -> bool {
            struct stat st{};
            if (lstat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return false;
            return true;
        };
        for (size_t qi = 0; qi < nq; qi++) {
            const auto& qe = q_entries[qi];
            if (qe.qkey >= q_seqs.size() || qe.qkey >= q_hdrs.size() || !q_present[qe.qkey]) {
                std::fprintf(stderr, "Query key %u out of range\n", qe.qkey);
                return 1;
            }
            std::string qname = q_hdrs[qe.qkey];
            size_t sp = qname.find_first_of(" \t");
            if (sp != std::string::npos) qname = qname.substr(0, sp);
            if (qname.empty() || qname == "." || qname == ".." || qname.find('/') != std::string::npos) {
                std::fprintf(stderr, "FATAL invalid query name '%s' for qkey=%u\n", qname.c_str(), qe.qkey);
                return 1;
            }
            if (!seen_qnames.insert(qname).second) {
                std::fprintf(stderr, "FATAL duplicate query output stem '%s' (qkey=%u)\n", qname.c_str(), qe.qkey);
                return 1;
            }
            const std::string p_a3m = out_dir + "/" + qname + ".a3m";
            const std::string p_afa = out_dir + "/" + qname + ".afa";
            const std::string p_dna = out_dir + "/" + qname + ".dna.afa";
            if (!check_not_dir(p_a3m) || !check_not_dir(p_afa) || (also_dna_afa && !check_not_dir(p_dna))) {
                std::fprintf(stderr, "FATAL output file path occupied by directory for query %s\n", qname.c_str());
                return 1;
            }
            qworks[qi].qkey = qe.qkey;
            qworks[qi].qname = std::move(qname);
        }
    }

    // STAGE 1: Parse and strictly validate ALL resDB query records upfront
    double t_parse0 = now_sec();
    for (size_t qi = 0; qi < nq; qi++) {
        const auto& qe = q_entries[qi];
        auto& qw = qworks[qi];
        qw.qseq_rna = q_seqs[qe.qkey];
        qw.qseq_dna = qw.qseq_rna;
        for (char& ch : qw.qseq_rna) ch = to_rna_upper(ch);
        for (char& ch : qw.qseq_dna) ch = to_trackb_dna_char(ch);
        const int qlen_actual = static_cast<int>(qw.qseq_rna.size());
        if (qlen_actual <= 0) {
            std::fprintf(stderr, "FATAL empty query sequence for qkey=%u (%s)\n", qe.qkey, qw.qname.c_str());
            return 1;
        }
        auto parse_records = [&](const ResEntry& qe, const ResDbReader& res_reader, bool weak) -> int {
            std::string payload;
            const size_t n_start=qw.rows.size();
            if (qe.has_rec) {
                if (qe.len == 0) {
                    std::fprintf(stderr, "FATAL zero-length resDB record for qkey=%u\n", qe.qkey);
                    return 1;
                }
                if (!res_reader.read_record(qe.off, qe.len, payload)) {
                    std::fprintf(stderr, "Failed to read resDB record for qkey=%u\n", qe.qkey);
                    return 1;
                }
                if (payload.empty() || payload.back() != '\0') {
                    std::fprintf(stderr, "FATAL missing trailing NUL terminator in resDB record for qkey=%u\n", qe.qkey);
                    return 1;
                }
                size_t first_nul = payload.find('\0');
                if (first_nul != payload.size() - 1) {
                    std::fprintf(stderr, "FATAL embedded NUL byte at offset %zu in resDB record for qkey=%u\n",
                                 first_nul, qe.qkey);
                    return 1;
                }
            }
    
            const char* p = payload.data();
            const char* end = payload.empty() ? p : (p + payload.size() - 1);
            size_t line_idx = 0;
            while (p < end) {
                const char* nl = static_cast<const char*>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
                const char* lend = nl ? nl : end;
                while (lend > p && lend[-1] == '\r') lend--;
                if (lend == p) {
                    std::fprintf(stderr, "FATAL blank/whitespace-only line in resDB record for qkey=%u\n", qe.qkey);
                    return 1;
                }
                std::vector<std::string> cols;
                const char* c0 = p;
                while (c0 <= lend) {
                    const char* tab = static_cast<const char*>(std::memchr(c0, '\t', static_cast<size_t>(lend - c0)));
                    const char* c1 = tab ? tab : lend;
                    cols.emplace_back(c0, static_cast<size_t>(c1 - c0));
                    if (!tab) break;
                    c0 = tab + 1;
                }
                if (cols.size() != 11 && cols.size() != 15) {
                    std::fprintf(stderr, "Malformed resDB line (expected 11 or 15 cols with CIGAR, got %zu): %.*s\n",
                                 cols.size(), int(lend - p), p);
                    return 1;
                }
                AlnRow r;
                uint64_t tk64 = 0;
                if (!parse_u64_strict(cols[0], tk64) || tk64 > 0x7FFFFFFFULL ||
                    !parse_double_strict(cols[1], r.bits) ||
                    !parse_double_strict(cols[2], r.seqid) ||
                    !parse_double_strict(cols[3], r.evalue) ||
                    !parse_i32_strict(cols[4], r.qStart0) ||
                    !parse_i32_strict(cols[5], r.qEnd0) ||
                    !parse_i32_strict(cols[6], r.qLen) ||
                    !parse_i32_strict(cols[7], r.tStart0) ||
                    !parse_i32_strict(cols[8], r.tEnd0) ||
                    !parse_i32_strict(cols[9], r.tLen)) {
                    std::fprintf(stderr, "FATAL non-numeric or invalid field in resDB line for qkey=%u\n", qe.qkey);
                    return 1;
                }
                r.tkey = static_cast<uint32_t>(tk64);
                r.cigar = std::move(cols.back());
                r.orig_idx = line_idx++;
                if (r.qLen != qlen_actual || r.qStart0 < 0 || r.qStart0 >= qlen_actual ||
                    r.qEnd0 < 0 || r.qEnd0 >= qlen_actual) {
                    std::fprintf(stderr, "qLen/qCoords mismatch in resDB: q=%d..%d qLen=%d actual=%d\n",
                                 r.qStart0, r.qEnd0, r.qLen, qlen_actual);
                    return 1;
                }
                if (overlay) {
                    if (!std::isfinite(r.evalue) || r.evalue<0.0 || !std::isfinite(r.bits) ||
                        std::trunc(r.bits)!=r.bits || r.bits<-2147483648.0 || r.bits>2147483647.0 ||
                        !std::isfinite(r.seqid) || r.tStart0<0 || r.tEnd0<0 ||
                        r.tStart0>=r.tLen || r.tEnd0>=r.tLen || r.qStart0==r.qEnd0 || r.tStart0==r.tEnd0 ||
                        (weak ? !((rescore || r.evalue>1e-3) && r.evalue<=0.05) : r.evalue>1e-3)) {
                        std::fprintf(stderr,"P1 invalid field or threshold in %s branch for key %u\n",weak?"weak":"strict",qe.qkey);
                        return 1;
                    }
                    uint64_t q=0,t=0,m=0;
                    bool digit=false;
                    for (char op : r.cigar) {
                        if (op>='0' && op<='9') {
                            digit=true; m=m*10+op-'0'; if (m>2147483647) return 1;
                        } else {
                            if (!digit) m=1;
                            if (!m || (op!='M' && op!='I' && op!='D')) return 1;
                            if (op!='I') t+=m;
                            if (op!='D') q+=m;
                            m=0;digit=false;
                        }
                    }
                    if (digit || q!=uint64_t(std::abs(r.qEnd0-r.qStart0))+1 ||
                        t!=uint64_t(std::abs(r.tEnd0-r.tStart0))+1) {
                        std::fprintf(stderr,"P1 bad CIGAR span for key %u\n",qe.qkey);
                        return 1;
                    }
                }
                qw.rows.push_back(std::move(r));
                if (!nl) break;
                p = nl + 1;
            }
            if (qe.has_rec && qe.len > 1 && qw.rows.size()==n_start) {
                std::fprintf(stderr, "FATAL non-empty resDB record (len=%zu) parsed 0 alignment rows for qkey=%u\n",
                             qe.len, qe.qkey);
                return 1;
            }
            return 0;
        };
        if (parse_records(qe,res_reader,false)) return 1;
        qw.strict_raw=qw.rows.size();
        if (overlay && parse_records(by_key.at(qe.qkey),supplement,true)) return 1;
    }
    double t_parse_s = now_sec() - t_parse0;

    // STAGE 2: Global cross-query unique-tkey offset-sorted coalesced header fetch
    double t_hdr0 = now_sec();
    struct HdrReq { uint32_t tkey; uint64_t off; uint32_t full_len; uint32_t take; };
    std::vector<HdrReq> hdr_reqs;
    std::unordered_map<uint32_t, std::string> global_acc_map;
    size_t hdr_pread_calls = 0;
    uint64_t hdr_coalesced_bytes = 0;
    {
        std::vector<uint32_t> all_tkeys;
        size_t est_rows = 0;
        for (const auto& qw : qworks) est_rows += qw.rows.size();
        all_tkeys.reserve(est_rows);
        for (const auto& qw : qworks) {
            for (const auto& r : qw.rows) all_tkeys.push_back(r.tkey);
        }
        std::sort(all_tkeys.begin(), all_tkeys.end());
        all_tkeys.erase(std::unique(all_tkeys.begin(), all_tkeys.end()), all_tkeys.end());
        hdr_reqs.reserve(all_tkeys.size());
        for (uint32_t tk : all_tkeys) {
            if (tk >= hdr_idx.hdr->capacity || !hdr_idx.entries[tk].present) {
                std::fprintf(stderr, "FATAL header lookup error: missing tkey %u\n", tk);
                return 1;
            }
            const auto& he = hdr_idx.entries[tk];
            if (he.length == 0 || he.length > (1u << 20)) {
                std::fprintf(stderr, "FATAL invalid header length %u for tkey %u\n", he.length, tk);
                return 1;
            }
            uint32_t take = static_cast<uint32_t>(std::min<uint32_t>(he.length, 256u));
            hdr_reqs.push_back({tk, he.offset, he.length, take});
        }
        if (sort_io) {
            std::sort(hdr_reqs.begin(), hdr_reqs.end(), [](const HdrReq& a, const HdrReq& b) {
                return a.off < b.off;
            });
        }

        // Build coalesced header I/O chunks
        struct ChunkSpan { size_t first_idx; size_t last_idx; uint64_t off; size_t len; };
        std::vector<ChunkSpan> hchunks;
        const uint64_t hgap = sort_io ? (hdr_gap_kb * 1024ULL) : 0ULL;
        const uint64_t max_c = max_chunk_kb * 1024ULL;
        if (!hdr_reqs.empty()) {
            size_t f = 0;
            uint64_t cs = hdr_reqs[0].off;
            uint64_t ce = cs + hdr_reqs[0].take;
            for (size_t i = 1; i < hdr_reqs.size(); i++) {
                uint64_t rs = hdr_reqs[i].off;
                uint64_t re = rs + hdr_reqs[i].take;
                uint64_t new_end = std::max(ce, re);
                if (sort_io && rs <= ce + hgap && (new_end - cs) <= max_c) {
                    ce = new_end;
                } else {
                    hchunks.push_back({f, i, cs, static_cast<size_t>(ce - cs)});
                    f = i; cs = rs; ce = re;
                }
            }
            hchunks.push_back({f, hdr_reqs.size(), cs, static_cast<size_t>(ce - cs)});
        }
        hdr_pread_calls = hchunks.size();
        for (const auto& c : hchunks) hdr_coalesced_bytes += c.len;

        std::vector<std::string> hdr_acc_vals(hdr_reqs.size());
        int hdr_err = 0;
        const int eff_hdr_threads = std::max(1, std::min<int>(io_threads, static_cast<int>(std::max<size_t>(1, hchunks.size()))));
        #ifdef _OPENMP
        #pragma omp parallel num_threads(eff_hdr_threads) reduction(|:hdr_err)
        #endif
        {
            std::vector<char> cbuf;
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 4)
            #endif
            for (size_t ci = 0; ci < hchunks.size(); ci++) {
                const auto& ch = hchunks[ci];
                if (cbuf.size() < ch.len) cbuf.resize(ch.len);
                if (!pread_exact(thdr_fd, cbuf.data(), ch.len, ch.off)) {
                    hdr_err = 1;
                    continue;
                }
                for (size_t ri = ch.first_idx; ri < ch.last_idx; ri++) {
                    const auto& hr = hdr_reqs[ri];
                    const char* hp = cbuf.data() + static_cast<size_t>(hr.off - ch.off);
                    size_t tok_end = 0;
                    while (tok_end < hr.take && hp[tok_end] != ' ' && hp[tok_end] != '\t' &&
                           hp[tok_end] != '\n' && hp[tok_end] != '\r' && hp[tok_end] != '\0') {
                        tok_end++;
                    }
                    if (tok_end == hr.take && hr.take < hr.full_len) {
                        std::string full_h(hr.full_len, '\0');
                        if (!pread_exact(thdr_fd, &full_h[0], hr.full_len, hr.off)) { hdr_err = 1; continue; }
                        size_t ft = 0;
                        while (ft < full_h.size() && full_h[ft] != ' ' && full_h[ft] != '\t' &&
                               full_h[ft] != '\n' && full_h[ft] != '\r' && full_h[ft] != '\0') {
                            ft++;
                        }
                        if (ft == 0) { hdr_err = 1; continue; }
                        hdr_acc_vals[ri].assign(full_h.data(), ft);
                    } else {
                        if (tok_end == 0) { hdr_err = 1; continue; }
                        hdr_acc_vals[ri].assign(hp, tok_end);
                    }
                }
            }
        }
        if (hdr_err) {
            std::fprintf(stderr, "FATAL header pread/lookup error during global batch fetch\n");
            return 1;
        }
        global_acc_map.reserve(hdr_reqs.size() * 2 + 16);
        for (size_t ri = 0; ri < hdr_reqs.size(); ri++) {
            global_acc_map.emplace(hdr_reqs[ri].tkey, std::move(hdr_acc_vals[ri]));
        }
    }
    double t_hdr_io_s = now_sec() - t_hdr0;

    // STAGE 3: Assign accessions, compute denominators, and apply per-query mode (all/dedup)
    double t_dedup0 = now_sec();
    #ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    #endif
    for (size_t qi = 0; qi < nq; qi++) {
        auto& qw = qworks[qi];
        for (auto& r : qw.rows) {
            r.acc = global_acc_map.at(r.tkey);
        }
        qw.raw_intervals = qw.rows.size();
        {
            std::unordered_set<std::string> uniq_acc;
            uniq_acc.reserve(qw.rows.size() * 2 + 16);
            for (const auto& r : qw.rows) uniq_acc.insert(r.acc);
            qw.unique_targets = uniq_acc.size();
        }
        if (mode == "all" && !overlay) {
            qw.kept = std::move(qw.rows);
            if (max_seqs > 0 && qw.kept.size() > max_seqs) qw.kept.resize(max_seqs);
        } else {
            auto less_hit = [](const AlnRow& a, const AlnRow& b) {
                if (a.evalue != b.evalue) return a.evalue < b.evalue;
                if (a.bits != b.bits) return a.bits > b.bits;
                if (a.acc != b.acc) return a.acc < b.acc;
                if (a.qStart0 != b.qStart0) return a.qStart0 < b.qStart0;
                if (a.qEnd0 != b.qEnd0) return a.qEnd0 < b.qEnd0;
                if (a.tStart0 != b.tStart0) return a.tStart0 < b.tStart0;
                if (a.tEnd0 != b.tEnd0) return a.tEnd0 < b.tEnd0;
                return a.orig_idx < b.orig_idx;
            };
            auto boundary=qw.rows.begin()+qw.strict_raw;
            if (mode!="all") std::sort(qw.rows.begin(),boundary,less_hit);
            std::unordered_set<std::string> seen;
            seen.reserve(qw.rows.size() * 2 + 16);
            for (auto it=qw.rows.begin();it!=boundary;++it) {
                auto& r=*it;
                if (seen.insert(r.acc).second || mode=="all") {
                    qw.kept.push_back(std::move(r));
                    if (max_seqs > 0 && qw.kept.size() >= max_seqs) break;
                }
            }
            qw.strict_kept=qw.kept.size();
            if (overlay && seen.size()<1000) {
                // For W2 ties, retain input order (off_p2 then weak_w0), as in AGY's §86 CPU scoring.
                if (rescore) std::stable_sort(boundary,qw.rows.end(),[](const AlnRow& a,const AlnRow& b){return a.evalue<b.evalue;});
                else std::sort(boundary,qw.rows.end(),less_hit);
                for (auto it=boundary;it!=qw.rows.end();++it) {
                    // W2 admits the first span-qualified row per accession. Legacy P1 dedups first.
                    if (rescore && 2LL*(1LL+std::abs(it->qEnd0-it->qStart0))<it->qLen) continue;
                    if (!seen.insert(it->acc).second) continue;
                    if (2LL*(1LL+std::abs(it->qEnd0-it->qStart0))<it->qLen) continue;
                    qw.kept.push_back(std::move(*it));
                    if (qw.kept.size()-qw.strict_kept==p1_cap) break;
                }
            }
        }
        qw.rows.clear();
        qw.rows.shrink_to_fit();
        const size_t nk = qw.kept.size();
        qw.out_hdrs.resize(nk);
        qw.out_a3ms.resize(nk);
        qw.out_afas.resize(nk);
        if (also_dna_afa) qw.out_dnas.resize(nk);
    }
    double t_dedup_s = now_sec() - t_dedup0;

    // STAGE 4: Global cross-query offset-sorted coalesced sequence pread() + parallel CIGAR replay
    double t_seq0 = now_sec();
    struct SeqReq { uint32_t qi; uint32_t hi; uint64_t abs_off; uint32_t slen; };
    std::vector<SeqReq> seq_reqs;
    size_t seq_pread_calls = 0;
    uint64_t seq_coalesced_bytes = 0;
    {
        size_t total_k = 0;
        for (const auto& qw : qworks) total_k += qw.kept.size();
        seq_reqs.reserve(total_k);
        for (size_t qi = 0; qi < nq; qi++) {
            auto& qw = qworks[qi];
            for (size_t hi = 0; hi < qw.kept.size(); hi++) {
                const auto& r = qw.kept[hi];
                if (r.tkey >= seq_idx.hdr->capacity || !seq_idx.entries[r.tkey].present) {
                    std::fprintf(stderr, "FATAL export error on query %s hit %zu (%s): Missing target key in seq binidx: %u\n",
                                 qw.qname.c_str(), hi, r.acc.c_str(), r.tkey);
                    return 1;
                }
                const auto& se = seq_idx.entries[r.tkey];
                if (se.length < 2) {
                    std::fprintf(stderr, "FATAL export error on query %s hit %zu (%s): Invalid target record length < 2\n",
                                 qw.qname.c_str(), hi, r.acc.c_str());
                    return 1;
                }
                int t_seq_len = static_cast<int>(se.length - 2);
                if (r.tLen != t_seq_len) {
                    std::fprintf(stderr, "FATAL export error on query %s hit %zu (%s): tLen mismatch in resDB: %d != %d\n",
                                 qw.qname.c_str(), hi, r.acc.c_str(), r.tLen, t_seq_len);
                    return 1;
                }
                int t_lo = std::min(r.tStart0, r.tEnd0);
                int t_hi = std::max(r.tStart0, r.tEnd0);
                if (t_lo < 0 || t_hi >= t_seq_len) {
                    std::fprintf(stderr, "FATAL export error on query %s hit %zu (%s): Target coords out of bounds %d..%d >= %d\n",
                                 qw.qname.c_str(), hi, r.acc.c_str(), t_lo, t_hi, t_seq_len);
                    return 1;
                }
                uint32_t slen = static_cast<uint32_t>(t_hi - t_lo + 1);
                qw.pread_bytes += slen;
                seq_reqs.push_back({static_cast<uint32_t>(qi), static_cast<uint32_t>(hi),
                                    se.offset + static_cast<uint64_t>(t_lo), slen});
            }
        }
        if (sort_io) {
            std::sort(seq_reqs.begin(), seq_reqs.end(), [](const SeqReq& a, const SeqReq& b) {
                if (a.abs_off != b.abs_off) return a.abs_off < b.abs_off;
                return a.slen < b.slen;
            });
        }

        struct ChunkSpan { size_t first_idx; size_t last_idx; uint64_t off; size_t len; };
        std::vector<ChunkSpan> schunks;
        const uint64_t sgap = sort_io ? (seq_gap_kb * 1024ULL) : 0ULL;
        const uint64_t max_c = max_chunk_kb * 1024ULL;
        if (!seq_reqs.empty()) {
            size_t f = 0;
            uint64_t cs = seq_reqs[0].abs_off;
            uint64_t ce = cs + seq_reqs[0].slen;
            for (size_t i = 1; i < seq_reqs.size(); i++) {
                uint64_t rs = seq_reqs[i].abs_off;
                uint64_t re = rs + seq_reqs[i].slen;
                uint64_t new_end = std::max(ce, re);
                if (sort_io && rs <= ce + sgap && (new_end - cs) <= max_c) {
                    ce = new_end;
                } else {
                    schunks.push_back({f, i, cs, static_cast<size_t>(ce - cs)});
                    f = i; cs = rs; ce = re;
                }
            }
            schunks.push_back({f, seq_reqs.size(), cs, static_cast<size_t>(ce - cs)});
        }
        seq_pread_calls = schunks.size();
        for (const auto& c : schunks) seq_coalesced_bytes += c.len;

        int any_err = 0;
        std::mutex err_mtx;
        std::string first_err_msg;
        const int eff_seq_threads = std::max(1, std::min<int>(io_threads, static_cast<int>(std::max<size_t>(1, schunks.size()))));
        #ifdef _OPENMP
        #pragma omp parallel num_threads(eff_seq_threads) reduction(|:any_err)
        #endif
        {
            std::vector<char> cbuf;
            std::string t_slice;
            #ifdef _OPENMP
            #pragma omp for schedule(dynamic, 8)
            #endif
            for (size_t ci = 0; ci < schunks.size(); ci++) {
                if (any_err) continue;
                const auto& ch = schunks[ci];
                if (cbuf.size() < ch.len) cbuf.resize(ch.len);
                if (!pread_exact(tseq_fd, cbuf.data(), ch.len, ch.off)) {
                    any_err = 1;
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (first_err_msg.empty()) first_err_msg = "pread failed on targetDB";
                    continue;
                }
                for (size_t ri = ch.first_idx; ri < ch.last_idx; ri++) {
                    const auto& sr = seq_reqs[ri];
                    auto& qw = qworks[sr.qi];
                    const auto& r = qw.kept[sr.hi];
                    t_slice.assign(cbuf.data() + static_cast<size_t>(sr.abs_off - ch.off), sr.slen);

                    std::string a3m_s, afa_s, dna_s, emsg;
                    if (!replay_cigar_to_a3m(r, t_slice, a3m_s, afa_s, also_dna_afa ? &dna_s : nullptr, emsg)) {
                        any_err = 1;
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (first_err_msg.empty()) {
                            first_err_msg = "query " + qw.qname + " hit " + std::to_string(sr.hi) +
                                            " (" + r.acc + "): " + emsg;
                        }
                        break;
                    }
                    char strand_ch = ((r.qStart0 > r.qEnd0) != (r.tStart0 > r.tEnd0)) ? '-' : '+';
                    std::ostringstream hss;
                    hss << r.acc << '\t' << static_cast<int>(r.bits) << '\t' << r.seqid << '\t' << r.evalue
                        << '\t' << r.qStart0 << '\t' << r.qEnd0 << '\t' << r.qLen
                        << '\t' << r.tStart0 << '\t' << r.tEnd0 << '\t' << r.tLen
                        << '\t' << strand_ch;
                    qw.out_hdrs[sr.hi] = hss.str();
                    qw.out_a3ms[sr.hi] = std::move(a3m_s);
                    qw.out_afas[sr.hi] = std::move(afa_s);
                    if (also_dna_afa) qw.out_dnas[sr.hi] = std::move(dna_s);
                }
            }
        }
        if (any_err) {
            std::fprintf(stderr, "FATAL export error: %s\n", first_err_msg.c_str());
            return 1;
        }
    }
    double t_seq_io_cigar_s = now_sec() - t_seq0;

    // STAGE 5: Parallel buffered output writing with rollback registration
    double t_write0 = now_sec();
    int write_err = 0;
    std::mutex out_mtx;
    #ifdef _OPENMP
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(|:write_err)
    #endif
    for (size_t qi = 0; qi < nq; qi++) {
        if (write_err) continue;
        const auto& qw = qworks[qi];
        const size_t nk = qw.kept.size();
        const std::string p_a3m = out_dir + "/" + qw.qname + ".a3m";
        const std::string p_afa = out_dir + "/" + qw.qname + ".afa";
        const std::string p_dna = out_dir + "/" + qw.qname + ".dna.afa";

        std::vector<char> buf1(1 << 18), buf2(1 << 18), buf3(also_dna_afa ? (1 << 18) : 1);
        std::ofstream fa3m, fafa, fdna;
        fa3m.rdbuf()->pubsetbuf(buf1.data(), static_cast<std::streamsize>(buf1.size()));
        fafa.rdbuf()->pubsetbuf(buf2.data(), static_cast<std::streamsize>(buf2.size()));
        if (also_dna_afa) fdna.rdbuf()->pubsetbuf(buf3.data(), static_cast<std::streamsize>(buf3.size()));

        fa3m.open(p_a3m, std::ios::binary | std::ios::trunc);
        fafa.open(p_afa, std::ios::binary | std::ios::trunc);
        if (also_dna_afa) fdna.open(p_dna, std::ios::binary | std::ios::trunc);
        {
            std::lock_guard<std::mutex> lk(out_mtx);
            if (fa3m.is_open()) created_outputs.push_back(p_a3m);
            if (fafa.is_open()) created_outputs.push_back(p_afa);
            if (also_dna_afa && fdna.is_open()) created_outputs.push_back(p_dna);
        }
        if (!fa3m.is_open() || !fafa.is_open() || (also_dna_afa && !fdna.is_open())) {
            write_err = 1;
            continue;
        }

        fa3m << '>' << qw.qname << '\n' << qw.qseq_rna << '\n';
        fafa << '>' << qw.qname << '\n' << qw.qseq_rna << '\n';
        if (also_dna_afa) fdna << '>' << qw.qname << '\n' << qw.qseq_dna << '\n';

        for (size_t i = 0; i < nk; i++) {
            fa3m << '>' << qw.out_hdrs[i] << '\n' << qw.out_a3ms[i] << '\n';
            fafa << '>' << qw.out_hdrs[i] << '\n' << qw.out_afas[i] << '\n';
            if (also_dna_afa) fdna << '>' << qw.out_hdrs[i] << '\n' << qw.out_dnas[i] << '\n';
        }
        fa3m.flush(); fa3m.close();
        fafa.flush(); fafa.close();
        if (also_dna_afa) { fdna.flush(); fdna.close(); }
        if (!fa3m || !fafa || (also_dna_afa && !fdna)) {
            write_err = 1;
            continue;
        }
        auto verify_out = [](const std::string& path) -> bool {
            struct stat st{};
            return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
        };
        if (!verify_out(p_a3m) || !verify_out(p_afa) || (also_dna_afa && !verify_out(p_dna))) {
            write_err = 1;
            continue;
        }
    }
    if (write_err) {
        std::fprintf(stderr, "FATAL write/flush/verification error in %s\n", out_dir.c_str());
        return 1;
    }
    double t_write_s = now_sec() - t_write0;

    std::vector<std::string> json_items;
    json_items.reserve(nq);
    size_t total_rows_exported = 0;
    size_t total_raw_intervals = 0;
    size_t total_unique_targets = 0;
    size_t total_pread_bytes = 0;
    for (size_t qi = 0; qi < nq; qi++) {
        const auto& qw = qworks[qi];
        const size_t nk = qw.kept.size();
        total_rows_exported += nk;
        total_raw_intervals += qw.raw_intervals;
        total_unique_targets += qw.unique_targets;
        total_pread_bytes += qw.pread_bytes;
        std::ostringstream jss;
        jss << "{\"qkey\": " << qw.qkey
            << ", \"query\": \"" << qw.qname << "\", \"rows\": " << (nk + 1)
            << ", \"hits\": " << nk
            << ", \"raw_intervals\": " << qw.raw_intervals
            << ", \"unique_targets\": " << qw.unique_targets
            << ", \"retained_rows\": " << nk
            << ", \"pread_bytes\": " << qw.pread_bytes << "}";
        json_items.push_back(jss.str());
    }

    export_committed = true;
    ::close(tseq_fd);
    ::close(thdr_fd);
    double elapsed_s = now_sec() - t_start;
    getrusage(RUSAGE_SELF, &ru1);
    read_proc_io(rchar1, rbytes1);
    long d_minflt = ru1.ru_minflt - ru0.ru_minflt;
    long d_majflt = ru1.ru_majflt - ru0.ru_majflt;
    uint64_t d_rchar = (rchar1 >= rchar0) ? (rchar1 - rchar0) : 0;
    uint64_t d_rbytes = (rbytes1 >= rbytes0) ? (rbytes1 - rbytes0) : 0;
    std::printf(
        "{\"schema_version\": 2, \"exporter_version\": 3, \"mode\": \"%s\", \"sort_io\": %s, "
        "\"threads\": %d, \"io_threads\": %d, \"hdr_gap_kb\": %zu, \"seq_gap_kb\": %zu, "
        "\"queries\": %zu, \"total_hits\": %zu, "
        "\"total_raw_intervals\": %zu, \"total_unique_targets\": %zu, \"total_retained_rows\": %zu, "
        "\"global_unique_tkeys\": %zu, \"hdr_pread_calls\": %zu, \"hdr_coalesced_mb\": %.3f, "
        "\"seq_pread_calls\": %zu, \"seq_coalesced_mb\": %.3f, "
        "\"logical_slice_mb\": %.3f, \"proc_rchar_mb\": %.3f, \"proc_read_bytes_mb\": %.3f, "
        "\"ru_minflt\": %ld, \"ru_majflt\": %ld, "
        "\"stage_s\": {\"parse\": %.4f, \"hdr_io\": %.4f, \"dedup\": %.4f, \"seq_io_cigar\": %.4f, \"write\": %.4f}, "
        "\"wall_s\": %.4f, \"per_query\": [",
        mode.c_str(), sort_io ? "true" : "false",
        threads, io_threads, hdr_gap_kb, seq_gap_kb,
        nq, total_rows_exported,
        total_raw_intervals, total_unique_targets, total_rows_exported,
        hdr_reqs.size(), hdr_pread_calls, hdr_coalesced_bytes / 1048576.0,
        seq_pread_calls, seq_coalesced_bytes / 1048576.0,
        total_pread_bytes / 1048576.0, d_rchar / 1048576.0, d_rbytes / 1048576.0,
        d_minflt, d_majflt,
        t_parse_s, t_hdr_io_s, t_dedup_s, t_seq_io_cigar_s, t_write_s,
        elapsed_s
    );
    for (size_t i = 0; i < json_items.size(); i++) {
        std::printf("%s%s", json_items[i].c_str(), (i + 1 < json_items.size()) ? ", " : "");
    }
    if (overlay) {
        size_t strong=0,supp=0;
        for (auto& qw:qworks) { strong+=qw.strict_kept; supp+=qw.raw_intervals-qw.strict_raw; }
        std::printf("], \"p1\": {\"strict_kept\":%zu,\"weak_raw\":%zu,\"appended\":%zu}}\n",
                    strong,supp,total_rows_exported-strong);
    } else std::printf("]}\n");
    return 0;
}
