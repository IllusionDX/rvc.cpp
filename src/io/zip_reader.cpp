#include "io/zip_reader.h"

#include <algorithm>
#include <cstring>

namespace rvc::io {

namespace {

uint16_t ReadLE16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLE32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t ReadLE64(const uint8_t* p) {
  return static_cast<uint64_t>(ReadLE32(p)) | (static_cast<uint64_t>(ReadLE32(p + 4)) << 32);
}

bool Seek64(std::FILE* fp, uint64_t offset) {
#if defined(_WIN32)
  return _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
  return fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

uint64_t Tell64(std::FILE* fp) {
#if defined(_WIN32)
  return static_cast<uint64_t>(_ftelli64(fp));
#else
  return static_cast<uint64_t>(ftello(fp));
#endif
}

// --- Minimal RFC 1951 DEFLATE decompressor ---
struct BitReader {
  const uint8_t* data;
  size_t size;
  size_t pos = 0;
  uint32_t bitbuf = 0;
  int bitcnt = 0;

  bool Ensure(int n) {
    while (bitcnt < n) {
      if (pos >= size) return false;
      bitbuf |= static_cast<uint32_t>(data[pos++]) << bitcnt;
      bitcnt += 8;
    }
    return true;
  }

  bool ReadBits(int n, uint32_t* out) {
    if (n == 0) {
      *out = 0;
      return true;
    }
    if (!Ensure(n)) return false;
    *out = bitbuf & ((1u << n) - 1u);
    bitbuf >>= n;
    bitcnt -= n;
    return true;
  }

  void AlignByte() {
    const int drop = bitcnt & 7;
    bitbuf >>= drop;
    bitcnt -= drop;
  }
};

struct HuffTable {
  static constexpr int kMaxBits = 15;
  int count[kMaxBits + 1] = {0};
  std::vector<uint16_t> symbols;

  bool Build(const uint8_t* lengths, int num_syms) {
    std::memset(count, 0, sizeof(count));
    for (int i = 0; i < num_syms; ++i) {
      if (lengths[i] > kMaxBits) return false;
      count[lengths[i]]++;
    }
    count[0] = 0;
    int offsets[kMaxBits + 1];
    int total = 0;
    for (int bits = 1; bits <= kMaxBits; ++bits) {
      offsets[bits] = total;
      total += count[bits];
    }
    symbols.assign(static_cast<size_t>(total), 0);
    for (int i = 0; i < num_syms; ++i) {
      if (lengths[i] > 0) {
        symbols[static_cast<size_t>(offsets[lengths[i]]++)] = static_cast<uint16_t>(i);
      }
    }
    return true;
  }

  bool Decode(BitReader& br, uint16_t* out) const {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      uint32_t bit = 0;
      if (!br.ReadBits(1, &bit)) return false;
      code |= static_cast<int>(bit);
      const int cnt = count[len];
      if (code - cnt < first) {
        *out = symbols[static_cast<size_t>(index + (code - first))];
        return true;
      }
      index += cnt;
      first = (first + cnt) << 1;
      code <<= 1;
    }
    return false;
  }
};

bool InflateRaw(const uint8_t* src, size_t src_size, std::vector<uint8_t>* out) {
  static const uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,
                                        15, 17, 19, 23, 27, 31, 35, 43, 51,  59,
                                        67, 83, 99, 115,131,163,195,227,258};
  static const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                        2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static const uint16_t kDistBase[30] = {1,    2,    3,    4,    5,    7,    9,    13,   17,   25,
                                         33,   49,   65,   97,   129,  193,  257,  385,  513,  769,
                                         1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289,16385,24577};
  static const uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                         6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
  static const uint8_t kClOrder[19] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                                       11, 4,  12, 3, 13, 2, 14, 1, 15};

  BitReader br{src, src_size};
  out->clear();

  uint32_t bfinal = 0;
  do {
    uint32_t btype = 0;
    if (!br.ReadBits(1, &bfinal) || !br.ReadBits(2, &btype)) return false;

    if (btype == 0) {
      // Uncompressed block
      br.AlignByte();
      uint32_t lo = 0, hi = 0;
      if (!br.ReadBits(16, &lo) || !br.ReadBits(16, &hi)) return false;
      if ((lo ^ 0xFFFFu) != hi) return false;
      if (br.pos + lo > br.size) return false;
      out->insert(out->end(), br.data + br.pos, br.data + br.pos + lo);
      br.pos += lo;
    } else if (btype == 1 || btype == 2) {
      HuffTable litlen, dist;
      if (btype == 1) {
        uint8_t ll[288], dl[32];
        for (int i = 0; i <= 143; ++i) ll[i] = 8;
        for (int i = 144; i <= 255; ++i) ll[i] = 9;
        for (int i = 256; i <= 279; ++i) ll[i] = 7;
        for (int i = 280; i <= 287; ++i) ll[i] = 8;
        for (int i = 0; i < 32; ++i) dl[i] = 5;
        if (!litlen.Build(ll, 288) || !dist.Build(dl, 32)) return false;
      } else {
        uint32_t hlit = 0, hdist = 0, hclen = 0;
        if (!br.ReadBits(5, &hlit) || !br.ReadBits(5, &hdist) || !br.ReadBits(4, &hclen)) {
          return false;
        }
        hlit += 257;
        hdist += 1;
        hclen += 4;
        uint8_t cl_lens[19] = {0};
        for (uint32_t i = 0; i < hclen; ++i) {
          uint32_t v = 0;
          if (!br.ReadBits(3, &v)) return false;
          cl_lens[kClOrder[i]] = static_cast<uint8_t>(v);
        }
        HuffTable cl_tab;
        if (!cl_tab.Build(cl_lens, 19)) return false;

        std::vector<uint8_t> lens(hlit + hdist, 0);
        uint32_t idx = 0;
        while (idx < hlit + hdist) {
          uint16_t sym = 0;
          if (!cl_tab.Decode(br, &sym)) return false;
          if (sym < 16) {
            lens[idx++] = static_cast<uint8_t>(sym);
          } else if (sym == 16) {
            if (idx == 0) return false;
            uint32_t rep = 0;
            if (!br.ReadBits(2, &rep)) return false;
            rep += 3;
            const uint8_t prev = lens[idx - 1];
            while (rep-- && idx < lens.size()) lens[idx++] = prev;
          } else if (sym == 17) {
            uint32_t rep = 0;
            if (!br.ReadBits(3, &rep)) return false;
            rep += 3;
            while (rep-- && idx < lens.size()) lens[idx++] = 0;
          } else if (sym == 18) {
            uint32_t rep = 0;
            if (!br.ReadBits(7, &rep)) return false;
            rep += 11;
            while (rep-- && idx < lens.size()) lens[idx++] = 0;
          } else {
            return false;
          }
        }
        if (!litlen.Build(lens.data(), static_cast<int>(hlit)) ||
            !dist.Build(lens.data() + hlit, static_cast<int>(hdist))) {
          return false;
        }
      }

      for (;;) {
        uint16_t sym = 0;
        if (!litlen.Decode(br, &sym)) return false;
        if (sym < 256) {
          out->push_back(static_cast<uint8_t>(sym));
        } else if (sym == 256) {
          break;
        } else if (sym <= 285) {
          const int li = sym - 257;
          uint32_t extra = 0;
          if (!br.ReadBits(kLenExtra[li], &extra)) return false;
          const size_t length = kLenBase[li] + extra;

          uint16_t dsym = 0;
          if (!dist.Decode(br, &dsym) || dsym >= 30) return false;
          uint32_t dextra = 0;
          if (!br.ReadBits(kDistExtra[dsym], &dextra)) return false;
          const size_t distance = kDistBase[dsym] + dextra;
          if (distance == 0 || distance > out->size()) return false;

          const size_t start = out->size() - distance;
          for (size_t i = 0; i < length; ++i) {
            out->push_back((*out)[start + i]);
          }
        } else {
          return false;
        }
      }
    } else {
      return false;
    }
  } while (!bfinal);
  return true;
}

}  // namespace

ZipReader::~ZipReader() { Close(); }

void ZipReader::Close() {
  if (fp_) {
    std::fclose(fp_);
    fp_ = nullptr;
  }
  file_size_ = 0;
  entries_.clear();
  index_.clear();
}

bool ZipReader::Open(const std::string& path, std::string* err) {
  Close();
  fp_ = std::fopen(path.c_str(), "rb");
  if (!fp_) {
    if (err) *err = "failed to open zip file: " + path;
    return false;
  }
#if defined(_WIN32)
  _fseeki64(fp_, 0, SEEK_END);
#else
  fseeko(fp_, 0, SEEK_END);
#endif
  file_size_ = Tell64(fp_);
  if (file_size_ < 22) {
    if (err) *err = "file too small to be a zip archive";
    Close();
    return false;
  }

  // Locate End of Central Directory (EOCD) in the last 64 KiB + 22 bytes.
  const uint64_t tail_size = std::min<uint64_t>(file_size_, 65536 + 22);
  const uint64_t tail_start = file_size_ - tail_size;
  std::vector<uint8_t> tail(static_cast<size_t>(tail_size));
  if (!Seek64(fp_, tail_start) ||
      std::fread(tail.data(), 1, tail.size(), fp_) != tail.size()) {
    if (err) *err = "failed to read zip tail";
    Close();
    return false;
  }

  int64_t eocd_pos = -1;
  for (int64_t i = static_cast<int64_t>(tail.size()) - 22; i >= 0; --i) {
    if (ReadLE32(tail.data() + i) == 0x06054B50u) {
      eocd_pos = i;
      break;
    }
  }
  if (eocd_pos < 0) {
    if (err) *err = "zip EOCD signature not found";
    Close();
    return false;
  }

  const uint8_t* eocd = tail.data() + eocd_pos;
  uint64_t num_entries = ReadLE16(eocd + 10);
  uint64_t cd_size = ReadLE32(eocd + 12);
  uint64_t cd_offset = ReadLE32(eocd + 16);

  // Check for ZIP64 EOCD locator right before EOCD (20 bytes).
  if ((num_entries == 0xFFFFu || cd_size == 0xFFFFFFFFu || cd_offset == 0xFFFFFFFFu) &&
      eocd_pos >= 20 && ReadLE32(eocd - 20) == 0x07064B50u) {
    const uint64_t z64_eocd_off = ReadLE64(eocd - 12);
    uint8_t z64[56];
    if (Seek64(fp_, z64_eocd_off) && std::fread(z64, 1, sizeof(z64), fp_) == sizeof(z64) &&
        ReadLE32(z64) == 0x06064B50u) {
      num_entries = ReadLE64(z64 + 32);
      cd_size = ReadLE64(z64 + 40);
      cd_offset = ReadLE64(z64 + 48);
    }
  }

  std::vector<uint8_t> cd(static_cast<size_t>(cd_size));
  if (!Seek64(fp_, cd_offset) || std::fread(cd.data(), 1, cd.size(), fp_) != cd.size()) {
    if (err) *err = "failed to read zip central directory";
    Close();
    return false;
  }

  size_t pos = 0;
  entries_.reserve(static_cast<size_t>(num_entries));
  for (uint64_t i = 0; i < num_entries && pos + 46 <= cd.size(); ++i) {
    const uint8_t* h = cd.data() + pos;
    if (ReadLE32(h) != 0x02014B50u) break;

    ZipEntry e;
    e.compression_method = ReadLE16(h + 10);
    e.compressed_size = ReadLE32(h + 20);
    e.uncompressed_size = ReadLE32(h + 24);
    const uint16_t name_len = ReadLE16(h + 28);
    const uint16_t extra_len = ReadLE16(h + 30);
    const uint16_t comment_len = ReadLE16(h + 32);
    e.local_header_offset = ReadLE32(h + 42);

    if (pos + 46 + name_len + extra_len + comment_len > cd.size()) break;
    e.name.assign(reinterpret_cast<const char*>(h + 46), name_len);

    // Parse ZIP64 extra field (header ID 0x0001) if any 32-bit field is sentinel.
    const uint8_t* extra = h + 46 + name_len;
    size_t ep = 0;
    while (ep + 4 <= extra_len) {
      const uint16_t eid = ReadLE16(extra + ep);
      const uint16_t esz = ReadLE16(extra + ep + 2);
      ep += 4;
      if (ep + esz > extra_len) break;
      if (eid == 0x0001u) {
        size_t zp = 0;
        if (e.uncompressed_size == 0xFFFFFFFFu && zp + 8 <= esz) {
          e.uncompressed_size = ReadLE64(extra + ep + zp);
          zp += 8;
        }
        if (e.compressed_size == 0xFFFFFFFFu && zp + 8 <= esz) {
          e.compressed_size = ReadLE64(extra + ep + zp);
          zp += 8;
        }
        if (e.local_header_offset == 0xFFFFFFFFu && zp + 8 <= esz) {
          e.local_header_offset = ReadLE64(extra + ep + zp);
        }
      }
      ep += esz;
    }

    index_[e.name] = entries_.size();
    entries_.push_back(std::move(e));
    pos += 46 + name_len + extra_len + comment_len;
  }

  return !entries_.empty();
}

bool ZipReader::HasEntry(const std::string& name) const {
  return index_.find(name) != index_.end();
}

const ZipEntry* ZipReader::FindEntry(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &entries_[it->second];
}

bool ZipReader::ResolveDataOffset(const ZipEntry& entry, uint64_t* out_data_offset,
                                  std::string* err) const {
  uint8_t lh[30];
  if (!Seek64(fp_, entry.local_header_offset) || std::fread(lh, 1, sizeof(lh), fp_) != sizeof(lh) ||
      ReadLE32(lh) != 0x04034B50u) {
    if (err) *err = "invalid zip local header for " + entry.name;
    return false;
  }
  const uint16_t name_len = ReadLE16(lh + 26);
  const uint16_t extra_len = ReadLE16(lh + 28);
  *out_data_offset = entry.local_header_offset + 30 + name_len + extra_len;
  return true;
}

bool ZipReader::ReadEntry(const std::string& name, std::vector<uint8_t>* out,
                          std::string* err) const {
  const ZipEntry* e = FindEntry(name);
  if (!e) {
    if (err) *err = "zip entry not found: " + name;
    return false;
  }
  uint64_t data_off = 0;
  if (!ResolveDataOffset(*e, &data_off, err)) return false;

  std::vector<uint8_t> raw(static_cast<size_t>(e->compressed_size));
  if (!Seek64(fp_, data_off) ||
      (e->compressed_size > 0 && std::fread(raw.data(), 1, raw.size(), fp_) != raw.size())) {
    if (err) *err = "failed to read zip entry data: " + name;
    return false;
  }

  if (e->compression_method == 0) {
    *out = std::move(raw);
    return true;
  }
  if (e->compression_method == 8) {
    out->reserve(static_cast<size_t>(e->uncompressed_size));
    if (!InflateRaw(raw.data(), raw.size(), out)) {
      if (err) *err = "deflate decompression failed for: " + name;
      return false;
    }
    return true;
  }
  if (err) *err = "unsupported zip compression method for: " + name;
  return false;
}

bool ZipReader::ReadEntrySlice(const std::string& name, uint64_t offset, uint64_t size, void* dst,
                               std::string* err) const {
  const ZipEntry* e = FindEntry(name);
  if (!e) {
    if (err) *err = "zip entry not found: " + name;
    return false;
  }
  if (offset + size > e->uncompressed_size) {
    if (err) *err = "zip slice out of bounds for: " + name;
    return false;
  }
  if (e->compression_method == 0) {
    uint64_t data_off = 0;
    if (!ResolveDataOffset(*e, &data_off, err)) return false;
    if (!Seek64(fp_, data_off + offset) || std::fread(dst, 1, static_cast<size_t>(size), fp_) != size) {
      if (err) *err = "failed to read zip slice for: " + name;
      return false;
    }
    return true;
  }
  std::vector<uint8_t> full;
  if (!ReadEntry(name, &full, err)) return false;
  std::memcpy(dst, full.data() + offset, static_cast<size_t>(size));
  return true;
}

}  // namespace rvc::io
