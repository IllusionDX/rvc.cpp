#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace rvc::io {

struct ZipEntry {
  std::string name;
  uint16_t compression_method = 0;  // 0 = STORE, 8 = DEFLATE
  uint64_t compressed_size = 0;
  uint64_t uncompressed_size = 0;
  uint64_t local_header_offset = 0;
};

// Minimal dependency-free ZIP reader supporting STORE and DEFLATE (RFC 1951) and ZIP64.
class ZipReader {
 public:
  ZipReader() = default;
  ~ZipReader();
  ZipReader(const ZipReader&) = delete;
  ZipReader& operator=(const ZipReader&) = delete;

  bool Open(const std::string& path, std::string* err = nullptr);
  void Close();

  bool HasEntry(const std::string& name) const;
  const ZipEntry* FindEntry(const std::string& name) const;
  const std::vector<ZipEntry>& entries() const { return entries_; }

  // Reads an entire entry into `out` (decompressing if DEFLATE).
  bool ReadEntry(const std::string& name, std::vector<uint8_t>* out,
                 std::string* err = nullptr) const;

  // Reads a byte range [offset, offset + size) from an uncompressed (STORE) entry directly
  // without loading the whole entry into memory; falls back to full read if DEFLATE.
  bool ReadEntrySlice(const std::string& name, uint64_t offset, uint64_t size, void* dst,
                      std::string* err = nullptr) const;

 private:
  bool ResolveDataOffset(const ZipEntry& entry, uint64_t* out_data_offset,
                         std::string* err) const;

  std::FILE* fp_ = nullptr;
  uint64_t file_size_ = 0;
  std::vector<ZipEntry> entries_;
  std::unordered_map<std::string, size_t> index_;
};

}  // namespace rvc::io
