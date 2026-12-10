#pragma once

#include <atomic>
#include <cstddef>
#include <vector>

namespace rvc {

// Lock-free single-producer/single-consumer ring buffer.
// Capacity must be a power of two; only one thread writes and one reads.
class RingBuffer {
 public:
  explicit RingBuffer(std::size_t capacity_pow2)
      : buf_(capacity_pow2), mask_(capacity_pow2 - 1) {}

  std::size_t write(const float* src, std::size_t n) {
    const std::size_t w = write_.load(std::memory_order_relaxed);
    const std::size_t r = read_.load(std::memory_order_acquire);
    const std::size_t free = buf_.size() - (w - r);
    if (n > free) n = free;
    for (std::size_t i = 0; i < n; ++i) buf_[(w + i) & mask_] = src[i];
    write_.store(w + n, std::memory_order_release);
    return n;
  }

  std::size_t read(float* dst, std::size_t n) {
    const std::size_t r = read_.load(std::memory_order_relaxed);
    const std::size_t w = write_.load(std::memory_order_acquire);
    const std::size_t avail = w - r;
    if (n > avail) n = avail;
    for (std::size_t i = 0; i < n; ++i) dst[i] = buf_[(r + i) & mask_];
    read_.store(r + n, std::memory_order_release);
    return n;
  }

  std::size_t available() const {
    return write_.load(std::memory_order_acquire) -
           read_.load(std::memory_order_acquire);
  }

  std::size_t space() const {
    return buf_.size() - (write_.load(std::memory_order_acquire) -
                          read_.load(std::memory_order_acquire));
  }

  void reset() {
    read_.store(0, std::memory_order_release);
    write_.store(0, std::memory_order_release);
  }

 private:
  std::vector<float> buf_;
  std::size_t mask_;
  std::atomic<std::size_t> write_{0};
  std::atomic<std::size_t> read_{0};
};

}  // namespace rvc
