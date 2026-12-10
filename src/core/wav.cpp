#include "core/wav.h"

#include <cstring>
#include <fstream>
#include <vector>

#include "core/log.h"

#ifdef RVC_WITH_MINIAUDIO
#define MA_NO_DEVICE_IO
#define MA_NO_ENCODING
#define MA_NO_ENGINE
#define MA_NO_NODE_GRAPH
#define MA_NO_GENERATION
#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"
#endif

namespace rvc {
namespace {

std::uint32_t ReadU32(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) |
         (static_cast<std::uint32_t>(p[3]) << 24);
}

std::uint16_t ReadU16(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

void WriteU32(std::ofstream& f, std::uint32_t v) {
  const char b[4] = {static_cast<char>(v), static_cast<char>(v >> 8),
                     static_cast<char>(v >> 16), static_cast<char>(v >> 24)};
  f.write(b, 4);
}

void WriteU16(std::ofstream& f, std::uint16_t v) {
  const char b[2] = {static_cast<char>(v), static_cast<char>(v >> 8)};
  f.write(b, 2);
}

// Converts one sample to [-1, 1] float given the container format.
f32 DecodeSample(const std::uint8_t* p, int bits, bool is_float) {
  if (is_float) {
    f32 v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
  }
  switch (bits) {
    case 16: {
      const i16 v = static_cast<i16>(ReadU16(p));
      return static_cast<f32>(v) / 32768.0f;
    }
    case 24: {
      i32 v = static_cast<i32>(p[0]) | (static_cast<i32>(p[1]) << 8) |
              (static_cast<i32>(p[2]) << 16);
      if (v & 0x00800000) v |= ~0x00FFFFFF;  // sign extend
      return static_cast<f32>(v) / 8388608.0f;
    }
    case 32: {
      const i32 v = static_cast<i32>(ReadU32(p));
      return static_cast<f32>(v) / 2147483648.0f;
    }
    default:
      return 0.0f;
  }
}

}  // namespace

bool LoadWav(const std::string& path, Audio* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    RVC_ERROR("cannot open wav: %s", path.c_str());
    return false;
  }
  std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(f)),
                                 std::istreambuf_iterator<char>());
  if (data.size() < 12 || std::memcmp(data.data(), "RIFF", 4) != 0 ||
      std::memcmp(data.data() + 8, "WAVE", 4) != 0) {
#ifdef RVC_WITH_MINIAUDIO
    ma_decoder_config dec_cfg = ma_decoder_config_init(ma_format_f32, 1, 0);
    ma_decoder dec;
    if (ma_decoder_init_file(path.c_str(), &dec_cfg, &dec) != MA_SUCCESS) {
      RVC_ERROR("failed to decode audio file: %s", path.c_str());
      return false;
    }
    out->sample_rate = static_cast<int>(dec.outputSampleRate);
    out->samples.clear();
    float chunk[4096];
    for (;;) {
      ma_uint64 frames_read = 0;
      ma_result res = ma_decoder_read_pcm_frames(&dec, chunk, 4096, &frames_read);
      if (frames_read > 0) {
        out->samples.insert(out->samples.end(), chunk, chunk + frames_read);
      }
      if (res != MA_SUCCESS || frames_read < 4096) break;
    }
    ma_decoder_uninit(&dec);
    return !out->samples.empty();
#else
    RVC_ERROR("not a RIFF/WAVE file: %s", path.c_str());
    return false;
#endif
  }

  int channels = 1;
  int bits = 16;
  int sample_rate = 0;
  bool is_float = false;
  const std::uint8_t* pcm = nullptr;
  std::size_t pcm_bytes = 0;

  std::size_t pos = 12;
  while (pos + 8 <= data.size()) {
    const std::uint8_t* chunk = data.data() + pos;
    const std::uint32_t size = ReadU32(chunk + 4);
    const std::uint8_t* body = chunk + 8;
    if (std::memcmp(chunk, "fmt ", 4) == 0 && size >= 16) {
      const std::uint16_t format = ReadU16(body);
      channels = ReadU16(body + 2);
      sample_rate = static_cast<int>(ReadU32(body + 4));
      bits = ReadU16(body + 14);
      is_float = (format == 3) || (format == 0xFFFE && bits == 32);
    } else if (std::memcmp(chunk, "data", 4) == 0) {
      pcm = body;
      pcm_bytes = size;
    }
    pos += 8 + size + (size & 1);  // chunks are word-aligned
  }

  if (!pcm || sample_rate <= 0 || channels <= 0) {
    RVC_ERROR("missing fmt/data chunk in: %s", path.c_str());
    return false;
  }

  const int bytes_per_sample = bits / 8;
  const int frame_bytes = bytes_per_sample * channels;
  if (frame_bytes <= 0) return false;
  const std::size_t frames = pcm_bytes / frame_bytes;

  out->sample_rate = sample_rate;
  out->samples.assign(frames, 0.0f);
  for (std::size_t i = 0; i < frames; ++i) {
    f32 acc = 0.0f;
    for (int c = 0; c < channels; ++c) {
      acc += DecodeSample(pcm + i * frame_bytes + c * bytes_per_sample, bits, is_float);
    }
    out->samples[i] = acc / static_cast<f32>(channels);
  }

  RVC_INFO("loaded wav %s: %d Hz, %d ch, %d-bit, %zu frames", path.c_str(),
           sample_rate, channels, bits, frames);
  return true;
}

bool SaveWav(const std::string& path, const Audio& in, bool float32) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    RVC_ERROR("cannot write wav: %s", path.c_str());
    return false;
  }
  const int bits = float32 ? 32 : 16;
  const std::uint16_t format = float32 ? 3 : 1;
  const std::uint32_t data_bytes = static_cast<std::uint32_t>(in.samples.size()) * (bits / 8);
  const std::uint16_t block_align = static_cast<std::uint16_t>(bits / 8);

  f.write("RIFF", 4);
  WriteU32(f, 36 + data_bytes);
  f.write("WAVE", 4);
  f.write("fmt ", 4);
  WriteU32(f, 16);
  WriteU16(f, format);
  WriteU16(f, 1);  // mono
  WriteU32(f, static_cast<std::uint32_t>(in.sample_rate));
  WriteU32(f, static_cast<std::uint32_t>(in.sample_rate) * block_align);
  WriteU16(f, block_align);
  WriteU16(f, static_cast<std::uint16_t>(bits));
  f.write("data", 4);
  WriteU32(f, data_bytes);

  for (f32 s : in.samples) {
    if (float32) {
      f.write(reinterpret_cast<const char*>(&s), sizeof(s));
    } else {
      f32 clamped = s < -1.0f ? -1.0f : (s > 1.0f ? 1.0f : s);
      const i16 v = static_cast<i16>(clamped * 32767.0f);
      WriteU16(f, static_cast<std::uint16_t>(v));
    }
  }
  return static_cast<bool>(f);
}

}  // namespace rvc
