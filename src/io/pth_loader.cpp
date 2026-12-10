#include "io/pth_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "io/pickle_vm.h"
#include "io/zip_reader.h"

namespace rvc::io {

namespace {

bool ParseStorageDType(const std::string& storage_type, rt::DType* out_dtype, bool* is_f64) {
  *is_f64 = false;
  if (storage_type == "FloatStorage") {
    *out_dtype = rt::DType::F32;
    return true;
  }
  if (storage_type == "HalfStorage") {
    *out_dtype = rt::DType::F16;
    return true;
  }
  if (storage_type == "BFloat16Storage") {
    *out_dtype = rt::DType::BF16;
    return true;
  }
  if (storage_type == "IntStorage") {
    *out_dtype = rt::DType::I32;
    return true;
  }
  if (storage_type == "LongStorage") {
    *out_dtype = rt::DType::I64;
    return true;
  }
  if (storage_type == "ByteStorage" || storage_type == "BoolStorage") {
    *out_dtype = rt::DType::U8;
    return true;
  }
  if (storage_type == "DoubleStorage") {
    *out_dtype = rt::DType::F32;
    *is_f64 = true;
    return true;
  }
  return false;
}

bool ExtractIntSeq(const PickleValue* v, std::vector<int64_t>* out) {
  if (!v || (v->kind != PickleValue::Kind::Tuple && v->kind != PickleValue::Kind::List)) {
    return false;
  }
  out->clear();
  for (const auto& item : v->seq_val) {
    if (!item || item->kind != PickleValue::Kind::Int) return false;
    out->push_back(item->int_val);
  }
  return true;
}

struct TensorRecord {
  std::string name;
  std::string storage_key;
  rt::DType dtype = rt::DType::F32;
  bool is_f64 = false;
  int64_t storage_offset = 0;
  std::vector<int64_t> shape;
  std::vector<int64_t> elem_strides;
  bool requires_grad = false;
};

bool ParseRebuildTensor(const std::string& name, const PickleValue* val, TensorRecord* rec) {
  if (!val || val->kind != PickleValue::Kind::Reduce) return false;
  if (!val->func || val->func->kind != PickleValue::Kind::Global) return false;
  if (val->func->name != "_rebuild_tensor_v2" && val->func->name != "_rebuild_tensor") {
    return false;
  }
  if (!val->args || val->args->kind != PickleValue::Kind::Tuple || val->args->seq_val.size() < 4) {
    return false;
  }

  const auto& args = val->args->seq_val;
  // args[0]: PersId(Tuple('storage', Global('torch', '<Type>Storage'), key, location, numel))
  if (!args[0] || args[0]->kind != PickleValue::Kind::PersId || !args[0]->args ||
      args[0]->args->kind != PickleValue::Kind::Tuple || args[0]->args->seq_val.size() < 3) {
    return false;
  }
  const auto& pid = args[0]->args->seq_val;
  if (!pid[1] || pid[1]->kind != PickleValue::Kind::Global) return false;
  if (!ParseStorageDType(pid[1]->name, &rec->dtype, &rec->is_f64)) return false;

  if (!pid[2] || pid[2]->kind != PickleValue::Kind::String) return false;
  rec->storage_key = pid[2]->str_val;

  if (!args[1] || args[1]->kind != PickleValue::Kind::Int) return false;
  rec->storage_offset = args[1]->int_val;

  if (!ExtractIntSeq(args[2].get(), &rec->shape)) return false;
  if (!ExtractIntSeq(args[3].get(), &rec->elem_strides)) return false;

  if (args.size() >= 5 && args[4] && args[4]->kind == PickleValue::Kind::Bool) {
    rec->requires_grad = args[4]->bool_val;
  }
  rec->name = name;
  return true;
}

void CollectTensorsFromDict(const PickleValue* dict, std::vector<TensorRecord>* out) {
  if (!dict || dict->kind != PickleValue::Kind::Dict) return;
  for (const auto& kv : dict->dict_val) {
    if (!kv.first || kv.first->kind != PickleValue::Kind::String || !kv.second) continue;
    TensorRecord rec;
    if (ParseRebuildTensor(kv.first->str_val, kv.second.get(), &rec)) {
      out->push_back(std::move(rec));
    }
  }
}

rt::Tensor UpcastToF32(const rt::Tensor& src) {
  std::vector<int64_t> dims(src.shape, src.shape + src.ndim);
  rt::Tensor dst = rt::Tensor::CreateHost(rt::DType::F32, dims, src.role, src.name);
  dst.requires_grad = src.requires_grad;
  const int64_t d0 = src.ndim >= 1 ? src.shape[0] : 1;
  const int64_t d1 = src.ndim >= 2 ? src.shape[1] : 1;
  const int64_t d2 = src.ndim >= 3 ? src.shape[2] : 1;
  const int64_t d3 = src.ndim >= 4 ? src.shape[3] : 1;
  for (int64_t i0 = 0; i0 < d0; ++i0) {
    for (int64_t i1 = 0; i1 < d1; ++i1) {
      for (int64_t i2 = 0; i2 < d2; ++i2) {
        for (int64_t i3 = 0; i3 < d3; ++i3) {
          dst.WriteF32At(src.ReadF32At(i0, i1, i2, i3), i0, i1, i2, i3);
        }
      }
    }
  }
  return dst;
}

}  // namespace

bool PthCheckpoint::Load(const std::string& path, const PthLoadOptions& opts, std::string* err) {
  tensors_.clear();
  meta_ = RvcCheckpointMeta{};

  ZipReader zip;
  if (!zip.Open(path, err)) return false;

  // Locate `<prefix>/data.pkl`
  std::string pkl_entry;
  std::string prefix;
  for (const auto& e : zip.entries()) {
    if (e.name == "data.pkl" ||
        (e.name.size() > 9 && e.name.compare(e.name.size() - 9, 9, "/data.pkl") == 0)) {
      pkl_entry = e.name;
      prefix = e.name.substr(0, e.name.size() - 8);  // keeps trailing '/' if present
      break;
    }
  }
  if (pkl_entry.empty()) {
    if (err) *err = "no data.pkl found inside checkpoint: " + path;
    return false;
  }

  std::vector<uint8_t> pkl_bytes;
  if (!zip.ReadEntry(pkl_entry, &pkl_bytes, err)) return false;

  PickleVM vm;
  PickleValPtr root;
  if (!vm.Parse(pkl_bytes.data(), pkl_bytes.size(), &root, err)) return false;
  if (!root || root->kind != PickleValue::Kind::Dict) {
    if (err) *err = "checkpoint root is not a dictionary";
    return false;
  }

  // Extract optional RVC metadata if present at top level.
  if (const auto* sr = root->DictGet("sr")) {
    if (sr->kind == PickleValue::Kind::Int) {
      meta_.sample_rate = static_cast<int32_t>(sr->int_val);
    } else if (sr->kind == PickleValue::Kind::String) {
      if (sr->str_val == "32k") meta_.sample_rate = 32000;
      else if (sr->str_val == "40k") meta_.sample_rate = 40000;
      else if (sr->str_val == "48k") meta_.sample_rate = 48000;
    }
  }
  if (const auto* f0 = root->DictGet("f0")) {
    if (f0->kind == PickleValue::Kind::Int) meta_.use_f0 = static_cast<int32_t>(f0->int_val);
    else if (f0->kind == PickleValue::Kind::Bool) meta_.use_f0 = f0->bool_val ? 1 : 0;
  }
  if (const auto* ver = root->DictGet("version")) {
    if (ver->kind == PickleValue::Kind::String) {
      if (ver->str_val == "v1") meta_.version = 1;
      else if (ver->str_val == "v2") meta_.version = 2;
    }
  }
  if (const auto* cfg = root->DictGet("config")) {
    if (cfg->kind == PickleValue::Kind::List || cfg->kind == PickleValue::Kind::Tuple) {
      meta_.has_config = true;
      for (const auto& item : cfg->seq_val) {
        if (item && item->kind == PickleValue::Kind::Int) {
          meta_.config_ints.push_back(item->int_val);
        }
      }
      // Standard RVC config ends with sample rate (e.g., 40000 / 48000 / 32000).
      if (meta_.sample_rate == 0 && !meta_.config_ints.empty()) {
        const int64_t last = meta_.config_ints.back();
        if (last == 32000 || last == 40000 || last == 48000) {
          meta_.sample_rate = static_cast<int32_t>(last);
        }
      }
    }
  }

  // Locate tensor dictionary: nested under "weight" / "model" / "state_dict", or root itself.
  std::vector<TensorRecord> records;
  const PickleValue* weight_dict = root->DictGet("weight");
  if (!weight_dict) weight_dict = root->DictGet("model");
  if (!weight_dict) weight_dict = root->DictGet("state_dict");
  if (weight_dict && weight_dict->kind == PickleValue::Kind::Dict) {
    CollectTensorsFromDict(weight_dict, &records);
  }
  if (records.empty()) {
    CollectTensorsFromDict(root.get(), &records);
  }
  if (records.empty()) {
    if (err) *err = "no tensors found in checkpoint: " + path;
    return false;
  }

  // Cache loaded storages by zip entry key so views share memory.
  std::unordered_map<std::string, std::shared_ptr<rt::Storage>> storage_cache;

  for (const auto& rec : records) {
    const std::string entry_name = prefix + "data/" + rec.storage_key;
    auto it = storage_cache.find(entry_name);
    std::shared_ptr<rt::Storage> storage;
    if (it == storage_cache.end()) {
      std::vector<uint8_t> raw;
      if (!zip.ReadEntry(entry_name, &raw, err)) return false;

      if (rec.is_f64) {
        const size_t count = raw.size() / sizeof(double);
        storage = rt::Storage::AllocateHost(count * sizeof(float));
        float* dst = static_cast<float*>(storage->data);
        const double* src = reinterpret_cast<const double*>(raw.data());
        for (size_t i = 0; i < count; ++i) dst[i] = static_cast<float>(src[i]);
      } else {
        storage = rt::Storage::AllocateHost(raw.size());
        if (!raw.empty()) std::memcpy(storage->data, raw.data(), raw.size());
      }
      storage_cache[entry_name] = storage;
    } else {
      storage = it->second;
    }

    rt::Tensor t;
    t.dtype = rec.dtype;
    t.role = rt::TensorRole::Param;
    t.name = rec.name;
    t.requires_grad = rec.requires_grad;
    t.storage = storage;

    const size_t elem_sz = rt::DTypeSize(t.dtype);
    t.byte_offset = static_cast<size_t>(rec.storage_offset) * elem_sz;

    if (rec.shape.empty()) {
      // Scalar tensor (0-D in PyTorch -> 1-D of shape [1] in rt)
      t.ndim = 1;
      t.shape[0] = 1;
      t.stride[0] = static_cast<int64_t>(elem_sz);
    } else {
      t.ndim = static_cast<uint8_t>(std::min<size_t>(rec.shape.size(), rt::kMaxDims));
      for (uint8_t d = 0; d < t.ndim; ++d) {
        t.shape[d] = rec.shape[d];
        t.stride[d] = rec.elem_strides[d] * static_cast<int64_t>(elem_sz);
      }
    }

    if (opts.cast_float_to_f32 &&
        (t.dtype == rt::DType::F16 || t.dtype == rt::DType::BF16)) {
      t = UpcastToF32(t);
    }
    tensors_[rec.name] = std::move(t);
  }

  if (opts.fuse_weight_norm) {
    FuseWeightNorm(/*remove_originals=*/true);
  }
  return true;
}

size_t PthCheckpoint::FuseWeightNorm(bool remove_originals) {
  struct PairSpec {
    std::string prefix;
    std::string key_g;
    std::string key_v;
  };
  std::vector<PairSpec> pairs;
  const std::string legacy_g = ".weight_g";
  const std::string param_g = ".parametrizations.weight.original0";

  for (const auto& kv : tensors_) {
    const std::string& k = kv.first;
    if (k.size() > legacy_g.size() &&
        k.compare(k.size() - legacy_g.size(), legacy_g.size(), legacy_g) == 0) {
      std::string prefix = k.substr(0, k.size() - legacy_g.size());
      std::string kv_name = prefix + ".weight_v";
      if (tensors_.count(kv_name)) {
        pairs.push_back({std::move(prefix), k, std::move(kv_name)});
      }
    } else if (k.size() > param_g.size() &&
               k.compare(k.size() - param_g.size(), param_g.size(), param_g) == 0) {
      std::string prefix = k.substr(0, k.size() - param_g.size());
      std::string kv_name = prefix + ".parametrizations.weight.original1";
      if (tensors_.count(kv_name)) {
        pairs.push_back({std::move(prefix), k, std::move(kv_name)});
      }
    }
  }

  size_t fused = 0;
  for (const auto& spec : pairs) {
    const rt::Tensor& g = tensors_.at(spec.key_g);
    const rt::Tensor& v = tensors_.at(spec.key_v);
    if (g.ndim != v.ndim || v.ndim == 0) continue;

    // Identify which dimensions of `g` are preserved (shape > 1) vs reduced (shape == 1).
    // Handles both standard dim=0 (g=[Cout,1,1]) and HuBERT pos_conv dim=2 (g=[1,1,K]).
    std::vector<int64_t> v_dims(v.shape, v.shape + v.ndim);
    rt::Tensor w = rt::Tensor::CreateHost(rt::DType::F32, v_dims, rt::TensorRole::Param,
                                          spec.prefix + ".weight");

    int64_t g_dims[4] = {1, 1, 1, 1};
    int64_t v_d[4] = {1, 1, 1, 1};
    for (int d = 0; d < v.ndim; ++d) {
      g_dims[d] = g.shape[d];
      v_d[d] = v.shape[d];
    }

    // Iterate over every slice defined by g's non-unit dimensions.
    for (int64_t g0 = 0; g0 < g_dims[0]; ++g0) {
      for (int64_t g1 = 0; g1 < g_dims[1]; ++g1) {
        for (int64_t g2 = 0; g2 < g_dims[2]; ++g2) {
          for (int64_t g3 = 0; g3 < g_dims[3]; ++g3) {
            const int64_t s0 = g_dims[0] > 1 ? g0 : 0, e0 = g_dims[0] > 1 ? g0 + 1 : v_d[0];
            const int64_t s1 = g_dims[1] > 1 ? g1 : 0, e1 = g_dims[1] > 1 ? g1 + 1 : v_d[1];
            const int64_t s2 = g_dims[2] > 1 ? g2 : 0, e2 = g_dims[2] > 1 ? g2 + 1 : v_d[2];
            const int64_t s3 = g_dims[3] > 1 ? g3 : 0, e3 = g_dims[3] > 1 ? g3 + 1 : v_d[3];

            double norm_sq = 0.0;
            for (int64_t i0 = s0; i0 < e0; ++i0)
              for (int64_t i1 = s1; i1 < e1; ++i1)
                for (int64_t i2 = s2; i2 < e2; ++i2)
                  for (int64_t i3 = s3; i3 < e3; ++i3) {
                    const double val = v.ReadF32At(i0, i1, i2, i3);
                    norm_sq += val * val;
                  }

            const double g_val = g.ReadF32At(g0, g1, g2, g3);
            const double scale = g_val / std::sqrt(norm_sq + 1e-12);

            for (int64_t i0 = s0; i0 < e0; ++i0)
              for (int64_t i1 = s1; i1 < e1; ++i1)
                for (int64_t i2 = s2; i2 < e2; ++i2)
                  for (int64_t i3 = s3; i3 < e3; ++i3) {
                    const double val = v.ReadF32At(i0, i1, i2, i3) * scale;
                    w.WriteF32At(static_cast<float>(val), i0, i1, i2, i3);
                  }
          }
        }
      }
    }

    tensors_[spec.prefix + ".weight"] = std::move(w);
    if (remove_originals) {
      tensors_.erase(spec.key_g);
      tensors_.erase(spec.key_v);
    }
    ++fused;
  }
  return fused;
}

bool PthCheckpoint::ValidateRvcConfig(int32_t version, int32_t sample_rate, int32_t use_f0,
                                      std::string* err) const {
  if (version != 1 && version != 2) {
    if (err) *err = "invalid RVC version (expected 1 or 2)";
    return false;
  }
  if (sample_rate != 32000 && sample_rate != 40000 && sample_rate != 48000) {
    if (err) *err = "unsupported sample rate (expected 32000, 40000, or 48000)";
    return false;
  }

  // Validate content embedding dimension against version (v1=256, v2=768).
  if (const auto* emb_phone = Find("enc_p.emb_phone.weight")) {
    const int64_t expected_dim = (version == 2) ? 768 : 256;
    if (emb_phone->ndim == 2 && emb_phone->shape[1] != expected_dim) {
      if (err) {
        *err = "checkpoint enc_p.emb_phone.weight dim=" + std::to_string(emb_phone->shape[1]) +
               " does not match configured version v" + std::to_string(version);
      }
      return false;
    }
  }

  // Validate f0 presence against enc_p.emb_pitch.weight.
  const bool has_pitch_emb = (Find("enc_p.emb_pitch.weight") != nullptr);
  if (use_f0 != 0 && !has_pitch_emb) {
    if (err) *err = "use_f0=1 requested but checkpoint has no enc_p.emb_pitch.weight";
    return false;
  }
  if (use_f0 == 0 && has_pitch_emb) {
    if (err) *err = "use_f0=0 requested but checkpoint is an f0 model (has enc_p.emb_pitch.weight)";
    return false;
  }

  // Validate sample_rate against checkpoint metadata if present.
  if (meta_.sample_rate != 0 && meta_.sample_rate != sample_rate) {
    if (err) {
      *err = "configured sample_rate=" + std::to_string(sample_rate) +
             " disagrees with checkpoint metadata sr=" + std::to_string(meta_.sample_rate);
    }
    return false;
  }
  return true;
}

const rt::Tensor* PthCheckpoint::Find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

rt::Tensor* PthCheckpoint::Find(const std::string& name) {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

}  // namespace rvc::io
