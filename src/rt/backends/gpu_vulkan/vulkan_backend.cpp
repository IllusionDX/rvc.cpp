#include "rt/backends/gpu_vulkan/vulkan_backend.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"

#include "avgpool2d_spv.h"
#include "batchnorm2d_spv.h"
#include "binary_spv.h"
#include "concat_spv.h"
#include "conv1d_spv.h"
#include "conv2d_spv.h"
#include "conv_transpose1d_spv.h"
#include "conv_transpose2d_spv.h"
#include "flip_spv.h"
#include "glu_spv.h"
#include "groupnorm_spv.h"
#include "layernorm_spv.h"
#include "linear_spv.h"
#include "matmul_spv.h"
#include "maxpool2d_spv.h"
#include "pad_spv.h"
#include "reduce_spv.h"
#include "softmax_spv.h"
#include "unary_spv.h"
#include "upsample1d_spv.h"

namespace rvc::rt {

namespace {

bool IsContigF32(const Tensor& t) {
  return t.dtype == DType::F32 && t.is_contiguous();
}

void CopyToContiguousF32(const Tensor& src, std::vector<float>* dst) {
  const int64_t total = src.numel();
  dst->resize(static_cast<size_t>(total));
  if (IsContigF32(src)) {
    std::memcpy(dst->data(), src.data_as<float>(), static_cast<size_t>(total) * sizeof(float));
    return;
  }
  const int64_t d0 = src.ndim >= 1 ? src.shape[0] : 1;
  const int64_t d1 = src.ndim >= 2 ? src.shape[1] : 1;
  const int64_t d2 = src.ndim >= 3 ? src.shape[2] : 1;
  const int64_t d3 = src.ndim >= 4 ? src.shape[3] : 1;
  size_t idx = 0;
  for (int64_t i0 = 0; i0 < d0; ++i0)
    for (int64_t i1 = 0; i1 < d1; ++i1)
      for (int64_t i2 = 0; i2 < d2; ++i2)
        for (int64_t i3 = 0; i3 < d3; ++i3)
          (*dst)[idx++] = src.ReadF32At(i0, i1, i2, i3);
}

struct GpuBuffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
};

struct BufSlice {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  VkDeviceSize range = 0;
};

struct ComputePipeline {
  VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint32_t num_bindings = 0;
};

uint32_t DivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

VkDeviceSize AlignUp(VkDeviceSize n, VkDeviceSize align) {
  if (align <= 1) return n;
  return (n + align - 1) & ~(align - 1);
}

const Tensor* TraceRoot(const Tensor* t) {
  while (t && IsViewOp(t->op) && !t->inputs.empty()) {
    t = t->inputs[0];
  }
  return t;
}

int UnaryOpId(OpType op) {
  switch (op) {
    case OpType::ReLU: return 0;
    case OpType::LeakyReLU: return 1;
    case OpType::GELU: return 2;
    case OpType::Sigmoid: return 3;
    case OpType::Tanh: return 4;
    case OpType::Scale: return 5;
    case OpType::Exp: return 6;
    case OpType::Log: return 7;
    case OpType::Clamp: return 8;
    case OpType::SiLU: return 9;
    default: return -1;
  }
}

int BinaryOpId(OpType op) {
  switch (op) {
    case OpType::Add: return 0;
    case OpType::Sub: return 1;
    case OpType::Mul: return 2;
    case OpType::Div: return 3;
    default: return -1;
  }
}

// Checks if `a op b` fits the fast binary shader (same shape, or [N,C,L] op [N,C,1]).
bool MatchBinaryBroadcast(const Tensor& a, const Tensor& b, int32_t* b_div, int32_t* b_mod) {
  if (!IsContigF32(a) || !IsContigF32(b)) return false;
  if (a.ndim == b.ndim) {
    bool same = true;
    for (int d = 0; d < a.ndim; ++d) {
      if (a.shape[d] != b.shape[d]) {
        same = false;
        break;
      }
    }
    if (same) {
      *b_div = 1;
      *b_mod = 0;
      return true;
    }
    // [N, C, L] op [N, C, 1]
    if (a.ndim == 3 && a.shape[0] == b.shape[0] && a.shape[1] == b.shape[1] && b.shape[2] == 1) {
      *b_div = static_cast<int32_t>(a.shape[2]);
      *b_mod = 0;
      return true;
    }
  }
  return false;
}

// Portability drivers (MoltenVK, KosmicKrisp): the loader hides them unless the instance declares the
// enumeration extension and its flag. No-op on regular drivers that lack the extension.
void EnablePortabilityEnumeration(VkInstanceCreateInfo* ici) {
  uint32_t ext_count = 0;
  if (vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr) != VK_SUCCESS) return;
  std::vector<VkExtensionProperties> exts(ext_count);
  if (vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, exts.data()) != VK_SUCCESS) return;
  for (const VkExtensionProperties& e : exts) {
    if (std::strcmp(e.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
      static const char* const kExt = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
      ici->enabledExtensionCount = 1;
      ici->ppEnabledExtensionNames = &kExt;
      ici->flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
      return;
    }
  }
}

}  // namespace

struct VulkanBackend::Impl {
  bool ready = false;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;
  VkDeviceSize min_ssbo_align = 256;

  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkDescriptorPool desc_pool = VK_NULL_HANDLE;

  ComputePipeline pipe_linear;
  ComputePipeline pipe_matmul;
  ComputePipeline pipe_conv1d;
  ComputePipeline pipe_conv_t1d;
  ComputePipeline pipe_conv2d;
  ComputePipeline pipe_conv_t2d;
  ComputePipeline pipe_unary;
  ComputePipeline pipe_binary;
  ComputePipeline pipe_bn2d;
  ComputePipeline pipe_glu;
  ComputePipeline pipe_reduce;
  ComputePipeline pipe_maxpool2d;
  ComputePipeline pipe_concat;
  ComputePipeline pipe_pad;
  ComputePipeline pipe_flip;
  ComputePipeline pipe_upsample1d;
  ComputePipeline pipe_softmax;
  ComputePipeline pipe_layernorm;
  ComputePipeline pipe_groupnorm;
  ComputePipeline pipe_avgpool2d;

  // Persistent GPU/Host buffers
  GpuBuffer dev_arena;     // Mirrors ActivationArena 1:1 in DEVICE_LOCAL VRAM
  GpuBuffer upload_stage;  // Host-visible ring for batched uploads into VRAM
  GpuBuffer readback_stage;  // HOST_CACHED ring for batched readbacks to host RAM
  GpuBuffer dev_scratch;   // DEVICE_LOCAL scratch for non-arena leaf inputs
  GpuBuffer param_stage;   // Host-visible staging for one-time param uploads
  GpuBuffer dummy_buf;     // 16-byte dummy buffer for null optional bias

  // Device-local VRAM cache for persistent model weights (TensorRole::Param)
  std::unordered_map<const Storage*, GpuBuffer> param_cache;

  // Batch state during ExecuteGraph
  bool batch_active = false;
  uint32_t batch_ops = 0;
  VkDeviceSize upload_cursor = 0;
  VkDeviceSize scratch_cursor = 0;
  // Per-op staging state (see TryRecordGpuOp / RequestStagingGrowth).
  bool op_scratch_staged = false;
  VkDeviceSize grow_upload = 0;
  VkDeviceSize grow_scratch = 0;
  VkDeviceSize readback_cursor = 0;
  struct PendingReadback {
    Tensor* tensor;
    VkDeviceSize rb_offset;
    VkDeviceSize nbytes;
  };
  std::vector<PendingReadback> pending_readbacks;

  std::unique_ptr<Backend> fallback;

  Impl() {
    if (CpuAvx2Backend::IsAvailable()) {
      fallback = std::make_unique<CpuAvx2Backend>();
    } else if (CpuNeonBackend::IsAvailable()) {
      fallback = std::make_unique<CpuNeonBackend>();
    } else {
      fallback = std::make_unique<CpuRefBackend>();
    }
    ready = Init();
  }

  ~Impl() { Shutdown(); }

  uint32_t FindMemoryType(uint32_t type_filter, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
      if ((type_filter & (1u << i)) &&
          (mem_props.memoryTypes[i].propertyFlags & props) == props) {
        return i;
      }
    }
    return UINT32_MAX;
  }

  bool CreateBuffer(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                    bool map, GpuBuffer* out) {
    if (sz < 256) sz = 256;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = sz;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bi, nullptr, &out->buffer) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, out->buffer, &req);
    uint32_t mem_type = FindMemoryType(req.memoryTypeBits, props);
    if (mem_type == UINT32_MAX) return false;

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_type;
    if (vkAllocateMemory(device, &ai, nullptr, &out->memory) != VK_SUCCESS) return false;
    if (vkBindBufferMemory(device, out->buffer, out->memory, 0) != VK_SUCCESS) return false;

    out->size = sz;
    if (map) {
      if (vkMapMemory(device, out->memory, 0, sz, 0, &out->mapped) != VK_SUCCESS) return false;
    }
    return true;
  }

  void DestroyBuffer(GpuBuffer& b) {
    if (!device) return;
    if (b.mapped && b.memory) {
      vkUnmapMemory(device, b.memory);
      b.mapped = nullptr;
    }
    if (b.buffer) {
      vkDestroyBuffer(device, b.buffer, nullptr);
      b.buffer = VK_NULL_HANDLE;
    }
    if (b.memory) {
      vkFreeMemory(device, b.memory, nullptr);
      b.memory = VK_NULL_HANDLE;
    }
    b.size = 0;
  }

  bool EnsureHostBuffer(GpuBuffer& buf, VkDeviceSize needed, bool prefer_cached) {
    if (buf.buffer != VK_NULL_HANDLE && buf.size >= needed) return true;
    DestroyBuffer(buf);
    const VkDeviceSize alloc_sz = std::max<VkDeviceSize>(needed, 16 * 1024 * 1024);
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (prefer_cached) {
      if (CreateBuffer(alloc_sz, usage,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                       true, &buf)) {
        return true;
      }
      DestroyBuffer(buf);
    }
    return CreateBuffer(alloc_sz, usage,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        true, &buf);
  }

  bool EnsureDeviceBuffer(GpuBuffer& buf, VkDeviceSize needed) {
    if (buf.buffer != VK_NULL_HANDLE && buf.size >= needed) return true;
    DestroyBuffer(buf);
    const VkDeviceSize alloc_sz = std::max<VkDeviceSize>(needed, 16 * 1024 * 1024);
    return CreateBuffer(
        alloc_sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, &buf);
  }

  bool BeginBatch() {
    if (batch_active) return true;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cmd, 0);
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return false;
    batch_active = true;
    batch_ops = 0;
    upload_cursor = 0;
    scratch_cursor = 0;
    readback_cursor = 0;
    pending_readbacks.clear();
    return true;
  }

  bool FlushBatch() {
    if (!batch_active) return true;
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
      batch_active = false;
      return false;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkResetFences(device, 1, &fence);
    const bool ok = (vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS) &&
                    (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

    if (ok) {
      for (const auto& rb : pending_readbacks) {
        std::memcpy(rb.tensor->raw_ptr(),
                    static_cast<const uint8_t*>(readback_stage.mapped) + rb.rb_offset,
                    static_cast<size_t>(rb.nbytes));
      }
    }
    vkResetDescriptorPool(device, desc_pool, 0);
    batch_active = false;
    batch_ops = 0;
    upload_cursor = 0;
    scratch_cursor = 0;
    readback_cursor = 0;
    pending_readbacks.clear();
    return ok;
  }

  void CmdBarrier(VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                  VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }

  // Ensures a persistent Param tensor is cached in DEVICE_LOCAL VRAM (flushes active batch if upload needed).
  bool EnsureParamCached(const Tensor& t, BufSlice* out_slice) {
    if (t.role != TensorRole::Param || !t.storage || t.byte_offset != 0 || !IsContigF32(t)) {
      return false;
    }
    const VkDeviceSize nbytes = static_cast<VkDeviceSize>(t.nbytes());
    auto it = param_cache.find(t.storage.get());
    if (it != param_cache.end()) {
      *out_slice = {it->second.buffer, 0, nbytes};
      return true;
    }

    // Must not nest command buffer recording
    if (batch_active && !FlushBatch()) return false;

    GpuBuffer dev_buf;
    if (!EnsureHostBuffer(param_stage, nbytes, false) ||
        !CreateBuffer(nbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, &dev_buf)) {
      DestroyBuffer(dev_buf);
      return false;
    }
    std::memcpy(param_stage.mapped, t.data_as<float>(), static_cast<size_t>(nbytes));

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{0, 0, nbytes};
    vkCmdCopyBuffer(cmd, param_stage.buffer, dev_buf.buffer, 1, &region);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkResetFences(device, 1, &fence);
    if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS ||
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
      DestroyBuffer(dev_buf);
      return false;
    }
    param_cache[t.storage.get()] = dev_buf;
    *out_slice = {dev_buf.buffer, 0, nbytes};
    return true;
  }

  // Resolves any input tensor to a DEVICE_LOCAL BufSlice for use in the current batch.
  bool PrepareBatchInput(const Tensor& t, const Storage* arena_storage,
                         std::unordered_set<const Tensor*>& gpu_valid, BufSlice* out_slice) {
    const VkDeviceSize nbytes = static_cast<VkDeviceSize>(t.nbytes());
    if (EnsureParamCached(t, out_slice)) return true;

    // 1. Already resident in dev_arena?
    const bool in_arena = (arena_storage != nullptr && t.storage.get() == arena_storage);
    const bool aligned = ((t.byte_offset % min_ssbo_align) == 0);
    const Tensor* root = TraceRoot(&t);
    if (in_arena && IsContigF32(t) && aligned &&
        (gpu_valid.count(&t) || (root && gpu_valid.count(root)))) {
      *out_slice = {dev_arena.buffer, t.byte_offset, nbytes};
      return true;
    }

    // 2. Needs upload from host -> VRAM
    const VkDeviceSize aligned_sz = AlignUp(nbytes, min_ssbo_align);
    if (upload_cursor + aligned_sz > upload_stage.size) {
      // Flushing would reset scratch_cursor and let this upload overwrite inputs the
      // current op already staged in dev_scratch: ask the caller to grow + retry.
      if (op_scratch_staged) return RequestStagingGrowth(aligned_sz);
      if (!FlushBatch()) return false;
      if (!EnsureHostBuffer(upload_stage, aligned_sz, false)) return false;
    }
    if (!BeginBatch()) return false;

    uint8_t* dst_map = static_cast<uint8_t*>(upload_stage.mapped) + upload_cursor;
    if (IsContigF32(t)) {
      std::memcpy(dst_map, t.data_as<float>(), static_cast<size_t>(nbytes));
    } else {
      std::vector<float> tmp;
      CopyToContiguousF32(t, &tmp);
      std::memcpy(dst_map, tmp.data(), static_cast<size_t>(nbytes));
    }

    if (in_arena && IsContigF32(t) && aligned) {
      VkBufferCopy r{upload_cursor, t.byte_offset, nbytes};
      vkCmdCopyBuffer(cmd, upload_stage.buffer, dev_arena.buffer, 1, &r);
      CmdBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      upload_cursor += aligned_sz;
      gpu_valid.insert(&t);
      *out_slice = {dev_arena.buffer, t.byte_offset, nbytes};
      return true;
    }

    // Non-arena leaf or unaligned view -> upload into dev_scratch ring
    if (scratch_cursor + aligned_sz > dev_scratch.size) {
      // Reallocating dev_scratch would invalidate slices this op already recorded.
      if (op_scratch_staged) return RequestStagingGrowth(aligned_sz);
      if (!FlushBatch()) return false;
      if (!EnsureDeviceBuffer(dev_scratch, aligned_sz)) return false;
      if (!BeginBatch()) return false;
      // Re-copy into upload_stage at cursor 0 after flush
      dst_map = static_cast<uint8_t*>(upload_stage.mapped);
      if (IsContigF32(t)) {
        std::memcpy(dst_map, t.data_as<float>(), static_cast<size_t>(nbytes));
      } else {
        std::vector<float> tmp;
        CopyToContiguousF32(t, &tmp);
        std::memcpy(dst_map, tmp.data(), static_cast<size_t>(nbytes));
      }
    }
    VkBufferCopy r{upload_cursor, scratch_cursor, nbytes};
    vkCmdCopyBuffer(cmd, upload_stage.buffer, dev_scratch.buffer, 1, &r);
    CmdBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    *out_slice = {dev_scratch.buffer, scratch_cursor, nbytes};
    upload_cursor += aligned_sz;
    scratch_cursor += aligned_sz;
    op_scratch_staged = true;
    return true;
  }

  // Records how much staging the current op needs so TryRecordGpuOp can flush,
  // grow both staging buffers and retry the op from a clean batch. Returns false.
  bool RequestStagingGrowth(VkDeviceSize aligned_sz) {
    grow_upload = std::max(grow_upload, upload_cursor + aligned_sz);
    grow_scratch = std::max(grow_scratch, scratch_cursor + aligned_sz);
    return false;
  }

  bool TryRecordGpuOp(Tensor& out, const Storage* arena_storage,
                      std::unordered_set<const Tensor*>& gpu_valid) {
    op_scratch_staged = false;
    grow_upload = grow_scratch = 0;
    if (TryRecordGpuOpImpl(out, arena_storage, gpu_valid)) return true;
    if (grow_upload == 0 && grow_scratch == 0) return false;
    // Partially recorded work (uploads/dispatches) is harmless: flush it, grow the
    // staging buffers so the whole op fits, and record the op again.
    const VkDeviceSize want_upload = grow_upload, want_scratch = grow_scratch;
    if (!FlushBatch()) return false;
    if (!EnsureHostBuffer(upload_stage, want_upload, false) ||
        !EnsureDeviceBuffer(dev_scratch, want_scratch)) {
      return false;
    }
    op_scratch_staged = false;
    grow_upload = grow_scratch = 0;
    return TryRecordGpuOpImpl(out, arena_storage, gpu_valid);
  }

  bool RecordDispatch(const ComputePipeline& pipe, const BufSlice* slices, const void* push_data,
                      uint32_t push_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (batch_ops >= 1000) {
      if (!FlushBatch()) return false;
    }
    if (!BeginBatch()) return false;

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &pipe.ds_layout;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(device, &dsai, &ds) != VK_SUCCESS) return false;

    VkDescriptorBufferInfo infos[6];
    VkWriteDescriptorSet writes[6];
    for (uint32_t i = 0; i < pipe.num_bindings; ++i) {
      infos[i] = {slices[i].buffer, slices[i].offset, slices[i].range};
      writes[i] = {};
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, pipe.num_bindings, writes, 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0,
                            nullptr);
    if (push_bytes > 0) {
      vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(cmd, gx, gy, gz);
    // Ensure subsequent compute ops see writes from this dispatch
    CmdBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    ++batch_ops;
    return true;
  }

  bool ScheduleReadback(Tensor* t) {
    const VkDeviceSize nbytes = static_cast<VkDeviceSize>(t->nbytes());
    const VkDeviceSize aligned_sz = AlignUp(nbytes, 256);
    if (readback_cursor + aligned_sz > readback_stage.size) {
      if (!FlushBatch()) return false;
      if (!EnsureHostBuffer(readback_stage, aligned_sz, /*prefer_cached=*/true)) return false;
      if (!BeginBatch()) return false;
    }
    if (!BeginBatch()) return false;
    CmdBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy r{t->byte_offset, readback_cursor, nbytes};
    vkCmdCopyBuffer(cmd, dev_arena.buffer, readback_stage.buffer, 1, &r);
    pending_readbacks.push_back({t, readback_cursor, nbytes});
    readback_cursor += aligned_sz;
    return true;
  }

  bool CreatePipeline(const uint32_t* spv, size_t spv_bytes, uint32_t num_bindings,
                      uint32_t push_bytes, ComputePipeline* out) {
    out->num_bindings = num_bindings;
    std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
    for (uint32_t i = 0; i < num_bindings; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = num_bindings;
    dsl.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &dsl, nullptr, &out->ds_layout) != VK_SUCCESS) {
      return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_bytes;

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &out->ds_layout;
    pli.pushConstantRangeCount = push_bytes > 0 ? 1 : 0;
    pli.pPushConstantRanges = push_bytes > 0 ? &pcr : nullptr;
    if (vkCreatePipelineLayout(device, &pli, nullptr, &out->layout) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv_bytes;
    smi.pCode = spv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smi, nullptr, &mod) != VK_SUCCESS) return false;

    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = out->layout;
    VkResult res =
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &out->pipeline);
    vkDestroyShaderModule(device, mod, nullptr);
    return res == VK_SUCCESS;
  }

  void DestroyPipeline(ComputePipeline& p) {
    if (!device) return;
    if (p.pipeline) vkDestroyPipeline(device, p.pipeline, nullptr);
    if (p.layout) vkDestroyPipelineLayout(device, p.layout, nullptr);
    if (p.ds_layout) vkDestroyDescriptorSetLayout(device, p.ds_layout, nullptr);
    p = {};
  }

  bool Init() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "rvc.cpp";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    EnablePortabilityEnumeration(&ici);
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
    if (dev_count == 0) return false;
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

    int best_score = -1;
    for (VkPhysicalDevice d : devs) {
      uint32_t qcount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, nullptr);
      std::vector<VkQueueFamilyProperties> qprops(qcount);
      vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, qprops.data());

      int qf = -1;
      for (uint32_t i = 0; i < qcount; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
          qf = static_cast<int>(i);
          break;
        }
      }
      if (qf < 0) continue;

      VkPhysicalDeviceProperties dp{};
      vkGetPhysicalDeviceProperties(d, &dp);
      int score = (dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)     ? 100
                  : (dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 50
                                                                              : 10;
      if (score > best_score) {
        best_score = score;
        phys = d;
        queue_family = static_cast<uint32_t>(qf);
        min_ssbo_align = std::max<VkDeviceSize>(dp.limits.minStorageBufferOffsetAlignment, 16);
      }
    }
    if (phys == VK_NULL_HANDLE) return false;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(phys, &dci, nullptr, &device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(device, queue_family, 0, &queue);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family;
    if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) return false;

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device, &cbai, &cmd) != VK_SUCCESS) return false;

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) return false;

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8192};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2048;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) return false;

    if (!CreateBuffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      true, &dummy_buf) ||
        !EnsureHostBuffer(upload_stage, 16 * 1024 * 1024, false) ||
        !EnsureHostBuffer(readback_stage, 16 * 1024 * 1024, true) ||
        !EnsureDeviceBuffer(dev_scratch, 16 * 1024 * 1024)) {
      return false;
    }

    if (!CreatePipeline(vk_spv::kLinearSpv, vk_spv::kLinearSpv_size, 4, 4 * sizeof(int32_t),
                        &pipe_linear) ||
        !CreatePipeline(vk_spv::kMatmulSpv, vk_spv::kMatmulSpv_size, 3, 6 * sizeof(int32_t),
                        &pipe_matmul) ||
        !CreatePipeline(vk_spv::kConv1dSpv, vk_spv::kConv1dSpv_size, 4, 11 * sizeof(int32_t),
                        &pipe_conv1d) ||
        !CreatePipeline(vk_spv::kConvTranspose1dSpv, vk_spv::kConvTranspose1dSpv_size, 4,
                        11 * sizeof(int32_t), &pipe_conv_t1d) ||
        !CreatePipeline(vk_spv::kConv2dSpv, vk_spv::kConv2dSpv_size, 4, 17 * sizeof(int32_t),
                        &pipe_conv2d) ||
        !CreatePipeline(vk_spv::kConvTranspose2dSpv, vk_spv::kConvTranspose2dSpv_size, 4,
                        17 * sizeof(int32_t), &pipe_conv_t2d) ||
        !CreatePipeline(vk_spv::kUnarySpv, vk_spv::kUnarySpv_size, 2, 16, &pipe_unary) ||
        !CreatePipeline(vk_spv::kBinarySpv, vk_spv::kBinarySpv_size, 3, 4 * sizeof(int32_t),
                        &pipe_binary) ||
        !CreatePipeline(vk_spv::kBatchNorm2dSpv, vk_spv::kBatchNorm2dSpv_size, 6, 24, &pipe_bn2d) ||
        !CreatePipeline(vk_spv::kGluSpv, vk_spv::kGluSpv_size, 2, 40, &pipe_glu) ||
        !CreatePipeline(vk_spv::kReduceSpv, vk_spv::kReduceSpv_size, 2, 48, &pipe_reduce) ||
        !CreatePipeline(vk_spv::kMaxpool2dSpv, vk_spv::kMaxpool2dSpv_size, 2, 52, &pipe_maxpool2d) ||
        !CreatePipeline(vk_spv::kConcatSpv, vk_spv::kConcatSpv_size, 2, 60, &pipe_concat) ||
        !CreatePipeline(vk_spv::kPadSpv, vk_spv::kPadSpv_size, 2, 76, &pipe_pad) ||
        !CreatePipeline(vk_spv::kFlipSpv, vk_spv::kFlipSpv_size, 2, 44, &pipe_flip) ||
        !CreatePipeline(vk_spv::kUpsample1dSpv, vk_spv::kUpsample1dSpv_size, 2, 12, &pipe_upsample1d) ||
        !CreatePipeline(vk_spv::kSoftmaxSpv, vk_spv::kSoftmaxSpv_size, 2, 44, &pipe_softmax) ||
        !CreatePipeline(vk_spv::kLayerNormSpv, vk_spv::kLayerNormSpv_size, 4, 20, &pipe_layernorm) ||
        !CreatePipeline(vk_spv::kGroupNormSpv, vk_spv::kGroupNormSpv_size, 4, 44, &pipe_groupnorm) ||
        !CreatePipeline(vk_spv::kAvgpool2dSpv, vk_spv::kAvgpool2dSpv_size, 2, 52, &pipe_avgpool2d)) {
      return false;
    }

    return true;
  }

  void Shutdown() {
    if (device) {
      vkDeviceWaitIdle(device);
      for (auto& kv : param_cache) DestroyBuffer(kv.second);
      param_cache.clear();
      DestroyBuffer(dev_arena);
      DestroyBuffer(upload_stage);
      DestroyBuffer(readback_stage);
      DestroyBuffer(dev_scratch);
      DestroyBuffer(param_stage);
      DestroyBuffer(dummy_buf);
      DestroyPipeline(pipe_linear);
      DestroyPipeline(pipe_matmul);
      DestroyPipeline(pipe_conv1d);
      DestroyPipeline(pipe_conv_t1d);
      DestroyPipeline(pipe_conv2d);
      DestroyPipeline(pipe_conv_t2d);
      DestroyPipeline(pipe_unary);
      DestroyPipeline(pipe_binary);
      DestroyPipeline(pipe_bn2d);
      DestroyPipeline(pipe_glu);
      DestroyPipeline(pipe_reduce);
      DestroyPipeline(pipe_maxpool2d);
      DestroyPipeline(pipe_concat);
      DestroyPipeline(pipe_pad);
      DestroyPipeline(pipe_flip);
      DestroyPipeline(pipe_upsample1d);
      DestroyPipeline(pipe_softmax);
      DestroyPipeline(pipe_layernorm);
      DestroyPipeline(pipe_groupnorm);
      DestroyPipeline(pipe_avgpool2d);
      if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
      if (fence) vkDestroyFence(device, fence, nullptr);
      if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
      vkDestroyDevice(device, nullptr);
      device = VK_NULL_HANDLE;
    }
    if (instance) {
      vkDestroyInstance(instance, nullptr);
      instance = VK_NULL_HANDLE;
    }
  }

  // Attempts to record `out` onto the active GPU command buffer. Returns false if unsupported on GPU.
  bool TryRecordGpuOpImpl(Tensor& out, const Storage* arena_storage,
                          std::unordered_set<const Tensor*>& gpu_valid) {
    if (!IsContigF32(out) || out.storage.get() != arena_storage ||
        (out.byte_offset % min_ssbo_align) != 0) {
      return false;
    }
    const BufSlice out_slice{dev_arena.buffer, out.byte_offset, out.nbytes()};
    const BufSlice dummy_slice{dummy_buf.buffer, 0, 16};

    switch (out.op) {
      case OpType::Linear: {
        const Tensor& x = *out.inputs[0];
        const Tensor& w = *out.inputs[1];
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        BufSlice sx, sw, sb = dummy_slice;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx) ||
            !PrepareBatchInput(w, arena_storage, gpu_valid, &sw) ||
            (b && !PrepareBatchInput(*b, arena_storage, gpu_valid, &sb))) {
          return false;
        }
        const int32_t N = static_cast<int32_t>(w.shape[0]);
        const int32_t K = static_cast<int32_t>(w.shape[1]);
        const int32_t M = static_cast<int32_t>(x.numel() / K);
        int32_t pc[4] = {M, K, N, b ? 1 : 0};
        BufSlice bufs[4] = {sx, sw, sb, out_slice};
        return RecordDispatch(pipe_linear, bufs, pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(N), 16),
                              DivUp(static_cast<uint32_t>(M), 16), 1);
      }

      case OpType::MatMul: {
        const Tensor& a = *out.inputs[0];
        const Tensor& b = *out.inputs[1];
        const int32_t M = static_cast<int32_t>(a.shape[a.ndim - 2]);
        const int32_t K = static_cast<int32_t>(a.shape[a.ndim - 1]);
        const int32_t N = static_cast<int32_t>(b.shape[b.ndim - 1]);
        const int32_t b0 = out.ndim >= 3 ? static_cast<int32_t>(out.shape[0]) : 1;
        const int32_t b1 = out.ndim >= 4 ? static_cast<int32_t>(out.shape[1]) : 1;
        const int32_t total_batches = b0 * b1;
        const int64_t a_batches = a.numel() / (static_cast<int64_t>(M) * K);
        const int64_t b_batches = b.numel() / (static_cast<int64_t>(K) * N);
        if ((a_batches != 1 && a_batches != total_batches) ||
            (b_batches != 1 && b_batches != total_batches)) {
          return false;
        }
        BufSlice sa, sb;
        if (!PrepareBatchInput(a, arena_storage, gpu_valid, &sa) ||
            !PrepareBatchInput(b, arena_storage, gpu_valid, &sb)) {
          return false;
        }
        int32_t pc[6] = {M, K, N, (a_batches == 1) ? 0 : (M * K), (b_batches == 1) ? 0 : (K * N),
                         M * N};
        BufSlice bufs[3] = {sa, sb, out_slice};
        return RecordDispatch(pipe_matmul, bufs, pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(N), 16),
                              DivUp(static_cast<uint32_t>(M), 16),
                              static_cast<uint32_t>(total_batches));
      }

      case OpType::Conv1D:
      case OpType::ConvTranspose1D: {
        const bool transposed = (out.op == OpType::ConvTranspose1D);
        const Tensor& x = *out.inputs[0];
        const Tensor& w = *out.inputs[1];
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        BufSlice sx, sw, sb = dummy_slice;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx) ||
            !PrepareBatchInput(w, arena_storage, gpu_valid, &sw) ||
            (b && !PrepareBatchInput(*b, arena_storage, gpu_valid, &sb))) {
          return false;
        }
        const int32_t N = static_cast<int32_t>(x.shape[0]);
        const int32_t Cin = static_cast<int32_t>(x.shape[1]);
        const int32_t Lin = static_cast<int32_t>(x.shape[2]);
        const int32_t Cout = static_cast<int32_t>(out.shape[1]);
        const int32_t K = static_cast<int32_t>(w.shape[2]);
        const int32_t Lout = static_cast<int32_t>(out.shape[2]);
        int32_t pc[11] = {
            N, Cin, Lin, Cout, K, Lout, out.params.i[0], out.params.i[1],
            transposed ? out.params.i[3] : out.params.i[2],
            transposed ? out.params.i[4] : out.params.i[3], b ? 1 : 0,
        };
        BufSlice bufs[4] = {sx, sw, sb, out_slice};
        return RecordDispatch(transposed ? pipe_conv_t1d : pipe_conv1d, bufs, pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(Lout), 64),
                              DivUp(static_cast<uint32_t>(Cout), 4), static_cast<uint32_t>(N));
      }

      case OpType::Conv2D:
      case OpType::ConvTranspose2D: {
        const bool transposed = (out.op == OpType::ConvTranspose2D);
        const Tensor& x = *out.inputs[0];
        const Tensor& w = *out.inputs[1];
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        BufSlice sx, sw, sb = dummy_slice;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx) ||
            !PrepareBatchInput(w, arena_storage, gpu_valid, &sw) ||
            (b && !PrepareBatchInput(*b, arena_storage, gpu_valid, &sb))) {
          return false;
        }
        const int32_t N = static_cast<int32_t>(x.shape[0]);
        const int32_t Cin = static_cast<int32_t>(x.shape[1]);
        const int32_t Hin = static_cast<int32_t>(x.shape[2]);
        const int32_t Win = static_cast<int32_t>(x.shape[3]);
        const int32_t Cout = static_cast<int32_t>(out.shape[1]);
        const int32_t KH = static_cast<int32_t>(w.shape[2]);
        const int32_t KW = static_cast<int32_t>(w.shape[3]);
        const int32_t Hout = static_cast<int32_t>(out.shape[2]);
        const int32_t Wout = static_cast<int32_t>(out.shape[3]);
        int32_t pc[17] = {
            N, Cin, Hin, Win, Cout, KH, KW, Hout, Wout,
            out.params.i[0], out.params.i[1], out.params.i[2], out.params.i[3],
            transposed ? out.params.i[6] : out.params.i[4],
            transposed ? out.params.i[7] : out.params.i[5],
            transposed ? out.params.i[8] : out.params.i[6], b ? 1 : 0,
        };
        BufSlice bufs[4] = {sx, sw, sb, out_slice};
        return RecordDispatch(transposed ? pipe_conv_t2d : pipe_conv2d, bufs, pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(Wout), 16),
                              DivUp(static_cast<uint32_t>(Hout), 16),
                              static_cast<uint32_t>(N * Cout));
      }

      case OpType::BatchNorm2D: {
        const Tensor& x = *out.inputs[0];
        const Tensor* w = out.inputs[1];
        const Tensor* b = out.inputs[2];
        const Tensor& m = *out.inputs[3];
        const Tensor& v = *out.inputs[4];
        BufSlice sx, sw = dummy_slice, sb = dummy_slice, sm, sv;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx) ||
            (w && !PrepareBatchInput(*w, arena_storage, gpu_valid, &sw)) ||
            (b && !PrepareBatchInput(*b, arena_storage, gpu_valid, &sb)) ||
            !PrepareBatchInput(m, arena_storage, gpu_valid, &sm) ||
            !PrepareBatchInput(v, arena_storage, gpu_valid, &sv)) {
          return false;
        }
        struct BnPc {
          int32_t count;
          int32_t C;
          int32_t HW;
          float eps;
          int32_t has_w;
          int32_t has_b;
        } pc{static_cast<int32_t>(out.numel()), static_cast<int32_t>(x.shape[1]),
             static_cast<int32_t>(x.shape[2] * x.shape[3]), out.params.f[0], w ? 1 : 0, b ? 1 : 0};
        BufSlice bufs[6] = {sx, sw, sb, sm, sv, out_slice};
        return RecordDispatch(pipe_bn2d, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::ReLU:
      case OpType::LeakyReLU:
      case OpType::GELU:
      case OpType::SiLU:
      case OpType::Sigmoid:
      case OpType::Tanh:
      case OpType::Scale:
      case OpType::Exp:
      case OpType::Log:
      case OpType::Clamp: {
        const Tensor& x = *out.inputs[0];
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        struct UnaryPc {
          int32_t count;
          int32_t op_id;
          float p0;
          float p1;
        } pc{static_cast<int32_t>(out.numel()), UnaryOpId(out.op), out.params.f[0],
             out.params.f[1]};
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_unary, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::Add:
      case OpType::Sub:
      case OpType::Mul:
      case OpType::Div: {
        const Tensor& a = *out.inputs[0];
        const Tensor& b = *out.inputs[1];
        int32_t b_div = 1, b_mod = 0;
        if (!MatchBinaryBroadcast(a, b, &b_div, &b_mod)) return false;
        BufSlice sa, sb;
        if (!PrepareBatchInput(a, arena_storage, gpu_valid, &sa) ||
            !PrepareBatchInput(b, arena_storage, gpu_valid, &sb)) {
          return false;
        }
        int32_t pc[4] = {static_cast<int32_t>(out.numel()), BinaryOpId(out.op), b_div, b_mod};
        BufSlice bufs[3] = {sa, sb, out_slice};
        return RecordDispatch(pipe_binary, bufs, pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc[0]), 256), 1, 1);
      }

      case OpType::GLU: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        const int64_t axis = out.params.i[0];
        struct GluPc {
          int32_t count;
          int32_t axis;
          int32_t dims[4];
          int32_t strides[4];
        } pc{};
        pc.count = static_cast<int32_t>(out.numel());
        pc.axis = static_cast<int32_t>(axis);
        int64_t acc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          pc.dims[d] = static_cast<int32_t>(dim);
          pc.strides[d] = static_cast<int32_t>(acc);
          acc *= dim;
        }
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_glu, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::ReduceMax:
      case OpType::ReduceMean: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        const int64_t axis = out.params.i[0];
        struct ReducePc {
          int32_t count;
          int32_t axis;
          int32_t is_max;
          int32_t red;
          int32_t dims[4];
          int32_t strides[4];
        } pc{};
        pc.count = static_cast<int32_t>(out.numel());
        pc.axis = static_cast<int32_t>(axis);
        pc.is_max = (out.op == OpType::ReduceMax) ? 1 : 0;
        pc.red = static_cast<int32_t>(x.shape[axis]);
        int64_t acc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          pc.dims[d] = static_cast<int32_t>(dim);
          pc.strides[d] = static_cast<int32_t>(acc);
          acc *= dim;
        }
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_reduce, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::MaxPool2D: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim != 4) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        struct MaxPoolPc {
          int32_t count;
          int32_t N, C, Hin, Win;
          int32_t Hout, Wout;
          int32_t kh, kw, sh, sw, ph, pw;
        } pc{static_cast<int32_t>(out.numel()),
             static_cast<int32_t>(x.shape[0]), static_cast<int32_t>(x.shape[1]),
             static_cast<int32_t>(x.shape[2]), static_cast<int32_t>(x.shape[3]),
             static_cast<int32_t>(out.shape[2]), static_cast<int32_t>(out.shape[3]),
             static_cast<int32_t>(out.params.i[0]), static_cast<int32_t>(out.params.i[1]),
             static_cast<int32_t>(out.params.i[2]), static_cast<int32_t>(out.params.i[3]),
             static_cast<int32_t>(out.params.i[4]), static_cast<int32_t>(out.params.i[5])};
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_maxpool2d, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::Concat: {
        // One dispatch per source tensor, each with its axis offset (mirrors ExecConcat).
        const int64_t axis = out.params.i[0];
        int64_t axis_offset = 0;
        for (const Tensor* in_ptr : out.inputs) {
          const Tensor& in = *in_ptr;
          if (in.ndim != out.ndim) return false;
          if (in.numel() == 0) continue;  // empty slab: nothing to copy, offset unchanged
          BufSlice si;
          if (!PrepareBatchInput(in, arena_storage, gpu_valid, &si)) return false;
          struct ConcatPc {
            int32_t count;
            int32_t axis;
            int32_t axis_offset;
            int32_t dims[4];
            int32_t strides[4];
            int32_t out_dims[4];
          } pc{};
          pc.count = static_cast<int32_t>(in.numel());
          pc.axis = static_cast<int32_t>(axis);
          pc.axis_offset = static_cast<int32_t>(axis_offset);
          int64_t acc = 1;
          for (int d = 3; d >= 0; --d) {
            const int64_t dim = (d < in.ndim) ? in.shape[d] : 1;
            pc.dims[d] = static_cast<int32_t>(dim);
            pc.strides[d] = static_cast<int32_t>(acc);
            acc *= dim;
          }
          for (int d = 0; d < 4; ++d) {
            pc.out_dims[d] = static_cast<int32_t>((d < out.ndim) ? out.shape[d] : 1);
          }
          BufSlice bufs[2] = {si, out_slice};
          if (!RecordDispatch(pipe_concat, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1)) {
            return false;
          }
          axis_offset += in.shape[axis];
        }
        return true;
      }

      case OpType::Pad: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        const int num_pairs = static_cast<int>(out.params.i[0]);
        struct PadPc {
          int32_t count;
          int32_t mode;
          float pad_val;
          int32_t in_dims[4];
          int32_t out_dims[4];
          int32_t pad_left[4];
          int32_t in_strides[4];
        } pc{};
        pc.count = static_cast<int32_t>(out.numel());
        pc.mode = static_cast<int32_t>(out.params.i[1]);
        pc.pad_val = out.params.f[0];
        int64_t acc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          pc.in_dims[d] = static_cast<int32_t>(dim);
          pc.in_strides[d] = static_cast<int32_t>(acc);
          acc *= dim;
        }
        for (int d = 0; d < 4; ++d) {
          pc.out_dims[d] = static_cast<int32_t>((d < out.ndim) ? out.shape[d] : 1);
          pc.pad_left[d] = 0;
        }
        for (int k = 0; k < num_pairs && k < 4; ++k) {
          const int axis = static_cast<int>(x.ndim) - 1 - k;
          pc.pad_left[axis] = out.params.i[2 + 2 * k];
        }
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_pad, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::Flip: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        const int64_t axis = out.params.i[0];
        struct FlipPc {
          int32_t count;
          int32_t axis;
          int32_t dim;
          int32_t dims[4];
          int32_t strides[4];
        } pc{};
        pc.count = static_cast<int32_t>(out.numel());
        pc.axis = static_cast<int32_t>(axis);
        pc.dim = static_cast<int32_t>(x.shape[axis]);
        int64_t acc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          pc.dims[d] = static_cast<int32_t>(dim);
          pc.strides[d] = static_cast<int32_t>(acc);
          acc *= dim;
        }
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_flip, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::UpsampleNearest1D: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        struct UpsPc {
          int32_t count;
          int32_t scale;
          int32_t last_dim;
        } pc{static_cast<int32_t>(out.numel()), static_cast<int32_t>(out.params.i[0]),
             static_cast<int32_t>(x.shape[x.ndim - 1])};
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_upsample1d, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      case OpType::Softmax: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1 || x.ndim > 4) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        const int64_t axis = out.params.i[0];
        struct SoftmaxPc {
          int32_t outer_count;
          int32_t axis;
          int32_t dim;
          int32_t dims[4];
          int32_t istrides[4];
        } pc{};
        pc.axis = static_cast<int32_t>(axis);
        pc.dim = static_cast<int32_t>(x.shape[axis]);
        pc.outer_count = static_cast<int32_t>(out.numel() / pc.dim);
        int64_t iacc = 1;
        for (int d = 3; d >= 0; --d) {
          const int64_t dim = (d < x.ndim) ? x.shape[d] : 1;
          pc.dims[d] = static_cast<int32_t>(dim);
          pc.istrides[d] = static_cast<int32_t>(iacc);
          iacc *= dim;
        }
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_softmax, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.outer_count), 256), 1, 1);
      }

      case OpType::LayerNorm: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim < 1) return false;
        const Tensor* w = out.inputs.size() > 1 ? out.inputs[1] : nullptr;
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        BufSlice sx, sw = dummy_slice, sb = dummy_slice;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx) ||
            (w && !PrepareBatchInput(*w, arena_storage, gpu_valid, &sw)) ||
            (b && !PrepareBatchInput(*b, arena_storage, gpu_valid, &sb))) {
          return false;
        }
        struct LnPc {
          int32_t outer_count;
          int32_t D;
          float eps;
          int32_t has_w;
          int32_t has_b;
        } pc{static_cast<int32_t>(out.numel() / x.shape[x.ndim - 1]),
             static_cast<int32_t>(x.shape[x.ndim - 1]), out.params.f[0], w ? 1 : 0, b ? 1 : 0};
        BufSlice bufs[4] = {sx, sw, sb, out_slice};
        // One workgroup per row; see layernorm.comp.
        return RecordDispatch(pipe_layernorm, bufs, &pc, sizeof(pc),
                              static_cast<uint32_t>(pc.outer_count), 1, 1);
      }

      case OpType::GroupNorm: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim != 3 && x.ndim != 4) return false;
        const Tensor* w = out.inputs.size() > 1 ? out.inputs[1] : nullptr;
        const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
        BufSlice sx, sw = dummy_slice, sb = dummy_slice;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx) ||
            (w && !PrepareBatchInput(*w, arena_storage, gpu_valid, &sw)) ||
            (b && !PrepareBatchInput(*b, arena_storage, gpu_valid, &sb))) {
          return false;
        }
        const int64_t num_groups = out.params.i[0];
        if (num_groups <= 0 || x.shape[1] % num_groups != 0) return false;
        const int64_t D2 = x.shape[2];
        const int64_t D3 = (x.ndim == 4) ? x.shape[3] : 1;
        struct GnPc {
          int32_t count;
          int32_t N, C, D2_, D3_;
          int32_t num_groups;
          int32_t c_per_group;
          int32_t group_numel;
          float eps;
          int32_t has_w;
          int32_t has_b;
        } pc{static_cast<int32_t>(out.numel()),
             static_cast<int32_t>(x.shape[0]), static_cast<int32_t>(x.shape[1]),
             static_cast<int32_t>(D2), static_cast<int32_t>(D3),
             static_cast<int32_t>(num_groups),
             static_cast<int32_t>(x.shape[1] / num_groups),
             static_cast<int32_t>((x.shape[1] / num_groups) * D2 * D3),
             out.params.f[0], w ? 1 : 0, b ? 1 : 0};
        BufSlice bufs[4] = {sx, sw, sb, out_slice};
        // One workgroup per (n, group); see groupnorm.comp.
        return RecordDispatch(pipe_groupnorm, bufs, &pc, sizeof(pc),
                              static_cast<uint32_t>(pc.N * pc.num_groups), 1, 1);
      }

      case OpType::AvgPool2D: {
        const Tensor& x = *out.inputs[0];
        if (x.ndim != 4) return false;
        BufSlice sx;
        if (!PrepareBatchInput(x, arena_storage, gpu_valid, &sx)) return false;
        struct AvgPoolPc {
          int32_t count;
          int32_t N, C, Hin, Win;
          int32_t Hout, Wout;
          int32_t kh, kw, sh, sw, ph, pw;
        } pc{static_cast<int32_t>(out.numel()),
             static_cast<int32_t>(x.shape[0]), static_cast<int32_t>(x.shape[1]),
             static_cast<int32_t>(x.shape[2]), static_cast<int32_t>(x.shape[3]),
             static_cast<int32_t>(out.shape[2]), static_cast<int32_t>(out.shape[3]),
             static_cast<int32_t>(out.params.i[0]), static_cast<int32_t>(out.params.i[1]),
             static_cast<int32_t>(out.params.i[2]), static_cast<int32_t>(out.params.i[3]),
             static_cast<int32_t>(out.params.i[4]), static_cast<int32_t>(out.params.i[5])};
        BufSlice bufs[2] = {sx, out_slice};
        return RecordDispatch(pipe_avgpool2d, bufs, &pc, sizeof(pc),
                              DivUp(static_cast<uint32_t>(pc.count), 256), 1, 1);
      }

      default:
        return false;
    }
  }

  bool ExecuteGraphBatched(const std::vector<Tensor*>& topo_nodes) {
    if (!ready || topo_nodes.empty()) {
      for (Tensor* node : topo_nodes) {
        if (!node || node->op == OpType::None || IsViewOp(node->op)) continue;
        if (!fallback->ExecuteOp(*node)) return false;
      }
      return true;
    }

    // Locate the shared ActivationArena storage
    const Storage* arena_storage = nullptr;
    for (const Tensor* node : topo_nodes) {
      if (node && node->role == TensorRole::Activation && node->op != OpType::None &&
          !IsViewOp(node->op) && node->storage) {
        arena_storage = node->storage.get();
        break;
      }
    }
    if (arena_storage && !EnsureDeviceBuffer(dev_arena, arena_storage->nbytes)) {
      return false;
    }

    std::unordered_set<const Tensor*> gpu_valid;
    std::unordered_set<const Tensor*> host_valid;

    auto ensure_host_inputs = [&](const Tensor* node) -> bool {
      bool need_flush = false;
      for (Tensor* in : node->inputs) {
        if (!in) continue;
        Tensor* root = const_cast<Tensor*>(TraceRoot(in));
        if (root && root->storage.get() == arena_storage && gpu_valid.count(root) &&
            !host_valid.count(root)) {
          if (!ScheduleReadback(root)) return false;
          host_valid.insert(root);
          need_flush = true;
        }
      }
      if (need_flush && !FlushBatch()) return false;
      return true;
    };

    for (Tensor* node : topo_nodes) {
      if (!node || node->op == OpType::None) continue;
      if (IsViewOp(node->op)) {
        const Tensor* root = TraceRoot(node);
        if (root && gpu_valid.count(root) && IsContigF32(*node) &&
            (node->byte_offset % min_ssbo_align) == 0) {
          gpu_valid.insert(node);
        }
        if (root && host_valid.count(root)) {
          host_valid.insert(node);
        }
        continue;
      }

      // Note: if any input is a non-contiguous view of a GPU-valid tensor, pull root to host first
      bool has_noncontig_gpu_input = false;
      for (Tensor* in : node->inputs) {
        if (!in) continue;
        const Tensor* root = TraceRoot(in);
        if (root && root->storage.get() == arena_storage && gpu_valid.count(root) &&
            !host_valid.count(root) &&
            (!IsContigF32(*in) || (in->byte_offset % min_ssbo_align) != 0)) {
          has_noncontig_gpu_input = true;
        }
      }
      if (has_noncontig_gpu_input) {
        if (!ensure_host_inputs(node)) return false;
      }
      if (batch_active && (upload_cursor > upload_stage.size / 2 ||
                           scratch_cursor > dev_scratch.size / 2)) {
        if (!FlushBatch()) return false;
      }

      if (TryRecordGpuOp(*node, arena_storage, gpu_valid)) {
        gpu_valid.insert(node);
        host_valid.erase(node);
        continue;
      }

      // CPU fallback op: sync any GPU-only inputs to host, run fallback, mark host_valid.
      if (!ensure_host_inputs(node)) return false;
      if (!fallback->ExecuteOp(*node)) return false;
      host_valid.insert(node);
      gpu_valid.erase(node);
    }

    // Ensure the final graph output is synced back to host memory for the caller.
    Tensor* final_out = topo_nodes.back();
    if (final_out) {
      Tensor* root = const_cast<Tensor*>(TraceRoot(final_out));
      if (root && root->storage.get() == arena_storage && gpu_valid.count(root) &&
          !host_valid.count(root)) {
        if (!ScheduleReadback(root)) return false;
      }
    }
    return FlushBatch();
  }
};

VulkanBackend::VulkanBackend() : impl_(std::make_unique<Impl>()) {}
VulkanBackend::~VulkanBackend() = default;

namespace {

struct VulkanAvailability {
  bool available;
  std::string reason;
};

// Probes only what the backend needs at minimum: a Vulkan instance and one physical device with a
// compute queue. The reason is cached so a failed explicit request can name the actual cause.
const VulkanAvailability& ProbeVulkan() {
  static const VulkanAvailability cached = [] {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "rvc_probe";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    EnablePortabilityEnumeration(&ici);
    VkInstance inst = VK_NULL_HANDLE;
    const VkResult created = vkCreateInstance(&ici, nullptr, &inst);
    if (created != VK_SUCCESS) {
      return VulkanAvailability{false, "vkCreateInstance failed with VkResult " +
                                          std::to_string(static_cast<int>(created)) +
                                          " (no Vulkan loader/driver?)"};
    }
    uint32_t count = 0;
    const VkResult enumerated = vkEnumeratePhysicalDevices(inst, &count, nullptr);
    if (enumerated != VK_SUCCESS) {
      vkDestroyInstance(inst, nullptr);
      return VulkanAvailability{false, "vkEnumeratePhysicalDevices failed with VkResult " +
                                          std::to_string(static_cast<int>(enumerated))};
    }
    if (count == 0) {
      vkDestroyInstance(inst, nullptr);
      return VulkanAvailability{false, "no Vulkan physical devices detected"};
    }
    std::vector<VkPhysicalDevice> devs(count);
    vkEnumeratePhysicalDevices(inst, &count, devs.data());
    bool has_compute = false;
    for (VkPhysicalDevice d : devs) {
      if (d == VK_NULL_HANDLE) continue;
      uint32_t qcount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, nullptr);
      std::vector<VkQueueFamilyProperties> qprops(qcount);
      vkGetPhysicalDeviceQueueFamilyProperties(d, &qcount, qprops.data());
      for (const auto& q : qprops) {
        if (q.queueFlags & VK_QUEUE_COMPUTE_BIT) {
          has_compute = true;
          break;
        }
      }
      if (has_compute) break;
    }
    vkDestroyInstance(inst, nullptr);
    if (!has_compute) {
      return VulkanAvailability{false, "no Vulkan device exposes a compute queue"};
    }
    return VulkanAvailability{true, ""};
  }();
  return cached;
}

}  // namespace

bool VulkanBackend::IsAvailable() { return ProbeVulkan().available; }
const char* VulkanBackend::UnavailableError() { return ProbeVulkan().reason.c_str(); }

bool VulkanBackend::SupportsOp(OpType op) const {
  return impl_->fallback->SupportsOp(op);
}

bool VulkanBackend::ExecuteOp(Tensor& out) {
  return impl_->ExecuteGraphBatched({&out});
}

bool VulkanBackend::ExecuteGraph(const std::vector<Tensor*>& topo_nodes) {
  return impl_->ExecuteGraphBatched(topo_nodes);
}

}  // namespace rvc::rt
