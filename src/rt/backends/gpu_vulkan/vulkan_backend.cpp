#include "rt/backends/gpu_vulkan/vulkan_backend.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "rt/backends/cpu_avx2/cpu_avx2_backend.h"
#include "rt/backends/cpu_neon/cpu_neon_backend.h"
#include "rt/backends/cpu_ref/cpu_ref_backend.h"

#include "conv1d_spv.h"
#include "conv2d_spv.h"
#include "conv_transpose1d_spv.h"
#include "conv_transpose2d_spv.h"
#include "linear_spv.h"
#include "matmul_spv.h"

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

struct ComputePipeline {
  VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkDescriptorSet ds = VK_NULL_HANDLE;
  uint32_t num_bindings = 0;
};

uint32_t DivUp(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

}  // namespace

struct VulkanBackend::Impl {
  bool ready = false;
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t queue_family = 0;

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

  // Reusable persistently-mapped host-visible staging buffers + DEVICE_LOCAL VRAM scratch buffers
  GpuBuffer io_a;
  GpuBuffer io_b;
  GpuBuffer io_bias;
  GpuBuffer io_out;
  GpuBuffer dev_a;
  GpuBuffer dev_b;
  GpuBuffer dev_out;
  GpuBuffer staging;
  GpuBuffer dummy_buf;  // 16-byte buffer bound when optional bias is nullptr

  // Device-local VRAM cache for persistent model weights (TensorRole::Param)
  std::unordered_map<const Storage*, GpuBuffer> param_cache;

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
    if (sz < 16) sz = 16;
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

  bool EnsureHostBuffer(GpuBuffer& buf, VkDeviceSize needed, bool prefer_cached = false) {
    if (buf.buffer != VK_NULL_HANDLE && buf.size >= needed) return true;
    DestroyBuffer(buf);
    const VkDeviceSize alloc_sz = std::max<VkDeviceSize>(needed, 65536);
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
    const VkDeviceSize alloc_sz = std::max<VkDeviceSize>(needed, 65536);
    return CreateBuffer(
        alloc_sz,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, &buf);
  }

  // Returns a device-local buffer for any input tensor:
  // - Persistent Param tensors are uploaded once to VRAM and cached.
  // - Activations are copied to host staging and scheduled for DMA into `dev_scratch`.
  VkBuffer PrepareInput(const Tensor& t, GpuBuffer& host_stage, GpuBuffer& dev_scratch,
                        VkDeviceSize* out_dma_bytes) {
    *out_dma_bytes = 0;
    const VkDeviceSize nbytes = static_cast<VkDeviceSize>(t.nbytes());
    if (t.role == TensorRole::Param && t.storage && t.byte_offset == 0 && IsContigF32(t)) {
      auto it = param_cache.find(t.storage.get());
      if (it != param_cache.end()) return it->second.buffer;

      GpuBuffer dev_buf;
      if (EnsureHostBuffer(staging, nbytes) &&
          CreateBuffer(nbytes,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false, &dev_buf)) {
        std::memcpy(staging.mapped, t.data_as<float>(), static_cast<size_t>(nbytes));

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy region{0, 0, nbytes};
        vkCmdCopyBuffer(cmd, staging.buffer, dev_buf.buffer, 1, &region);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkResetFences(device, 1, &fence);
        vkQueueSubmit(queue, 1, &si, fence);
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);

        param_cache[t.storage.get()] = dev_buf;
        return dev_buf.buffer;
      }
      DestroyBuffer(dev_buf);
    }

    if (!EnsureHostBuffer(host_stage, nbytes) || !EnsureDeviceBuffer(dev_scratch, nbytes)) {
      return VK_NULL_HANDLE;
    }
    if (IsContigF32(t)) {
      std::memcpy(host_stage.mapped, t.data_as<float>(), static_cast<size_t>(nbytes));
    } else {
      std::vector<float> tmp;
      CopyToContiguousF32(t, &tmp);
      std::memcpy(host_stage.mapped, tmp.data(), tmp.size() * sizeof(float));
    }
    *out_dma_bytes = nbytes;
    return dev_scratch.buffer;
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
    VkResult res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &out->pipeline);
    vkDestroyShaderModule(device, mod, nullptr);
    if (res != VK_SUCCESS) return false;

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &out->ds_layout;
    return vkAllocateDescriptorSets(device, &dsai, &out->ds) == VK_SUCCESS;
  }

  void DestroyPipeline(ComputePipeline& p) {
    if (!device) return;
    if (p.pipeline) vkDestroyPipeline(device, p.pipeline, nullptr);
    if (p.layout) vkDestroyPipelineLayout(device, p.layout, nullptr);
    if (p.ds_layout) vkDestroyDescriptorSetLayout(device, p.ds_layout, nullptr);
    p = {};
  }

  bool DispatchWithDma(ComputePipeline& pipe, const VkBuffer* bufs, const void* push_data,
                       uint32_t push_bytes, uint32_t gx, uint32_t gy, uint32_t gz,
                       VkDeviceSize dma_a_bytes, VkDeviceSize dma_b_bytes,
                       VkDeviceSize dma_out_bytes) {
    std::vector<VkDescriptorBufferInfo> infos(pipe.num_bindings);
    std::vector<VkWriteDescriptorSet> writes(pipe.num_bindings);
    for (uint32_t i = 0; i < pipe.num_bindings; ++i) {
      infos[i] = {bufs[i], 0, VK_WHOLE_SIZE};
      writes[i] = {};
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = pipe.ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, pipe.num_bindings, writes.data(), 0, nullptr);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cmd, 0);
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return false;

    if (dma_a_bytes > 0) {
      VkBufferCopy r{0, 0, dma_a_bytes};
      vkCmdCopyBuffer(cmd, io_a.buffer, dev_a.buffer, 1, &r);
    }
    if (dma_b_bytes > 0) {
      VkBufferCopy r{0, 0, dma_b_bytes};
      vkCmdCopyBuffer(cmd, io_b.buffer, dev_b.buffer, 1, &r);
    }
    if (dma_a_bytes > 0 || dma_b_bytes > 0) {
      VkMemoryBarrier mb{};
      mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &pipe.ds, 0,
                            nullptr);
    if (push_bytes > 0) {
      vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(cmd, gx, gy, gz);

    if (dma_out_bytes > 0) {
      VkMemoryBarrier mb{};
      mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 1, &mb, 0, nullptr, 0, nullptr);
      VkBufferCopy r{0, 0, dma_out_bytes};
      vkCmdCopyBuffer(cmd, dev_out.buffer, io_out.buffer, 1, &r);
    }
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkResetFences(device, 1, &fence);
    if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
    return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
  }

  bool Init() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "rvc.cpp";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

    uint32_t dev_count = 0;
    vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
    if (dev_count == 0) return false;
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

    // Prefer discrete GPU with compute queue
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

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 16;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) return false;

    if (!CreateBuffer(
            16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true,
            &dummy_buf)) {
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
                        17 * sizeof(int32_t), &pipe_conv_t2d)) {
      return false;
    }

    return true;
  }

  void Shutdown() {
    if (device) {
      vkDeviceWaitIdle(device);
      for (auto& kv : param_cache) DestroyBuffer(kv.second);
      param_cache.clear();
      DestroyBuffer(io_a);
      DestroyBuffer(io_b);
      DestroyBuffer(io_bias);
      DestroyBuffer(io_out);
      DestroyBuffer(dev_a);
      DestroyBuffer(dev_b);
      DestroyBuffer(dev_out);
      DestroyBuffer(staging);
      DestroyBuffer(dummy_buf);
      DestroyPipeline(pipe_linear);
      DestroyPipeline(pipe_matmul);
      DestroyPipeline(pipe_conv1d);
      DestroyPipeline(pipe_conv_t1d);
      DestroyPipeline(pipe_conv2d);
      DestroyPipeline(pipe_conv_t2d);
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

  bool ExecLinear(Tensor& out) {
    const Tensor& x = *out.inputs[0];
    const Tensor& w = *out.inputs[1];
    const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
    if (!IsContigF32(out)) return false;

    const int32_t N = static_cast<int32_t>(w.shape[0]);
    const int32_t K = static_cast<int32_t>(w.shape[1]);
    const int32_t M = static_cast<int32_t>(x.numel() / K);

    VkDeviceSize dma_x = 0, dma_w = 0, dma_b = 0;
    VkBuffer bx = PrepareInput(x, io_a, dev_a, &dma_x);
    VkBuffer bw = PrepareInput(w, io_b, dev_b, &dma_w);
    VkBuffer bb = b ? PrepareInput(*b, io_bias, io_bias, &dma_b) : dummy_buf.buffer;
    if (!bx || !bw || !bb || !EnsureHostBuffer(io_out, out.nbytes(), /*prefer_cached=*/true) ||
        !EnsureDeviceBuffer(dev_out, out.nbytes())) {
      return false;
    }

    int32_t pc[4] = {M, K, N, b ? 1 : 0};
    VkBuffer bufs[4] = {bx, bw, bb, dev_out.buffer};
    if (!DispatchWithDma(pipe_linear, bufs, pc, sizeof(pc), DivUp(static_cast<uint32_t>(N), 16),
                         DivUp(static_cast<uint32_t>(M), 16), 1, dma_x, dma_w, out.nbytes())) {
      return false;
    }
    std::memcpy(out.data_as<float>(), io_out.mapped, out.nbytes());
    return true;
  }

  bool ExecMatMul(Tensor& out) {
    const Tensor& a = *out.inputs[0];
    const Tensor& b = *out.inputs[1];
    if (!IsContigF32(out)) return false;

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

    VkDeviceSize dma_a = 0, dma_b = 0;
    VkBuffer ba = PrepareInput(a, io_a, dev_a, &dma_a);
    VkBuffer bb = PrepareInput(b, io_b, dev_b, &dma_b);
    if (!ba || !bb || !EnsureHostBuffer(io_out, out.nbytes(), /*prefer_cached=*/true) ||
        !EnsureDeviceBuffer(dev_out, out.nbytes())) {
      return false;
    }

    int32_t pc[6] = {M, K, N, (a_batches == 1) ? 0 : (M * K), (b_batches == 1) ? 0 : (K * N),
                     M * N};
    VkBuffer bufs[3] = {ba, bb, dev_out.buffer};
    if (!DispatchWithDma(pipe_matmul, bufs, pc, sizeof(pc), DivUp(static_cast<uint32_t>(N), 16),
                         DivUp(static_cast<uint32_t>(M), 16), static_cast<uint32_t>(total_batches),
                         dma_a, dma_b, out.nbytes())) {
      return false;
    }
    std::memcpy(out.data_as<float>(), io_out.mapped, out.nbytes());
    return true;
  }

  bool ExecConv1D(Tensor& out, bool transposed) {
    const Tensor& x = *out.inputs[0];
    const Tensor& w = *out.inputs[1];
    const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
    if (!IsContigF32(out)) return false;

    VkDeviceSize dma_x = 0, dma_w = 0, dma_b = 0;
    VkBuffer bx = PrepareInput(x, io_a, dev_a, &dma_x);
    VkBuffer bw = PrepareInput(w, io_b, dev_b, &dma_w);
    VkBuffer bb = b ? PrepareInput(*b, io_bias, io_bias, &dma_b) : dummy_buf.buffer;
    if (!bx || !bw || !bb || !EnsureHostBuffer(io_out, out.nbytes(), /*prefer_cached=*/true) ||
        !EnsureDeviceBuffer(dev_out, out.nbytes())) {
      return false;
    }

    const int32_t N = static_cast<int32_t>(x.shape[0]);
    const int32_t Cin = static_cast<int32_t>(x.shape[1]);
    const int32_t Lin = static_cast<int32_t>(x.shape[2]);
    const int32_t Cout = static_cast<int32_t>(out.shape[1]);
    const int32_t K = static_cast<int32_t>(w.shape[2]);
    const int32_t Lout = static_cast<int32_t>(out.shape[2]);

    int32_t pc[11] = {
        N,
        Cin,
        Lin,
        Cout,
        K,
        Lout,
        out.params.i[0],
        out.params.i[1],
        transposed ? out.params.i[3] : out.params.i[2],
        transposed ? out.params.i[4] : out.params.i[3],
        b ? 1 : 0,
    };

    VkBuffer bufs[4] = {bx, bw, bb, dev_out.buffer};
    ComputePipeline& pipe = transposed ? pipe_conv_t1d : pipe_conv1d;
    if (!DispatchWithDma(pipe, bufs, pc, sizeof(pc), DivUp(static_cast<uint32_t>(Lout), 64),
                         DivUp(static_cast<uint32_t>(Cout), 4), static_cast<uint32_t>(N), dma_x,
                         dma_w, out.nbytes())) {
      return false;
    }
    std::memcpy(out.data_as<float>(), io_out.mapped, out.nbytes());
    return true;
  }

  bool ExecConv2D(Tensor& out, bool transposed) {
    const Tensor& x = *out.inputs[0];
    const Tensor& w = *out.inputs[1];
    const Tensor* b = out.inputs.size() > 2 ? out.inputs[2] : nullptr;
    if (!IsContigF32(out)) return false;

    VkDeviceSize dma_x = 0, dma_w = 0, dma_b = 0;
    VkBuffer bx = PrepareInput(x, io_a, dev_a, &dma_x);
    VkBuffer bw = PrepareInput(w, io_b, dev_b, &dma_w);
    VkBuffer bb = b ? PrepareInput(*b, io_bias, io_bias, &dma_b) : dummy_buf.buffer;
    if (!bx || !bw || !bb || !EnsureHostBuffer(io_out, out.nbytes(), /*prefer_cached=*/true) ||
        !EnsureDeviceBuffer(dev_out, out.nbytes())) {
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
        N,   Cin, Hin,  Win,  Cout, KH, KW, Hout, Wout,
        out.params.i[0],
        out.params.i[1],
        out.params.i[2],
        out.params.i[3],
        transposed ? out.params.i[6] : out.params.i[4],
        transposed ? out.params.i[7] : out.params.i[5],
        transposed ? out.params.i[8] : out.params.i[6],
        b ? 1 : 0,
    };

    VkBuffer bufs[4] = {bx, bw, bb, dev_out.buffer};
    ComputePipeline& pipe = transposed ? pipe_conv_t2d : pipe_conv2d;
    if (!DispatchWithDma(pipe, bufs, pc, sizeof(pc), DivUp(static_cast<uint32_t>(Wout), 16),
                         DivUp(static_cast<uint32_t>(Hout), 16), static_cast<uint32_t>(N * Cout),
                         dma_x, dma_w, out.nbytes())) {
      return false;
    }
    std::memcpy(out.data_as<float>(), io_out.mapped, out.nbytes());
    return true;
  }
};

VulkanBackend::VulkanBackend() : impl_(std::make_unique<Impl>()) {}
VulkanBackend::~VulkanBackend() = default;

bool VulkanBackend::IsAvailable() {
  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "rvc_probe";
  app.apiVersion = VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  VkInstance inst = VK_NULL_HANDLE;
  if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
  uint32_t count = 0;
  vkEnumeratePhysicalDevices(inst, &count, nullptr);
  vkDestroyInstance(inst, nullptr);
  return count > 0;
}

bool VulkanBackend::SupportsOp(OpType op) const {
  return impl_->fallback->SupportsOp(op);
}

bool VulkanBackend::ExecuteOp(Tensor& out) {
  if (impl_->ready) {
    switch (out.op) {
      case OpType::None:
      case OpType::ViewReshape:
      case OpType::ViewTranspose:
      case OpType::ViewSlice:
        return true;
      case OpType::Linear:
        if (impl_->ExecLinear(out)) return true;
        break;
      case OpType::MatMul:
        if (impl_->ExecMatMul(out)) return true;
        break;
      case OpType::Conv1D:
        if (impl_->ExecConv1D(out, false)) return true;
        break;
      case OpType::ConvTranspose1D:
        if (impl_->ExecConv1D(out, true)) return true;
        break;
      case OpType::Conv2D:
        if (impl_->ExecConv2D(out, false)) return true;
        break;
      case OpType::ConvTranspose2D:
        if (impl_->ExecConv2D(out, true)) return true;
        break;
      default:
        break;
    }
  }
  return impl_->fallback->ExecuteOp(out);
}

}  // namespace rvc::rt
