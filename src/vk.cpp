#include "vk.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace vk {

void check(VkResult r, const char *what) {
  if (r != VK_SUCCESS)
    throw Error(std::string(what) + " failed: VkResult " + std::to_string(r));
}

namespace {
constexpr std::size_t stagingBytes = 64ull << 20;
constexpr std::size_t stagingReaders = 8; // threads that fill the staging buffer from files; they mostly wait for the disk
constexpr uint32_t maxTimestamps = 2048;

bool has_ext(const std::vector<VkExtensionProperties> &all, const char *name) {
  for (auto &e : all)
    if (!std::strcmp(e.extensionName, name))
      return true;
  return false;
}
} // namespace

uint32_t select_device(const std::vector<VkPhysicalDeviceProperties> &properties,
                       const std::string &device) {
  if (properties.empty())
    throw Error("no Vulkan device");
  const uint32_t n = uint32_t(properties.size());
  if (device.empty()) {
    for (uint32_t i = 0; i < n; ++i) {
      const auto type = properties[i].deviceType;
      if (type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
          type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        return i;
    }
    return 0;
  }

  const bool byIndex = std::all_of(device.begin(), device.end(), [](char c) {
    return std::isdigit(static_cast<unsigned char>(c)) != 0;
  });
  if (byIndex) {
    const unsigned long index = std::strtoul(device.c_str(), nullptr, 10);
    if (index >= n)
      throw Error("Vulkan device index " + device + " out of range (found " + std::to_string(n) + ")");
    return uint32_t(index);
  }

  auto lower = [](const std::string &s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    return out;
  };
  const std::string wanted = lower(device);
  std::vector<uint32_t> exact, partial;
  for (uint32_t i = 0; i < n; ++i) {
    const std::string name = lower(properties[i].deviceName);
    if (name == wanted)
      exact.push_back(i);
    if (name.find(wanted) != std::string::npos)
      partial.push_back(i);
  }
  const std::vector<uint32_t> &matches = exact.empty() ? partial : exact;
  if (matches.size() == 1)
    return matches[0];

  std::string available;
  for (uint32_t i = 0; i < n; ++i) {
    if (!available.empty())
      available += ", ";
    available += std::to_string(i) + ":" + properties[i].deviceName;
  }
  if (matches.empty())
    throw Error("Vulkan device '" + device + "' not found. Available devices: " + available);
  throw Error("Vulkan device '" + device + "' is ambiguous. Use a zero-based index. Available devices: " + available);
}

Gpu::Gpu(bool verbose, const std::string &device) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "shifter-780m";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");

  uint32_t n = 0;
  vkEnumeratePhysicalDevices(instance_, &n, nullptr);
  if (!n)
    throw Error("no Vulkan device");
  std::vector<VkPhysicalDevice> devs(n);
  vkEnumeratePhysicalDevices(instance_, &n, devs.data());
  std::vector<VkPhysicalDeviceProperties> properties(n);
  for (uint32_t i = 0; i < n; ++i)
    vkGetPhysicalDeviceProperties(devs[i], &properties[i]);

  phys_ = devs[select_device(properties, device)];

  VkPhysicalDeviceShaderIntegerDotProductProperties dotp{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
  VkPhysicalDeviceMaintenance3Properties m3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, &dotp};
  VkPhysicalDeviceMaintenance4Properties m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES, &m3};
  VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &m4};
  vkGetPhysicalDeviceProperties2(phys_, &props);
  info_.name = props.properties.deviceName;
  info_.maxBufferSize = m4.maxBufferSize;
  info_.maxMemoryAllocationSize = m3.maxMemoryAllocationSize;
  info_.maxPush = props.properties.limits.maxPushConstantsSize;
  info_.integerDot4x8Accelerated = dotp.integerDotProduct4x8BitPackedSignedAccelerated;
  tsPeriod_ = props.properties.limits.timestampPeriod;

  uint32_t ne = 0;
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, nullptr);
  std::vector<VkExtensionProperties> exts(ne);
  vkEnumerateDeviceExtensionProperties(phys_, nullptr, &ne, exts.data());
  std::vector<const char *> want;
  // ENGINE_NO_WMMA=1 forces the RDNA2 (no cooperative matrix) code path on
  // hardware that does expose it, so RDNA3/780M maintainers can exercise the
  // fallbacks without a 680M.
  if (!std::getenv("ENGINE_NO_WMMA") &&
      has_ext(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
    want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    info_.cooperativeMatrix = true;
  }
  if (has_ext(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
    want.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  if (has_ext(exts, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
      has_ext(exts, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
    want.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    want.push_back(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    canExport_ = true;
  }
  if (const char *ds = std::getenv("SHIFTER_DUMP_STATS"); ds && ds[0] && ds[0] != '0')
    dumpStats_ = true;
  if (const char *di = std::getenv("SHIFTER_DUMP_ISA"); di && di[0])
    dumpIsaFilter_ = di;
  if ((dumpStats_ || !dumpIsaFilter_.empty()) &&
      has_ext(exts, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
    want.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    hasExecProps_ = true;
  }
  const char *prioExt = nullptr;
  if (has_ext(exts, VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME))
    prioExt = VK_KHR_GLOBAL_PRIORITY_EXTENSION_NAME;
  else if (has_ext(exts, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME))
    prioExt = VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME;
  if (prioExt)
    want.push_back(prioExt);

  vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                        &budget};
  vkGetPhysicalDeviceMemoryProperties2(phys_, &mp2);
  for (uint32_t i = 0; i < mem_.memoryHeapCount; ++i) {
    bool local = mem_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
    (local ? info_.deviceLocalBytes : info_.hostBytes) += mem_.memoryHeaps[i].size;
    (local ? info_.deviceLocalBudget : info_.hostBudget) += budget.heapBudget[i];
  }

  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties2(phys_, &nq, nullptr);
  std::vector<VkQueueFamilyGlobalPriorityPropertiesKHR> qgp(
      nq, VkQueueFamilyGlobalPriorityPropertiesKHR{
              VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR});
  std::vector<VkQueueFamilyProperties2> qf2(nq);
  for (uint32_t i = 0; i < nq; ++i)
    qf2[i] = {VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2, prioExt ? &qgp[i] : nullptr};
  vkGetPhysicalDeviceQueueFamilyProperties2(phys_, &nq, qf2.data());

  const char *queueEnv = std::getenv("ENGINE_GPU_QUEUE");
  const bool preferGfx = queueEnv && std::strcmp(queueEnv, "gfx") == 0;
  uint32_t asyncFam = UINT32_MAX, gfxFam = UINT32_MAX, anyFam = UINT32_MAX;
  for (uint32_t i = 0; i < nq; ++i) {
    const auto &p = qf2[i].queueFamilyProperties;
    if (!(p.queueFlags & VK_QUEUE_COMPUTE_BIT))
      continue;
    if (anyFam == UINT32_MAX)
      anyFam = i;
    if ((p.queueFlags & VK_QUEUE_GRAPHICS_BIT) && gfxFam == UINT32_MAX)
      gfxFam = i;
    if (!(p.queueFlags & VK_QUEUE_GRAPHICS_BIT) && (p.queueFlags & VK_QUEUE_TRANSFER_BIT) &&
        p.timestampValidBits > 0 && asyncFam == UINT32_MAX)
      asyncFam = i;
  }
  family_ = preferGfx ? (gfxFam != UINT32_MAX ? gfxFam : anyFam)
                      : (asyncFam != UINT32_MAX ? asyncFam
                                                : (gfxFam != UINT32_MAX ? gfxFam : anyFam));
  if (family_ == UINT32_MAX)
    throw Error("no compute queue");
  const auto &famProps = qf2[family_].queueFamilyProperties;
  const bool isAsyncCompute = !(famProps.queueFlags & VK_QUEUE_GRAPHICS_BIT);

  VkPhysicalDeviceFeatures availFeats{};
  vkGetPhysicalDeviceFeatures(phys_, &availFeats);
  info_.sparseBuffer = availFeats.sparseBinding && availFeats.sparseResidencyBuffer &&
                       (famProps.queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);

  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR execProps{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
  execProps.pipelineExecutableInfo = VK_TRUE;
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
  coop.cooperativeMatrix = VK_TRUE;
  void *tail = nullptr;
  if (hasExecProps_) {
    execProps.pNext = tail;
    tail = &execProps;
  }
  if (info_.cooperativeMatrix) {
    coop.pNext = tail;
    tail = &coop;
  }
  VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  f13.pNext = tail;
  f13.synchronization2 = VK_TRUE;
  f13.subgroupSizeControl = VK_TRUE;
  f13.computeFullSubgroups = VK_TRUE;
  f13.shaderIntegerDotProduct = VK_TRUE;
  f13.maintenance4 = VK_TRUE;
  VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
  f12.bufferDeviceAddress = VK_TRUE;
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  f12.shaderFloat16 = VK_TRUE;
  f12.scalarBlockLayout = VK_TRUE;
  f12.vulkanMemoryModel = VK_TRUE;
  VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
  f11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
  f2.features.shaderInt64 = VK_TRUE;
  f2.features.shaderInt16 = VK_TRUE;
  f2.features.shaderFloat64 = VK_TRUE;
  if (info_.sparseBuffer) {
    f2.features.sparseBinding = VK_TRUE;
    f2.features.sparseResidencyBuffer = VK_TRUE;
  }

  const char *prioEnv = std::getenv("ENGINE_GPU_PRIORITY");
  const bool wantMedium =
      prioEnv && (std::strcmp(prioEnv, "medium") == 0 || std::strcmp(prioEnv, "normal") == 0);
  bool useLowPrio = false;
  if (prioExt && !wantMedium) {
    for (uint32_t j = 0; j < qgp[family_].priorityCount; ++j)
      if (qgp[family_].priorities[j] == VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR)
        useLowPrio = true;
  }
  VkDeviceQueueGlobalPriorityCreateInfoKHR gpci{
      VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR};
  gpci.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR;

  float prio = useLowPrio ? 0.0f : 1.0f;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                              useLowPrio ? &gpci : nullptr};
  qci.queueFamilyIndex = family_;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = uint32_t(want.size());
  dci.ppEnabledExtensionNames = want.data();
  check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");
  vkGetDeviceQueue(device_, family_, 0, &queue_);
  if (canExport_)
    getMemoryFd_ = reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
  if (hasExecProps_) {
    getExecProps_ = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    getExecStats_ = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
    getExecIRs_ = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
  }

  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = family_;
  check(vkCreateCommandPool(device_, &pci, nullptr, &pool_), "vkCreateCommandPool");
  VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cai.commandPool = pool_;
  cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cai.commandBufferCount = 2;
  VkCommandBuffer cbs[2] = {};
  check(vkAllocateCommandBuffers(device_, &cai, cbs), "vkAllocateCommandBuffers");
  cmdMain_ = cbs[0];
  cmdAux_ = cbs[1];
  cmd_ = cmdMain_;
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  check(vkCreateFence(device_, &fci, nullptr, &fence_), "vkCreateFence");

  for (int i = 0; i < 5; ++i) {
    VkPushConstantRange r{VK_SHADER_STAGE_COMPUTE_BIT, 0, layoutPush_[i]};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &r;
    if (layoutPush_[i] <= info_.maxPush)
      check(vkCreatePipelineLayout(device_, &lci, nullptr, &layouts_[i]), "vkCreatePipelineLayout");
  }
  VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qpi.queryCount = maxTimestamps;
  check(vkCreateQueryPool(device_, &qpi, nullptr, &timestamps_), "vkCreateQueryPool");

  // Persistent disk pipeline cache (speeds up shader creation across runs).
  {
    const char *xdg = std::getenv("XDG_CACHE_HOME");
    const char *home = std::getenv("HOME");
    if (xdg && xdg[0])
      pipeCachePath_ = std::filesystem::path(xdg) / "shifter-780m" / "pipeline.cache";
    else if (home && home[0])
      pipeCachePath_ = std::filesystem::path(home) / ".cache" / "shifter-780m" / "pipeline.cache";
    std::vector<char> cacheBytes;
    if (!pipeCachePath_.empty()) {
      std::ifstream cin(pipeCachePath_, std::ios::binary);
      if (cin)
        cacheBytes.assign((std::istreambuf_iterator<char>(cin)), {});
    }
    pipeCacheInitSize_ = cacheBytes.size();
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pcci.initialDataSize = cacheBytes.size();
    pcci.pInitialData = cacheBytes.empty() ? nullptr : cacheBytes.data();
    if (vkCreatePipelineCache(device_, &pcci, nullptr, &pipeCache_) != VK_SUCCESS)
      pipeCache_ = VK_NULL_HANDLE;
  }

  staging_ = alloc_host(stagingBytes, "staging");
  if (verbose)
    std::fprintf(stderr,
                 "vk: %s, device-local %.2f GiB (budget %.2f), host %.2f GiB (budget %.2f), "
                 "int8 dot accelerated %d, cooperative matrix %d, sparse %d, push %u, "
                 "queue %s (prio %s)\n",
                 info_.name.c_str(), info_.deviceLocalBytes / 1073741824.0,
                 info_.deviceLocalBudget / 1073741824.0, info_.hostBytes / 1073741824.0,
                 info_.hostBudget / 1073741824.0, info_.integerDot4x8Accelerated,
                 info_.cooperativeMatrix, info_.sparseBuffer, info_.maxPush,
                 isAsyncCompute ? "async-compute" : "gfx", useLowPrio ? "low" : "medium");
}

Gpu::~Gpu() {
  if (!device_)
    return;
  vkDeviceWaitIdle(device_);
  if (pipeCache_) {
    if (!pipeCachePath_.empty()) {
      std::size_t sz = 0;
      if (vkGetPipelineCacheData(device_, pipeCache_, &sz, nullptr) == VK_SUCCESS &&
          sz > 0 && sz != pipeCacheInitSize_) {
        std::vector<char> data(sz);
        if (vkGetPipelineCacheData(device_, pipeCache_, &sz, data.data()) == VK_SUCCESS) {
          std::error_code ec;
          std::filesystem::create_directories(pipeCachePath_.parent_path(), ec);
          auto tmp = pipeCachePath_;
          tmp += ".tmp";
          std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
          if (out.write(data.data(), std::streamsize(sz))) {
            out.close();
            std::filesystem::rename(tmp, pipeCachePath_, ec);
          }
        }
      }
    }
    vkDestroyPipelineCache(device_, pipeCache_, nullptr);
  }
  upload_flush(); // never leak staged chunks into resource teardown
  free(staging_);
  for (auto p : pipelines_)
    vkDestroyPipeline(device_, p, nullptr);
  for (auto m : modules_)
    vkDestroyShaderModule(device_, m, nullptr);
  for (auto l : layouts_)
    if (l)
      vkDestroyPipelineLayout(device_, l, nullptr);
  vkDestroyQueryPool(device_, timestamps_, nullptr);
  vkDestroyFence(device_, fence_, nullptr);
  vkDestroyCommandPool(device_, pool_, nullptr);
  vkDestroyDevice(device_, nullptr);
  vkDestroyInstance(instance_, nullptr);
}

uint32_t Gpu::find_memory(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
  for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
    auto f = mem_.memoryTypes[i].propertyFlags;
    if ((bits & (1u << i)) && (f & want) == want && !(f & avoid))
      return i;
  }
  return UINT32_MAX;
}

Buffer Gpu::make(std::size_t bytes, VkMemoryPropertyFlags props, uint32_t type, const char *what,
                 bool exportable) {
  Buffer b;
  b.size = bytes;
  VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
  ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, exportable ? &ext : nullptr};
  bci.size = bytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
              VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), what);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device_, b.buffer, &req);
  if (type == UINT32_MAX)
    type = find_memory(req.memoryTypeBits, props, 0);
  if (type == UINT32_MAX)
    throw Error(std::string("no memory type for ") + what);
  VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
  exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, exportable ? &exp : nullptr};
  flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  VkResult r = vkAllocateMemory(device_, &mai, nullptr, &b.memory);
  if (r != VK_SUCCESS) {
    vkDestroyBuffer(device_, b.buffer, nullptr);
    b.buffer = VK_NULL_HANDLE;
    return b;
  }
  check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), what);
  VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ai.buffer = b.buffer;
  b.address = vkGetBufferDeviceAddress(device_, &ai);
  if (mem_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
    check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
  allocated_ += bytes;
  return b;
}

Buffer Gpu::alloc(std::size_t bytes, const char *what) {
  bytes = (bytes + 255) & ~std::size_t(255);
  Buffer b = make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, UINT32_MAX, what);
  if (!b.buffer) {
    // Device-local heap is full: GTT (host-visible) memory is the same DRAM on an APU.
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what);
  }
  if (!b.buffer)
    throw Error(std::string("out of GPU memory allocating ") + what + " (" +
                std::to_string(bytes >> 20) + " MiB)");
  return b;
}

Buffer Gpu::alloc_exportable(std::size_t bytes, const char *what) {
  if (!canExport_)
    throw Error("dma-buf export not supported by this Vulkan driver");
  bytes = (bytes + 4095) & ~std::size_t(4095);
  Buffer b = make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, UINT32_MAX, what, true);
  if (!b.buffer)
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what, true);
  if (!b.buffer)
    throw Error(std::string("out of GPU memory allocating ") + what);
  return b;
}

int Gpu::export_fd(const Buffer &b) {
  VkMemoryGetFdInfoKHR gi{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
  gi.memory = b.memory;
  gi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
  int fd = -1;
  check(getMemoryFd_(device_, &gi, &fd), "vkGetMemoryFdKHR");
  return fd;
}

Buffer Gpu::alloc_host(std::size_t bytes, const char *what) {
  bytes = (bytes + 255) & ~std::size_t(255);
  Buffer b = make(bytes,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                  UINT32_MAX, what);
  if (!b.buffer)
    b = make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             UINT32_MAX, what);
  if (!b.buffer)
    throw Error(std::string("out of host memory allocating ") + what);
  return b;
}

Buffer Gpu::alloc_sparse(std::size_t virtualBytes, const char *what) {
  Buffer b;
  b.size = virtualBytes;
  b.sparse = true;
  VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bci.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
  bci.size = virtualBytes;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), what);
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device_, b.buffer, &req);
  uint32_t t = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
  if (t == UINT32_MAX)
    t = find_memory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
  if (t == UINT32_MAX) {
    vkDestroyBuffer(device_, b.buffer, nullptr);
    throw Error(std::string("no device-local sparse memory type for ") + what);
  }
  b.sparseMemType = t;
  b.sparseTypeBits = req.memoryTypeBits;
  b.sparseAlign = req.alignment;
  VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  ai.buffer = b.buffer;
  b.address = vkGetBufferDeviceAddress(device_, &ai);
  return b;
}

void Gpu::bind_sparse_slices(Buffer &b, uint32_t nSlices, uint64_t sliceStride,
                             uint64_t oldOff, uint64_t newOff, const char *what) {
  if (!b.sparse || newOff <= oldOff)
    return;
  const uint64_t perSlice = newOff - oldOff;
  if ((sliceStride % b.sparseAlign) != 0 || (oldOff % b.sparseAlign) != 0 ||
      (perSlice % b.sparseAlign) != 0)
    throw Error(std::string("unaligned sparse bind for ") + what);
  const uint64_t slabBytes = uint64_t(nSlices) * perSlice;
  VkMemoryAllocateFlagsInfo mafi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  mafi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &mafi};
  mai.allocationSize = slabBytes;
  mai.memoryTypeIndex = b.sparseMemType;
  VkDeviceMemory slab = VK_NULL_HANDLE;
  VkResult ar = vkAllocateMemory(device_, &mai, nullptr, &slab);
  if (ar == VK_ERROR_OUT_OF_DEVICE_MEMORY || ar == VK_ERROR_OUT_OF_HOST_MEMORY) {
    // Device-local heap is full: on an APU the GTT (host-visible) heap is the same DRAM,
    // exactly like Gpu::alloc() falls back. Bind this slab from a host-visible type instead.
    uint32_t t = find_memory(b.sparseTypeBits,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (t != UINT32_MAX && t != b.sparseMemType) {
      mai.memoryTypeIndex = t;
      ar = vkAllocateMemory(device_, &mai, nullptr, &slab);
      if (ar == VK_SUCCESS)
        std::fprintf(stderr, "vk: %s: device-local heap full, slab of %.1f MiB bound from host-visible (GTT) memory\n",
                     what, double(slabBytes) / 1048576.0);
    }
  }
  check(ar, what);

  std::vector<VkSparseMemoryBind> binds(nSlices);
  for (uint32_t s = 0; s < nSlices; ++s) {
    binds[s].resourceOffset = uint64_t(s) * sliceStride + oldOff;
    binds[s].size = perSlice;
    binds[s].memory = slab;
    binds[s].memoryOffset = uint64_t(s) * perSlice;
    binds[s].flags = 0;
  }
  VkSparseBufferMemoryBindInfo bbi{};
  bbi.buffer = b.buffer;
  bbi.bindCount = nSlices;
  bbi.pBinds = binds.data();
  VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
  bsi.bufferBindCount = 1;
  bsi.pBufferBinds = &bbi;
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
  check(vkQueueBindSparse(queue_, 1, &bsi, fence_), "vkQueueBindSparse");
  check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  // Zero newly bound physical pages so uninitialized VRAM (e.g. NaNs) can never
  // enter WMMA tiles or readback paths.
  begin();
  for (uint32_t s = 0; s < nSlices; ++s)
    vkCmdFillBuffer(cmd_, b.buffer, uint64_t(s) * sliceStride + oldOff, perSlice, 0);
  submit_wait();
  b.sparseSlabs.push_back(slab);
  b.sparseRanges.emplace_back(oldOff, newOff);
  b.sparseCommitted += slabBytes;
  allocated_ += slabBytes;
}

uint64_t Gpu::unbind_sparse_tail(Buffer &b, uint32_t nSlices, uint64_t sliceStride, uint64_t keepOff) {
  if (!b.sparse)
    return 0;
  while (!b.sparseRanges.empty() && b.sparseRanges.back().first >= keepOff) {
    const auto [oldOff, newOff] = b.sparseRanges.back();
    const uint64_t perSlice = newOff - oldOff;
    std::vector<VkSparseMemoryBind> binds(nSlices);
    for (uint32_t s = 0; s < nSlices; ++s) {
      binds[s].resourceOffset = uint64_t(s) * sliceStride + oldOff;
      binds[s].size = perSlice;
      binds[s].memory = VK_NULL_HANDLE;  // unbind: the range becomes non-resident
      binds[s].memoryOffset = 0;
      binds[s].flags = 0;
    }
    VkSparseBufferMemoryBindInfo bbi{};
    bbi.buffer = b.buffer;
    bbi.bindCount = nSlices;
    bbi.pBinds = binds.data();
    VkBindSparseInfo bsi{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    bsi.bufferBindCount = 1;
    bsi.pBufferBinds = &bbi;
    check(vkQueueWaitIdle(queue_), "vkQueueWaitIdle");  // no work may still use the pages
    check(vkResetFences(device_, 1, &fence_), "vkResetFences");
    check(vkQueueBindSparse(queue_, 1, &bsi, fence_), "vkQueueBindSparse");
    check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    vkFreeMemory(device_, b.sparseSlabs.back(), nullptr);
    const uint64_t slabBytes = uint64_t(nSlices) * perSlice;
    b.sparseCommitted -= slabBytes;
    allocated_ -= slabBytes;
    b.sparseSlabs.pop_back();
    b.sparseRanges.pop_back();
  }
  return b.sparseRanges.empty() ? 0 : b.sparseRanges.back().second;
}

void Gpu::free(Buffer &b) {
  if (!b.buffer)
    return;
  if (b.map)
    vkUnmapMemory(device_, b.memory);
  vkDestroyBuffer(device_, b.buffer, nullptr);
  if (b.sparse) {
    for (auto m : b.sparseSlabs)
      vkFreeMemory(device_, m, nullptr);
    allocated_ -= b.sparseCommitted;
  } else {
    vkFreeMemory(device_, b.memory, nullptr);
    allocated_ -= b.size;
  }
  b = Buffer{};
}

void Gpu::begin() {
  if (recording_)
    throw Error("begin() while recording");
  cmd_ = cmdMain_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  vkCmdResetQueryPool(cmd_, timestamps_, 0, maxTimestamps);
  recording_ = true;
}

void Gpu::begin_aux() {
  if (recording_)
    throw Error("begin_aux() while recording");
  cmd_ = cmdAux_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  vkCmdResetQueryPool(cmd_, timestamps_, 0, maxTimestamps);
  recording_ = true;
}

void Gpu::submit_aux() {
  check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
  recording_ = false;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit(aux)");
}

void Gpu::begin_cont() {
  if (recording_)
    throw Error("begin_cont() while recording");
  cmd_ = cmdMain_;
  check(vkResetCommandBuffer(cmd_, 0), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
  recording_ = true;
  barrier();
}

void Gpu::submit() {
  check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
  recording_ = false;
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
}

void Gpu::wait() {
  check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  check(vkResetFences(device_, 1, &fence_), "vkResetFences");
}

void Gpu::submit_wait() {
  submit();
  wait();
}

void Gpu::barrier() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                     VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                     VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cmd_, &di);
}

void Gpu::host_barrier() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cmd_, &di);
}

void Gpu::copy(const Buffer &src, std::size_t so, const Buffer &dst, std::size_t dof, std::size_t n) {
  VkBufferCopy c{so, dof, n};
  vkCmdCopyBuffer(cmd_, src.buffer, dst.buffer, 1, &c);
}

void Gpu::upload(const Buffer &dst, std::size_t offset, const void *src, std::size_t n) {
  if (dst.map) {
    std::memcpy(static_cast<char *>(dst.map) + offset, src, n);
    return;
  }
  auto *p = static_cast<const char *>(src);
  while (n) {
    std::size_t step = std::min(n, staging_.size);
    std::memcpy(staging_.map, p, step);
    begin();
    copy(staging_, 0, dst, offset, step);
    submit_wait();
    p += step;
    offset += step;
    n -= step;
  }
}

void Gpu::upload_stage(const Buffer &dst, std::size_t offset, const void *src, std::size_t n) {
  if (dst.map) { // host-visible destination: direct memcpy, nothing to stage
    auto tD = std::chrono::steady_clock::now();
    std::memcpy(static_cast<char *>(dst.map) + offset, src, n);
    stageDirectNs_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - tD).count());
    return;
  }
  if (n >= staging_.size) { // larger than one staging slot: stream it directly
    upload_flush();
    auto tD = std::chrono::steady_clock::now();
    upload(dst, offset, src, n);
    stageDirectNs_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - tD).count());
    return;
  }
  // Flush when the staging buffer is full or the command buffer would carry
  // an excessive number of copy regions.
  if (stagedUsed_ + n > staging_.size || staged_.size() >= 4096)
    upload_flush();
  auto tCpu = std::chrono::steady_clock::now();
  std::memcpy(static_cast<char *>(staging_.map) + stagedUsed_, src, n);
  stageCpuNs_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - tCpu).count());
  staged_.push_back({stagedUsed_, dst, offset, n});
  stagedUsed_ += n;
}

void Gpu::upload_stage_fd(int fd, std::size_t fileOff, const Buffer &dst, std::size_t offset,
                          std::size_t n) {
  if (dst.map) { // host-visible destination: pread straight into the mapping
    auto tD = std::chrono::steady_clock::now();
    std::size_t done = 0;
    while (done < n) {
      ssize_t r = ::pread(fd, static_cast<char *>(dst.map) + offset + done, n - done,
                          off_t(fileOff + done));
      if (r <= 0)
        throw Error("upload_stage_fd: pread failed");
      done += std::size_t(r);
    }
    stageDirectNs_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - tD).count());
    return;
  }
  while (n) {
    std::size_t step = std::min(n, staging_.size);
    if (stagedUsed_ + step > staging_.size || staged_.size() >= 4096)
      upload_flush();
    stagedReads_.push_back({fd, fileOff, stagedUsed_, step});
    staged_.push_back({stagedUsed_, dst, offset, step});
    stagedUsed_ += step;
    offset += step;
    fileOff += step;
    n -= step;
  }
}

void Gpu::read_staged() {
  if (stagedReads_.empty())
    return;
  auto tCpu = std::chrono::steady_clock::now();
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  auto work = [&] {
    for (std::size_t i; !failed && (i = next++) < stagedReads_.size();) {
      const StagedRead &rd = stagedReads_[i];
      for (std::size_t done = 0; done < rd.n;) {
        ssize_t r = ::pread(rd.fd, static_cast<char *>(staging_.map) + rd.stagingOff + done,
                            rd.n - done, off_t(rd.fileOff + done));
        if (r <= 0) {
          failed = true;
          return;
        }
        done += std::size_t(r);
      }
    }
  };
  std::vector<std::thread> threads;
  threads.reserve(stagingReaders);
  try {
    for (std::size_t t = 1; t < std::min(stagingReaders, stagedReads_.size()); ++t)
      threads.emplace_back(work);
  } catch (const std::system_error &) { // no more threads: read with those that started
  }
  work();
  for (auto &t : threads) t.join();
  stagedReads_.clear();
  stageCpuNs_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - tCpu).count());
  if (failed) {
    staged_.clear(); // the staging buffer is incomplete: nothing of it may reach the GPU
    stagedUsed_ = 0;
    throw Error("upload_stage_fd: pread failed");
  }
}

void Gpu::upload_flush() {
  if (staged_.empty())
    return;
  read_staged();
  auto tGpu = std::chrono::steady_clock::now();
  begin();
  for (const auto &sc : staged_)
    copy(staging_, sc.stagingOff, sc.dst, sc.dstOff, sc.n);
  submit_wait();
  stageGpuNs_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - tGpu).count());
  stageFlushes_++;
  staged_.clear();
  stagedUsed_ = 0;
}

void Gpu::download(const Buffer &src, std::size_t offset, void *dst, std::size_t n) {
  if (src.map) {
    std::memcpy(dst, static_cast<const char *>(src.map) + offset, n);
    return;
  }
  auto *p = static_cast<char *>(dst);
  while (n) {
    std::size_t step = std::min(n, staging_.size);
    begin();
    copy(src, offset, staging_, 0, step);
    host_barrier();
    submit_wait();
    std::memcpy(p, staging_.map, step);
    p += step;
    offset += step;
    n -= step;
  }
}

void Gpu::fill_zero(const Buffer &dst) {
  begin();
  vkCmdFillBuffer(cmd_, dst.buffer, 0, VK_WHOLE_SIZE, 0);
  submit_wait();
}

void Gpu::fill_zero_slices(const Buffer &dst, uint32_t nSlices, uint64_t sliceStride,
                           uint64_t sliceBytes) {
  if (sliceBytes == 0)
    return;
  begin();
  for (uint32_t s = 0; s < nSlices; ++s)
    vkCmdFillBuffer(cmd_, dst.buffer, uint64_t(s) * sliceStride, sliceBytes, 0);
  submit_wait();
}

Pipeline Gpu::pipeline(const std::filesystem::path &spv, uint32_t pushBytes,
                       std::vector<uint32_t> specialization) {
  std::ifstream in(spv, std::ios::binary);
  if (!in)
    throw Error("cannot open shader " + spv.string());
  std::vector<char> code((std::istreambuf_iterator<char>(in)), {});
  VkShaderModuleCreateInfo sci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sci.codeSize = code.size();
  sci.pCode = reinterpret_cast<const uint32_t *>(code.data());
  VkShaderModule module;
  check(vkCreateShaderModule(device_, &sci, nullptr, &module), spv.c_str());
  modules_.push_back(module);

  int bucket = 0;
  while (bucket < 5 && layoutPush_[bucket] < pushBytes)
    ++bucket;
  if (bucket == 5 || !layouts_[bucket])
    throw Error("push constants too large for " + spv.string());

  std::vector<VkSpecializationMapEntry> entries;
  for (uint32_t i = 0; i < specialization.size(); ++i)
    entries.push_back({i, i * 4, 4});
  VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(),
                            specialization.size() * 4, specialization.data()};

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sub{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  sub.requiredSubgroupSize = 32;
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  bool wantIsa = hasExecProps_ && !dumpIsaFilter_.empty() &&
                 (dumpIsaFilter_ == "*" ||
                  spv.filename().string().find(dumpIsaFilter_) != std::string::npos);
  if (hasExecProps_ && (dumpStats_ || wantIsa)) {
    cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    if (wantIsa)
      cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
  }
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sub};
  cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = module;
  cpi.stage.pName = "main";
  cpi.stage.pSpecializationInfo = entries.empty() ? nullptr : &spec;
  cpi.layout = layouts_[bucket];
  Pipeline p;
  VkPipelineCache cache = (hasExecProps_ && (dumpStats_ || wantIsa)) ? VK_NULL_HANDLE : pipeCache_;
  check(vkCreateComputePipelines(device_, cache, 1, &cpi, nullptr, &p.pipeline),
        spv.c_str());
  pipelines_.push_back(p.pipeline);
  p.push = pushBytes;
  p.name = spv.filename().string();
  p.layout = layouts_[bucket];
  if (hasExecProps_ && (dumpStats_ || wantIsa))
    dump_pipeline_info(p.pipeline, p.name, specialization);
  return p;
}

void Gpu::dump_pipeline_info(VkPipeline pipe, const std::string &name,
                             const std::vector<uint32_t> &spec) const {
  if (!getExecProps_ || !getExecStats_)
    return;
  VkPipelineInfoKHR pi{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
  pi.pipeline = pipe;
  uint32_t ne = 0;
  if (getExecProps_(device_, &pi, &ne, nullptr) != VK_SUCCESS || ne == 0)
    return;
  std::vector<VkPipelineExecutablePropertiesKHR> props(
      ne, VkPipelineExecutablePropertiesKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
  if (getExecProps_(device_, &pi, &ne, props.data()) != VK_SUCCESS)
    return;
  std::string label = name;
  if (!spec.empty()) {
    label += "[";
    for (size_t i = 0; i < spec.size(); ++i) {
      if (i) label += ",";
      label += std::to_string(spec[i]);
    }
    label += "]";
  }
  for (uint32_t ei = 0; ei < ne; ++ei) {
    VkPipelineExecutableInfoKHR eiInfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    eiInfo.pipeline = pipe;
    eiInfo.executableIndex = ei;
    uint32_t ns = 0;
    if (getExecStats_(device_, &eiInfo, &ns, nullptr) == VK_SUCCESS && ns > 0) {
      std::vector<VkPipelineExecutableStatisticKHR> st(
          ns, VkPipelineExecutableStatisticKHR{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
      if (getExecStats_(device_, &eiInfo, &ns, st.data()) == VK_SUCCESS) {
        std::fprintf(stderr, "pipe-stats %-34s sg=%2u", label.c_str(), props[ei].subgroupSize);
        for (auto &s : st) {
          switch (s.format) {
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            std::fprintf(stderr, " | %s=%lld", s.name, static_cast<long long>(s.value.i64));
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            std::fprintf(stderr, " | %s=%llu", s.name, static_cast<unsigned long long>(s.value.u64));
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            std::fprintf(stderr, " | %s=%.2f", s.name, s.value.f64);
            break;
          case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            std::fprintf(stderr, " | %s=%u", s.name, s.value.b32);
            break;
          default:
            break;
          }
        }
        std::fprintf(stderr, "\n");
      }
    }
    bool wantIsa = !dumpIsaFilter_.empty() &&
                   (dumpIsaFilter_ == "*" || name.find(dumpIsaFilter_) != std::string::npos);
    if (wantIsa && getExecIRs_) {
      uint32_t nr = 0;
      if (getExecIRs_(device_, &eiInfo, &nr, nullptr) == VK_SUCCESS && nr > 0) {
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(
            nr, VkPipelineExecutableInternalRepresentationKHR{
                    VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        if (getExecIRs_(device_, &eiInfo, &nr, irs.data()) == VK_SUCCESS) {
          for (auto &r : irs) {
            if (!r.isText || r.dataSize == 0) continue;
            if (std::strstr(r.name, "Disassembly") == nullptr &&
                std::strstr(r.name, "Assembly") == nullptr && std::strstr(r.name, "ISA") == nullptr)
              continue;
            std::string buf(r.dataSize, '\0');
            r.pData = buf.data();
            if (getExecIRs_(device_, &eiInfo, &nr, irs.data()) == VK_SUCCESS) {
              std::fprintf(stderr, "=== ISA %s (%s) ===\n%s\n", label.c_str(), r.name, buf.c_str());
            }
            break;
          }
        }
      }
    }
  }
}

void Gpu::dispatch(const Pipeline &p, const void *push, uint32_t gx, uint32_t gy, uint32_t gz) {
  if (p.pipeline == VK_NULL_HANDLE)
    throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                p.name);
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push);
  vkCmdDispatch(cmd_, gx, gy, gz);
}

void Gpu::dispatch_indirect(const Pipeline &p, const void *push, const Buffer &buf,
                            std::size_t off) {
  if (p.pipeline == VK_NULL_HANDLE)
    throw Error("attempted dispatch of unavailable pipeline (requires cooperativeMatrix): " +
                p.name);
  vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
  vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push, push);
  vkCmdDispatchIndirect(cmd_, buf.buffer, off);
}

void Gpu::write_ts(uint32_t index) {
  vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps_, index);
}

std::vector<double> Gpu::read_ts(uint32_t count) {
  std::vector<uint64_t> raw(count);
  check(vkGetQueryPoolResults(device_, timestamps_, 0, count, count * 8, raw.data(), 8,
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
        "vkGetQueryPoolResults");
  std::vector<double> ns(count);
  for (uint32_t i = 0; i < count; ++i)
    ns[i] = double(raw[i] - raw[0]) * tsPeriod_;
  return ns;
}

} // namespace vk
