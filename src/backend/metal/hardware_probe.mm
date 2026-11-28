#if !__has_feature(objc_arc)
#error "UmaGrad requiere Objective-C Automatic Reference Counting (CLANG_ENABLE_OBJC_ARC = YES)."
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "umagrad/hardware_probe.hpp"

#include <cstdio>
#include <sys/sysctl.h>
#include <unistd.h>

namespace umagrad {

namespace {

/// @brief Copia una cadena C de forma segura en un arreglo de tamaño fijo garantizando terminador nulo.
void copy_cstr_safe(std::array<char, kHardwareNameCapacity>& dst, const char* src) noexcept {
    dst.fill('\0');
    if (src == nullptr) {
        return;
    }
    std::snprintf(dst.data(), dst.size(), "%s", src);
}

/// @brief Consulta una métrica entera de 64 bits vía sysctlbyname.
[[nodiscard]] bool query_uint64_sysctl(const char* name, std::uint64_t& out_value) noexcept {
    std::uint64_t value = 0;
    std::size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) {
        return false;
    }
    out_value = value;
    return true;
}

/// @brief Consulta una cadena de texto del kernel vía sysctlbyname en buffer fijo.
[[nodiscard]] bool query_string_sysctl(const char* name,
                                       std::array<char, kHardwareNameCapacity>& out_buffer) noexcept {
    out_buffer.fill('\0');
    std::size_t size = out_buffer.size() - 1;
    if (sysctlbyname(name, out_buffer.data(), &size, nullptr, 0) != 0) {
        out_buffer.fill('\0');
        return false;
    }
    out_buffer.back() = '\0';
    return true;
}

}  // namespace

HardwareCapabilities probe_apple_silicon() noexcept {
    HardwareCapabilities caps{};

    const long raw_page_size = sysconf(_SC_PAGESIZE);
    if (raw_page_size <= 0) {
        caps.status = ProbeStatus::kSystemQueryFailed;
        return caps;
    }
    caps.page_size_bytes = static_cast<std::size_t>(raw_page_size);

    if (!query_uint64_sysctl("hw.memsize", caps.total_ram_bytes)) {
        caps.status = ProbeStatus::kSystemQueryFailed;
        return caps;
    }

    if (!query_string_sysctl("machdep.cpu.brand_string", caps.cpu_brand)) {
        copy_cstr_safe(caps.cpu_brand, "Apple Silicon CPU (desconocida)");
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            caps.status = ProbeStatus::kNoMetalDevice;
            return caps;
        }

        caps.has_unified_memory = (device.hasUnifiedMemory == YES);
        caps.gpu_recommended_max_working_set_bytes =
            static_cast<std::uint64_t>(device.recommendedMaxWorkingSetSize);
        caps.gpu_max_threadgroup_memory_bytes =
            static_cast<std::uint64_t>(device.maxThreadgroupMemoryLength);
        caps.gpu_max_buffer_length_bytes =
            static_cast<std::uint64_t>(device.maxBufferLength);

        NSString* name = device.name;
        if (name != nil) {
            copy_cstr_safe(caps.gpu_name, [name UTF8String]);
        } else {
            copy_cstr_safe(caps.gpu_name, "Apple Metal GPU (sin nombre)");
        }
    }

    if (caps.page_size_bytes != kApplePageSize) {
        caps.status = ProbeStatus::kUnexpectedPageSize;
        return caps;
    }

    if (!caps.has_unified_memory) {
        caps.status = ProbeStatus::kNotUnifiedMemory;
        return caps;
    }

    caps.status = ProbeStatus::kOk;
    return caps;
}

const char* to_string(ProbeStatus status) noexcept {
    switch (status) {
        case ProbeStatus::kOk:
            return "OK";
        case ProbeStatus::kNoMetalDevice:
            return "NO_METAL_DEVICE";
        case ProbeStatus::kNotUnifiedMemory:
            return "NOT_UNIFIED_MEMORY";
        case ProbeStatus::kUnexpectedPageSize:
            return "UNEXPECTED_PAGE_SIZE";
        case ProbeStatus::kSystemQueryFailed:
            return "SYSTEM_QUERY_FAILED";
    }
    return "UNKNOWN_STATUS";
}

}  // namespace umagrad

