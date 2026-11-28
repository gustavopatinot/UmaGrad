#include "umagrad/hardware_probe.hpp"

#include <cstdint>
#include <cstdio>

#if !defined(__aarch64__)
#error "UmaGrad debe compilarse de forma nativa para arquitectura arm64 (Apple Silicon)."
#endif

namespace {

constexpr double kBytesPerMiB = 1024.0 * 1024.0;
constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void expect(bool condition, const char* description) noexcept {
        if (condition) {
            ++passed;
            std::printf("  [PASS] %s\n", description);
        } else {
            ++failed;
            std::printf("  [FAIL] %s\n", description);
        }
    }
};

}  // namespace

int main() {
    std::printf("============================================================\n");
    std::printf(" UmaGrad — Peldaño 0: Auditoría de Silicio y Entorno Xcode\n");
    std::printf("============================================================\n");

    const umagrad::HardwareCapabilities caps = umagrad::probe_apple_silicon();

    std::printf("Estado de sonda       : %s\n", umagrad::to_string(caps.status));
    std::printf("CPU                   : %s\n", caps.cpu_brand.data());
    std::printf("GPU Metal             : %s\n", caps.gpu_name.data());
    std::printf("Memoria Unificada     : %s\n", caps.has_unified_memory ? "SI (UMA)" : "NO");
    std::printf("Página física OS      : %zu bytes\n", caps.page_size_bytes);
    std::printf("RAM física total      : %.2f GiB (%llu bytes)\n",
                static_cast<double>(caps.total_ram_bytes) / kBytesPerGiB,
                static_cast<unsigned long long>(caps.total_ram_bytes));
    std::printf("Working set GPU rec.  : %.2f GiB (%llu bytes)\n",
                static_cast<double>(caps.gpu_recommended_max_working_set_bytes) / kBytesPerGiB,
                static_cast<unsigned long long>(caps.gpu_recommended_max_working_set_bytes));
    std::printf("Buffer Metal máximo   : %.2f GiB\n",
                static_cast<double>(caps.gpu_max_buffer_length_bytes) / kBytesPerGiB);
    std::printf("Memoria threadgroup   : %.1f KiB (%llu bytes)\n",
                static_cast<double>(caps.gpu_max_threadgroup_memory_bytes) / 1024.0,
                static_cast<unsigned long long>(caps.gpu_max_threadgroup_memory_bytes));
    std::printf("------------------------------------------------------------\n");

    TestRunner runner;
    runner.expect(caps.status == umagrad::ProbeStatus::kOk,
                  "probe_apple_silicon() retorna ProbeStatus::kOk");
    runner.expect(caps.page_size_bytes == umagrad::kApplePageSize,
                  "Tamaño de página física exactamente igual a 16,384 bytes");
    runner.expect(caps.has_unified_memory,
                  "Dispositivo Metal confirma Memoria Unificada (UMA)");
    runner.expect(caps.total_ram_bytes > 0,
                  "RAM física reportada es mayor que cero");
    runner.expect(caps.gpu_recommended_max_working_set_bytes > 0,
                  "Cuota working set recomendada de GPU es mayor que cero");
    runner.expect(caps.gpu_max_threadgroup_memory_bytes >= 16384,
                  "Memoria threadgroup de GPU es al menos 16 KiB");
    runner.expect(caps.gpu_max_buffer_length_bytes >= static_cast<std::uint64_t>(256 * kBytesPerMiB),
                  "Longitud máxima de MTLBuffer es al menos 256 MiB");

    std::printf("------------------------------------------------------------\n");
    std::printf("Resumen Peldaño 0: %d pasadas, %d fallidas\n", runner.passed, runner.failed);
    std::printf("============================================================\n");

    return (runner.failed == 0) ? 0 : 1;
}
