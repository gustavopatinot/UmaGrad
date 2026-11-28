#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace umagrad {

/// @brief Tamaño de página física de hardware exigido por UmaGrad en Apple Silicon (16 KiB).
inline constexpr std::size_t kApplePageSize = 16384;

/// @brief Tamaño de línea de caché estándar en procesadores Apple Silicon (128 bytes).
inline constexpr std::size_t kAppleCacheLineSize = 128;

/// @brief Longitud fija de los buffers de texto diagnóstico (sin asignaciones en heap).
inline constexpr std::size_t kHardwareNameCapacity = 128;

/// @brief Estado determinista retornado por la sonda de verificación de hardware.
enum class ProbeStatus : std::uint8_t {
    kOk = 0,
    kNoMetalDevice = 1,
    kNotUnifiedMemory = 2,
    kUnexpectedPageSize = 3,
    kSystemQueryFailed = 4
};

/// @brief Instantánea inmutable y sin asignaciones dinámicas de las capacidades del SoC.
///
/// @note Es un tipo trivialmente copiable que puede inspeccionarse antes de inicializar
///       cualquier arena de memoria o cola de comandos Metal.
struct HardwareCapabilities {
    /// @brief Resultado global de la auditoría de requisitos mínimos de hardware.
    ProbeStatus status = ProbeStatus::kSystemQueryFailed;

    /// @brief Tamaño real de página reportado por el kernel macOS (en bytes).
    std::size_t page_size_bytes = 0;

    /// @brief Memoria física unificada total instalada en el sistema (en bytes).
    std::uint64_t total_ram_bytes = 0;

    /// @brief Cuota recomendada por macOS para el conjunto de trabajo de la GPU (en bytes).
    std::uint64_t gpu_recommended_max_working_set_bytes = 0;

    /// @brief Memoria threadgroup máxima disponible por bloque en shaders Metal (en bytes).
    std::uint64_t gpu_max_threadgroup_memory_bytes = 0;

    /// @brief Tamaño máximo permitido para un único MTLBuffer (en bytes).
    std::uint64_t gpu_max_buffer_length_bytes = 0;

    /// @brief Verdadero únicamente si la GPU comparte memoria física unificada con la CPU.
    bool has_unified_memory = false;

    /// @brief Nombre de la GPU reportado por Metal, terminado en nulo.
    std::array<char, kHardwareNameCapacity> gpu_name{};

    /// @brief Identificador de marca de la CPU reportado por sysctl, terminado en nulo.
    std::array<char, kHardwareNameCapacity> cpu_brand{};
};

/// @brief Audita el hardware local y verifica las invariantes base de UmaGrad.
///
/// @pre El binario debe ejecutarse en macOS con Metal.framework y Foundation.framework enlazados.
/// @post No crea estado global persistente, no reserva buffers GPU y no realiza asignaciones en heap.
/// @return Estructura HardwareCapabilities con métricas reales y su ProbeStatus asociado.
[[nodiscard]] HardwareCapabilities probe_apple_silicon() noexcept;

/// @brief Traduce un código ProbeStatus a una representación textual inmutable.
///
/// @param status Código de estado a describir.
/// @return Literal C terminado en nulo (garantizado no nulo).
[[nodiscard]] const char* to_string(ProbeStatus status) noexcept;

}  // namespace umagrad

