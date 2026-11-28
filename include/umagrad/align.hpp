#pragma once

#include "umagrad/status.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace umagrad {

/// @brief Alineación vectorial ARM64 NEON (128 bits = 16 bytes).
inline constexpr std::size_t kSimdAlignment = 16;

/// @brief Alineación a línea de caché L1/L2/SLC en Apple Silicon (128 bytes).
inline constexpr std::size_t kCacheLineAlignment = 128;

/// @brief Alineación mínima segura de offset para buffers constantes en Metal (256 bytes).
inline constexpr std::size_t kMetalBufferOffsetAlignment = 256;

/// @brief Alineación obligatoria a página física de Apple Silicon para mmap y UMA zero-copy (16 KiB).
inline constexpr std::size_t kPageAlignment = 16384;

/// @brief Ancho de simdgroup en GPUs Apple Silicon (32 hilos por simdgroup).
inline constexpr std::size_t kSimdGroupWidth = 32;

/// @brief Dimensión base de mosaico matricial para instrucciones `simdgroup_matrix` (8x8).
inline constexpr std::size_t kSimdMatrixTileDim = 8;

/// @brief Verifica si `value` es una potencia exacta de dos (> 0).
[[nodiscard]] constexpr bool is_power_of_two(std::size_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

/// @brief Verifica si un entero sin signo cumple la alineación indicada.
///
/// @param value Valor en bytes a verificar.
/// @param alignment Alineación requerida (debe ser potencia de dos).
/// @return `true` si `alignment` es potencia de dos y `value % alignment == 0`.
[[nodiscard]] constexpr bool is_aligned(std::size_t value, std::size_t alignment) noexcept {
    if (!is_power_of_two(alignment)) {
        return false;
    }
    return (value & (alignment - 1)) == 0;
}

/// @brief Verifica si un puntero de memoria cumple la alineación indicada.
///
/// @param ptr Dirección virtual a inspeccionar.
/// @param alignment Alineación requerida (debe ser potencia de dos).
/// @return `false` si `ptr == nullptr`, si `alignment` no es potencia de dos o si está desalineado.
[[nodiscard]] inline bool is_aligned_ptr(const void* ptr, std::size_t alignment) noexcept {
    if (ptr == nullptr || !is_power_of_two(alignment)) {
        return false;
    }
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    return (address & static_cast<std::uintptr_t>(alignment - 1)) == 0;
}

/// @brief Suma dos `std::size_t` detectando desbordamiento aritmético.
///
/// @return Resultado exacto o `ErrorCode::kOverflow`.
[[nodiscard]] constexpr Expected<std::size_t> checked_add(std::size_t a,
                                                          std::size_t b) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return Status::error(ErrorCode::kOverflow, "Desbordamiento en checked_add");
    }
    return a + b;
}

/// @brief Multiplica dos `std::size_t` detectando desbordamiento aritmético.
///
/// @return Resultado exacto o `ErrorCode::kOverflow`.
[[nodiscard]] constexpr Expected<std::size_t> checked_mul(std::size_t a,
                                                          std::size_t b) noexcept {
    if (a == 0 || b == 0) {
        return std::size_t{0};
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        return Status::error(ErrorCode::kOverflow, "Desbordamiento en checked_mul");
    }
    return a * b;
}

/// @brief Redondea `value` hacia arriba al siguiente múltiplo exacto de `alignment`.
///
/// @pre `alignment` debe ser potencia de dos.
/// @return Valor alineado o error (`kInvalidArgument` si `alignment` es inválido, `kOverflow` si desborda).
[[nodiscard]] constexpr Expected<std::size_t> align_up(std::size_t value,
                                                       std::size_t alignment) noexcept {
    if (!is_power_of_two(alignment)) {
        return Status::error(ErrorCode::kInvalidArgument,
                             "align_up requiere alineacion potencia de dos");
    }
    const std::size_t mask = alignment - 1;
    if (value > std::numeric_limits<std::size_t>::max() - mask) {
        return Status::error(ErrorCode::kOverflow, "Desbordamiento en align_up");
    }
    return (value + mask) & ~mask;
}

/// @brief Redondea `value` hacia abajo al múltiplo exacto anterior de `alignment`.
///
/// @pre `alignment` debe ser potencia de dos.
/// @return Valor alineado o `ErrorCode::kInvalidArgument`.
[[nodiscard]] constexpr Expected<std::size_t> align_down(std::size_t value,
                                                         std::size_t alignment) noexcept {
    if (!is_power_of_two(alignment)) {
        return Status::error(ErrorCode::kInvalidArgument,
                             "align_down requiere alineacion potencia de dos");
    }
    return value & ~(alignment - 1);
}

/// @brief Calcula el cociente entero redondeado hacia arriba sin riesgo de desbordamiento.
///
/// @pre `denominator > 0`.
/// @return `ceil(numerator / denominator)` o `ErrorCode::kInvalidArgument` si `denominator == 0`.
[[nodiscard]] constexpr Expected<std::size_t> ceil_div(std::size_t numerator,
                                                       std::size_t denominator) noexcept {
    if (denominator == 0) {
        return Status::error(ErrorCode::kInvalidArgument, "Division por cero en ceil_div");
    }
    if (numerator == 0) {
        return std::size_t{0};
    }
    return ((numerator - 1) / denominator) + 1;
}

}  // namespace umagrad

