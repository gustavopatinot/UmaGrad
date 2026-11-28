#pragma once

#include "umagrad/align.hpp"
#include "umagrad/status.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace umagrad {

/// @brief Número de elementos por bloque en los formatos cuantizados nativos de UmaGrad.
///        Coincide 1:1 con el ancho del simdgroup de Apple Silicon (32 hilos).
inline constexpr std::size_t kQuantBlockElements = 32;

/// @brief Bloque cuantizado simétrico de 8 bits (32 elementos = 34 bytes).
///        Layout: escala FP16 (2 bytes) + 32 pesos int8 (32 bytes).
struct BlockQ8_0 {
    std::uint16_t scale_f16;
    std::int8_t quants[kQuantBlockElements];
};

/// @brief Bloque cuantizado simétrico de 4 bits (32 elementos = 18 bytes).
///        Layout: escala FP16 (2 bytes) + 16 bytes empaquetados (2 nibbles por byte).
struct BlockQ4_0 {
    std::uint16_t scale_f16;
    std::uint8_t quants[kQuantBlockElements / 2];
};

/// @brief Bloque cuantizado afín de 4 bits (32 elementos = 20 bytes, múltiplo de 4 bytes).
///        Layout: escala FP16 (2 bytes) + mínimo FP16 (2 bytes) + 16 bytes empaquetados.
struct BlockQ4_1 {
    std::uint16_t scale_f16;
    std::uint16_t min_f16;
    std::uint8_t quants[kQuantBlockElements / 2];
};

static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 debe ocupar exactamente 34 bytes sin padding.");
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 debe ocupar exactamente 18 bytes sin padding.");
static_assert(sizeof(BlockQ4_1) == 20, "BlockQ4_1 debe ocupar exactamente 20 bytes sin padding.");
static_assert(std::is_trivially_copyable_v<BlockQ8_0> && std::is_standard_layout_v<BlockQ8_0>);
static_assert(std::is_trivially_copyable_v<BlockQ4_0> && std::is_standard_layout_v<BlockQ4_0>);
static_assert(std::is_trivially_copyable_v<BlockQ4_1> && std::is_standard_layout_v<BlockQ4_1>);

/// @brief Tipos de dato nativos del motor, integrando precisión flotante, entera y cuantizada.
enum class DType : std::uint8_t {
    kF32 = 0,
    kF16 = 1,
    kBF16 = 2,
    kI32 = 3,
    kI8 = 4,
    kU8 = 5,
    kQ8_0 = 6,
    kQ4_0 = 7,
    kQ4_1 = 8
};

/// @brief Descriptores estáticos de almacenamiento y semántica para un DType.
struct DTypeInfo {
    DType dtype;
    const char* name;
    std::size_t block_elements;
    std::size_t block_bytes;
    std::size_t alignment;
    bool is_floating;
    bool is_integer;
    bool is_quantized;
};

/// @brief Determina si un valor de DType pertenece al conjunto oficial soportado.
[[nodiscard]] constexpr bool is_valid_dtype(DType dtype) noexcept {
    switch (dtype) {
        case DType::kF32:
        case DType::kF16:
        case DType::kBF16:
        case DType::kI32:
        case DType::kI8:
        case DType::kU8:
        case DType::kQ8_0:
        case DType::kQ4_0:
        case DType::kQ4_1:
            return true;
    }
    return false;
}

/// @brief Retorna el descriptor técnico completo para un DType válido.
///
/// @param dtype Tipo de dato a consultar.
/// @return `DTypeInfo` exacto o `ErrorCode::kUnsupportedDType` si el enum está corrupto.
[[nodiscard]] constexpr Expected<DTypeInfo> dtype_info(DType dtype) noexcept {
    switch (dtype) {
        case DType::kF32:
            return DTypeInfo{DType::kF32, "f32", 1, 4, 4, true, false, false};
        case DType::kF16:
            return DTypeInfo{DType::kF16, "f16", 1, 2, 2, true, false, false};
        case DType::kBF16:
            return DTypeInfo{DType::kBF16, "bf16", 1, 2, 2, true, false, false};
        case DType::kI32:
            return DTypeInfo{DType::kI32, "i32", 1, 4, 4, false, true, false};
        case DType::kI8:
            return DTypeInfo{DType::kI8, "i8", 1, 1, 1, false, true, false};
        case DType::kU8:
            return DTypeInfo{DType::kU8, "u8", 1, 1, 1, false, true, false};
        case DType::kQ8_0:
            return DTypeInfo{DType::kQ8_0, "q8_0", kQuantBlockElements, sizeof(BlockQ8_0),
                             alignof(BlockQ8_0), false, false, true};
        case DType::kQ4_0:
            return DTypeInfo{DType::kQ4_0, "q4_0", kQuantBlockElements, sizeof(BlockQ4_0),
                             alignof(BlockQ4_0), false, false, true};
        case DType::kQ4_1:
            return DTypeInfo{DType::kQ4_1, "q4_1", kQuantBlockElements, sizeof(BlockQ4_1),
                             alignof(BlockQ4_1), false, false, true};
    }
    return Status::error(ErrorCode::kUnsupportedDType, "DType desconocido o no soportado");
}

/// @brief Traduce un DType a su nombre canónico corto.
[[nodiscard]] constexpr const char* to_string(DType dtype) noexcept {
    const auto info = dtype_info(dtype);
    return info.ok() ? info.value().name : "unknown_dtype";
}

/// @brief Calcula el número exacto de bytes necesarios para almacenar `num_elements` elementos.
///
/// @pre Para tipos cuantizados por bloque (`block_elements > 1`), `num_elements` debe ser
///      múltiplo exacto de `block_elements`.
/// @post Protege contra desbordamiento aritmético mediante `checked_mul`.
/// @return Bytes exactos de almacenamiento o error (`kUnsupportedDType`, `kInvalidArgument`, `kOverflow`).
[[nodiscard]] constexpr Expected<std::size_t> compute_storage_bytes(
    DType dtype, std::size_t num_elements) noexcept {
    const auto info_or = dtype_info(dtype);
    if (!info_or.ok()) {
        return info_or.status();
    }
    const DTypeInfo info = info_or.value();
    if (num_elements == 0) {
        return std::size_t{0};
    }
    if (num_elements % info.block_elements != 0) {
        return Status::error(
            ErrorCode::kInvalidArgument,
            "num_elements debe ser multiplo exacto de block_elements para tipos cuantizados");
    }
    const std::size_t num_blocks = num_elements / info.block_elements;
    return checked_mul(num_blocks, info.block_bytes);
}

/// @brief Calcula los bytes de almacenamiento redondeados hacia arriba a una alineación de hardware.
///
/// @param dtype Tipo de dato del tensor.
/// @param num_elements Número total de elementos lógicos.
/// @param alignment Alineación en bytes (por defecto, página de 16 KiB de Apple Silicon).
/// @return Bytes alineados listos para reserva en `UmaArena` o `MTLBuffer`, o error determinista.
[[nodiscard]] constexpr Expected<std::size_t> compute_aligned_storage_bytes(
    DType dtype, std::size_t num_elements, std::size_t alignment = kPageAlignment) noexcept {
    const auto raw_bytes = compute_storage_bytes(dtype, num_elements);
    if (!raw_bytes.ok()) {
        return raw_bytes.status();
    }
    return align_up(raw_bytes.value(), alignment);
}

}  // namespace umagrad

