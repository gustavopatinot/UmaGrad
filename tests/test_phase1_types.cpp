#include "umagrad/align.hpp"
#include "umagrad/dtype.hpp"
#include "umagrad/hardware_probe.hpp"
#include "umagrad/status.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>

#if !defined(__aarch64__)
#error "UmaGrad debe compilarse de forma nativa para arquitectura arm64 (Apple Silicon)."
#endif

// ============================================================================
// Verificaciones en tiempo de compilacion (constexpr + static_assert)
// ============================================================================

static_assert(umagrad::kPageAlignment == umagrad::kApplePageSize,
              "kPageAlignment debe coincidir con kApplePageSize (16,384 bytes).");
static_assert(umagrad::kCacheLineAlignment == umagrad::kAppleCacheLineSize,
              "kCacheLineAlignment debe coincidir con kAppleCacheLineSize (128 bytes).");
static_assert(umagrad::is_power_of_two(umagrad::kSimdAlignment));
static_assert(umagrad::is_power_of_two(umagrad::kCacheLineAlignment));
static_assert(umagrad::is_power_of_two(umagrad::kMetalBufferOffsetAlignment));
static_assert(umagrad::is_power_of_two(umagrad::kPageAlignment));
static_assert(!umagrad::is_power_of_two(0));
static_assert(!umagrad::is_power_of_two(3));
static_assert(!umagrad::is_power_of_two(16385));

static_assert(umagrad::align_up(1, umagrad::kPageAlignment).value() == 16384);
static_assert(umagrad::align_up(16384, umagrad::kPageAlignment).value() == 16384);
static_assert(umagrad::align_up(16385, umagrad::kPageAlignment).value() == 32768);
static_assert(umagrad::align_down(32767, umagrad::kPageAlignment).value() == 16384);
static_assert(umagrad::ceil_div(100, 32).value() == 4);
static_assert(umagrad::compute_storage_bytes(umagrad::DType::kF32, 1024).value() == 4096);
static_assert(umagrad::compute_storage_bytes(umagrad::DType::kQ4_0, 32).value() == 18);
static_assert(umagrad::compute_storage_bytes(umagrad::DType::kQ4_1, 32).value() == 20);
static_assert(umagrad::compute_storage_bytes(umagrad::DType::kQ8_0, 64).value() == 68);
static_assert(!umagrad::compute_storage_bytes(umagrad::DType::kQ4_0, 31).ok());

namespace {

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

/// @brief Tipo solo-movible con trazabilidad exacta de construcciones y destrucciones.
struct MoveOnlyResource {
    inline static int live_instances = 0;
    inline static int move_constructions = 0;

    int handle = -1;

    explicit MoveOnlyResource(int id) noexcept : handle(id) { ++live_instances; }
    MoveOnlyResource(const MoveOnlyResource&) = delete;
    MoveOnlyResource& operator=(const MoveOnlyResource&) = delete;

    MoveOnlyResource(MoveOnlyResource&& other) noexcept : handle(other.handle) {
        other.handle = -1;
        ++live_instances;
        ++move_constructions;
    }

    MoveOnlyResource& operator=(MoveOnlyResource&& other) noexcept {
        if (this != &other) {
            handle = other.handle;
            other.handle = -1;
        }
        return *this;
    }

    ~MoveOnlyResource() noexcept { --live_instances; }
};

/// @brief Tipo copiable no trivial para auditar transiciones valor <-> error en Expected<T>.
struct CopyableTracker {
    inline static int live_instances = 0;

    int tag = 0;

    explicit CopyableTracker(int t) noexcept : tag(t) { ++live_instances; }
    CopyableTracker(const CopyableTracker& other) noexcept : tag(other.tag) { ++live_instances; }
    CopyableTracker(CopyableTracker&& other) noexcept : tag(other.tag) {
        other.tag = -1;
        ++live_instances;
    }
    CopyableTracker& operator=(const CopyableTracker& other) noexcept = default;
    CopyableTracker& operator=(CopyableTracker&& other) noexcept = default;
    ~CopyableTracker() noexcept { --live_instances; }
};

void test_status_and_expected(TestRunner& runner) noexcept {
    std::printf("\n[1/3] Probando Status y Expected<T>...\n");

    const auto ok = umagrad::Status::ok_status();
    runner.expect(ok.ok() && ok.code() == umagrad::ErrorCode::kOk,
                  "Status::ok_status() retorna kOk");

    const auto err = umagrad::Status::error(umagrad::ErrorCode::kMisaligned, "Puntero desalineado");
    runner.expect(!err.ok() && err.code() == umagrad::ErrorCode::kMisaligned,
                  "Status::error() preserva codigo y mensaje");

    const auto sanitized = umagrad::Status::error(umagrad::ErrorCode::kOk);
    runner.expect(!sanitized.ok() && sanitized.code() == umagrad::ErrorCode::kInternalError,
                  "Status::error(kOk) se normaliza a kInternalError");

    const umagrad::Expected<int> expected_ok(42);
    runner.expect(expected_ok.has_value() && expected_ok.ok() && expected_ok.value() == 42,
                  "Expected<int> almacena y expone valor correctamente");
    runner.expect(expected_ok.status().ok(),
                  "Expected<int>::status() retorna kOk cuando tiene valor");

    const umagrad::Expected<int> expected_err(
        umagrad::Status::error(umagrad::ErrorCode::kOutOfMemory, "Arena llena"));
    runner.expect(!expected_err.has_value() &&
                      expected_err.status().code() == umagrad::ErrorCode::kOutOfMemory,
                  "Expected<int> almacena error sin asignaciones dinamicas");
    runner.expect(expected_err.value_or(99) == 99,
                  "Expected<int>::value_or() retorna fallback cuando hay error");

    const umagrad::Expected<int> bad_status_expected(umagrad::Status::ok_status());
    runner.expect(!bad_status_expected.has_value() &&
                      bad_status_expected.status().code() == umagrad::ErrorCode::kInternalError,
                  "Expected(Status::ok_status()) mantiene invariante de error interno");

    // Auditoria de ciclo de vida con tipo solo-movible
    MoveOnlyResource::live_instances = 0;
    MoveOnlyResource::move_constructions = 0;
    {
        umagrad::Expected<MoveOnlyResource> res(MoveOnlyResource(77));
        runner.expect(res.ok() && res.value().handle == 77,
                      "Expected<MoveOnlyResource> soporta tipos solo-movibles");

        umagrad::Expected<MoveOnlyResource> moved(std::move(res));
        runner.expect(moved.ok() && moved.value().handle == 77,
                      "Movimiento entre Expected<MoveOnlyResource> transfiere propiedad");

        moved = umagrad::Status::error(umagrad::ErrorCode::kIoError, "Fallo simulado");
        runner.expect(!moved.ok() && moved.status().code() == umagrad::ErrorCode::kIoError,
                      "Transicion valor -> error destruye el recurso activo");
    }
    runner.expect(MoveOnlyResource::live_instances == 0,
                  "Cero fugas de ciclo de vida en Expected<MoveOnlyResource>");

    // Auditoria de transiciones con tipo copiable
    CopyableTracker::live_instances = 0;
    {
        umagrad::Expected<CopyableTracker> a(CopyableTracker(10));
        umagrad::Expected<CopyableTracker> b(
            umagrad::Status::error(umagrad::ErrorCode::kOutOfRange, "Indice invalido"));
        b = a;
        runner.expect(b.ok() && b.value().tag == 10,
                      "Transicion error -> valor por copia construye T limpiamente");
        a = umagrad::Expected<CopyableTracker>(
            umagrad::Status::error(umagrad::ErrorCode::kOverflow, "Overflow"));
        runner.expect(!a.ok() && a.status().code() == umagrad::ErrorCode::kOverflow,
                      "Transicion valor -> error por movimiento actualiza estado");
    }
    runner.expect(CopyableTracker::live_instances == 0,
                  "Cero fugas de ciclo de vida en Expected<CopyableTracker>");
}

void test_alignment_and_checked_math(TestRunner& runner) noexcept {
    std::printf("\n[2/3] Probando alineacion 128 B / 16 KiB y aritmetica segura...\n");

    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    const auto add_ok = umagrad::checked_add(16384, 128);
    runner.expect(add_ok.ok() && add_ok.value() == 16512, "checked_add normal correcto");

    const auto add_ovf = umagrad::checked_add(kMax, 1);
    runner.expect(!add_ovf.ok() && add_ovf.status().code() == umagrad::ErrorCode::kOverflow,
                  "checked_add detecta overflow en SIZE_MAX + 1");

    const auto mul_zero = umagrad::checked_mul(kMax, 0);
    runner.expect(mul_zero.ok() && mul_zero.value() == 0, "checked_mul(SIZE_MAX, 0) == 0");

    const auto mul_ovf = umagrad::checked_mul(kMax / 2 + 1, 2);
    runner.expect(!mul_ovf.ok() && mul_ovf.status().code() == umagrad::ErrorCode::kOverflow,
                  "checked_mul detecta overflow al duplicar > SIZE_MAX/2");

    const auto up_zero = umagrad::align_up(0, umagrad::kPageAlignment);
    runner.expect(up_zero.ok() && up_zero.value() == 0, "align_up(0, 16 KiB) == 0");

    const auto up_page = umagrad::align_up(129, umagrad::kCacheLineAlignment);
    runner.expect(up_page.ok() && up_page.value() == 256, "align_up(129, 128 B) == 256");

    const auto up_bad_align = umagrad::align_up(100, 192);
    runner.expect(!up_bad_align.ok() &&
                      up_bad_align.status().code() == umagrad::ErrorCode::kInvalidArgument,
                  "align_up rechaza alineacion que no es potencia de dos");

    const auto up_ovf = umagrad::align_up(kMax, umagrad::kPageAlignment);
    runner.expect(!up_ovf.ok() && up_ovf.status().code() == umagrad::ErrorCode::kOverflow,
                  "align_up detecta overflow cerca de SIZE_MAX");

    const auto cdiv_zero = umagrad::ceil_div(10, 0);
    runner.expect(!cdiv_zero.ok() &&
                      cdiv_zero.status().code() == umagrad::ErrorCode::kInvalidArgument,
                  "ceil_div rechaza division por cero");

    const auto cdiv_max = umagrad::ceil_div(kMax, 1);
    runner.expect(cdiv_max.ok() && cdiv_max.value() == kMax,
                  "ceil_div(SIZE_MAX, 1) no desborda");

    alignas(umagrad::kCacheLineAlignment) std::uint8_t cache_aligned_buf[128]{};
    runner.expect(umagrad::is_aligned_ptr(cache_aligned_buf, umagrad::kCacheLineAlignment),
                  "is_aligned_ptr confirma alineacion de 128 B en buffer alineado");
    runner.expect(!umagrad::is_aligned_ptr(cache_aligned_buf + 1, umagrad::kCacheLineAlignment),
                  "is_aligned_ptr detecta puntero desplazado 1 byte");
    runner.expect(!umagrad::is_aligned_ptr(nullptr, umagrad::kPageAlignment),
                  "is_aligned_ptr rechaza nullptr de forma segura");
}

void test_dtypes_and_quantization(TestRunner& runner) noexcept {
    std::printf("\n[3/3] Probando DType nativo y bloques cuantizados...\n");

    const auto f16_info = umagrad::dtype_info(umagrad::DType::kF16);
    runner.expect(f16_info.ok() && f16_info.value().block_bytes == 2 &&
                      f16_info.value().is_floating && !f16_info.value().is_quantized,
                  "DType::kF16 reporta metadatos exactos");

    const auto q4_0_info = umagrad::dtype_info(umagrad::DType::kQ4_0);
    runner.expect(q4_0_info.ok() && q4_0_info.value().block_elements == 32 &&
                      q4_0_info.value().block_bytes == 18 && q4_0_info.value().is_quantized,
                  "DType::kQ4_0 reporta 32 elementos (1 simdgroup) y 18 bytes/bloque");

    const auto q4_1_info = umagrad::dtype_info(umagrad::DType::kQ4_1);
    runner.expect(q4_1_info.ok() && q4_1_info.value().block_bytes == 20,
                  "DType::kQ4_1 reporta 20 bytes/bloque");

    // Simulacion de un tensor de 3,000,000,000 parametros en Q4_0 (3B)
    constexpr std::size_t kThreeBillion = 3'000'000'000ULL;
    const auto q4_3b_bytes = umagrad::compute_storage_bytes(umagrad::DType::kQ4_0, kThreeBillion);
    runner.expect(q4_3b_bytes.ok() && q4_3b_bytes.value() == 1'687'500'000ULL,
                  "3B parametros en Q4_0 ocupan exactamente 1,687,500,000 bytes (~1.57 GiB)");

    const auto q4_aligned =
        umagrad::compute_aligned_storage_bytes(umagrad::DType::kQ4_0, 1024, umagrad::kPageAlignment);
    runner.expect(q4_aligned.ok() && q4_aligned.value() == umagrad::kPageAlignment &&
                      umagrad::is_aligned(q4_aligned.value(), umagrad::kPageAlignment),
                  "compute_aligned_storage_bytes redondea 1024 elementos Q4_0 a 1 pagina (16 KiB)");

    const auto bad_multiple = umagrad::compute_storage_bytes(umagrad::DType::kQ8_0, 50);
    runner.expect(!bad_multiple.ok() &&
                      bad_multiple.status().code() == umagrad::ErrorCode::kInvalidArgument,
                  "compute_storage_bytes rechaza 50 elementos en Q8_0 (no multiplo de 32)");

    const auto invalid_dt = static_cast<umagrad::DType>(250);
    runner.expect(!umagrad::is_valid_dtype(invalid_dt) &&
                      !umagrad::dtype_info(invalid_dt).ok() &&
                      umagrad::dtype_info(invalid_dt).status().code() ==
                          umagrad::ErrorCode::kUnsupportedDType,
                  "DType corrupto es rechazado deterministamente con kUnsupportedDType");

    constexpr std::size_t kHugeElements = std::numeric_limits<std::size_t>::max();
    const auto storage_ovf = umagrad::compute_storage_bytes(umagrad::DType::kF32, kHugeElements);
    runner.expect(!storage_ovf.ok() &&
                      storage_ovf.status().code() == umagrad::ErrorCode::kOverflow,
                  "compute_storage_bytes detecta overflow en tamanos extremos");
}

}  // namespace

int main() {
    std::printf("============================================================\n");
    std::printf(" UmaGrad — Peldaño 1: Tipos Base, Alineacion y Cuantizacion\n");
    std::printf("============================================================\n");

    TestRunner runner;
    test_status_and_expected(runner);
    test_alignment_and_checked_math(runner);
    test_dtypes_and_quantization(runner);

    std::printf("\n------------------------------------------------------------\n");
    std::printf("Resumen Peldaño 1: %d pasadas, %d fallidas\n", runner.passed, runner.failed);
    std::printf("============================================================\n");

    return (runner.failed == 0) ? 0 : 1;
}

