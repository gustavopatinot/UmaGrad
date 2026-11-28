#pragma once

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <utility>

namespace umagrad {

/// @brief Códigos de error deterministas de UmaGrad (sin asignaciones dinámicas ni excepciones).
enum class ErrorCode : std::uint8_t {
    kOk = 0,
    kInvalidArgument = 1,
    kOutOfRange = 2,
    kOverflow = 3,
    kMisaligned = 4,
    kOutOfMemory = 5,
    kUnsupportedDType = 6,
    kIoError = 7,
    kMetalError = 8,
    kNotImplemented = 9,
    kInternalError = 10
};

/// @brief Traduce un ErrorCode a una cadena literal estática inmutable.
///
/// @param code Código de error a describir.
/// @return Puntero no nulo a literal C terminado en nulo.
[[nodiscard]] constexpr const char* to_string(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::kOk:
            return "OK";
        case ErrorCode::kInvalidArgument:
            return "INVALID_ARGUMENT";
        case ErrorCode::kOutOfRange:
            return "OUT_OF_RANGE";
        case ErrorCode::kOverflow:
            return "OVERFLOW";
        case ErrorCode::kMisaligned:
            return "MISALIGNED";
        case ErrorCode::kOutOfMemory:
            return "OUT_OF_MEMORY";
        case ErrorCode::kUnsupportedDType:
            return "UNSUPPORTED_DTYPE";
        case ErrorCode::kIoError:
            return "IO_ERROR";
        case ErrorCode::kMetalError:
            return "METAL_ERROR";
        case ErrorCode::kNotImplemented:
            return "NOT_IMPLEMENTED";
        case ErrorCode::kInternalError:
            return "INTERNAL_ERROR";
    }
    return "UNKNOWN_ERROR";
}

/// @brief Resultado ligero sin heap para operaciones que pueden fallar.
///
/// @note Propiedad de memoria: `message_` debe apuntar exclusivamente a una cadena con
///       duración de almacenamiento estática (literal C). No posee ni libera memoria.
class Status {
public:
    /// @brief Construye un estado exitoso (ErrorCode::kOk).
    constexpr Status() noexcept : code_(ErrorCode::kOk), message_("OK") {}

    /// @brief Fábrica explícita de estado exitoso.
    [[nodiscard]] static constexpr Status ok_status() noexcept { return Status(); }

    /// @brief Fábrica de estado de error con mensaje estático.
    ///
    /// @pre `code` debería ser distinto de `ErrorCode::kOk`. Si se pasa `kOk`, se normaliza
    ///      a `ErrorCode::kInternalError` para preservar la invariante de error.
    /// @param code Código de error.
    /// @param message Literal C con duración estática (si es nulo, se usa `to_string(code)`).
    [[nodiscard]] static constexpr Status error(ErrorCode code,
                                                const char* message = nullptr) noexcept {
        if (code == ErrorCode::kOk) {
            return Status(ErrorCode::kInternalError,
                          "Status::error invocado con ErrorCode::kOk");
        }
        return Status(code, message != nullptr ? message : to_string(code));
    }

    /// @brief Indica si la operación terminó sin error.
    [[nodiscard]] constexpr bool ok() const noexcept { return code_ == ErrorCode::kOk; }

    /// @brief Retorna el código de error asociado.
    [[nodiscard]] constexpr ErrorCode code() const noexcept { return code_; }

    /// @brief Retorna el mensaje diagnóstico (garantizado no nulo).
    [[nodiscard]] constexpr const char* message() const noexcept { return message_; }

private:
    constexpr Status(ErrorCode code, const char* message) noexcept
        : code_(code), message_(message) {}

    ErrorCode code_;
    const char* message_;
};

/// @brief Contenedor discriminado sin heap que aloja un valor `T` o un `Status` de error.
///
/// @tparam T Tipo de resultado (no puede ser referencia ni `Status`).
/// @note Soporta tipos triviales, copiables y solo-movibles (como descriptores `mmap` o buffers).
///       Complejidad espacial: `sizeof(T)` + metadato de estado, cero asignaciones en heap.
template <typename T>
class Expected {
public:
    static_assert(!std::is_reference_v<T>, "Expected<T> no soporta tipos de referencia.");
    static_assert(!std::is_same_v<std::remove_cv_t<T>, Status>,
                  "Expected<Status> no esta permitido; utilice Status directamente.");

    /// @brief Construye un Expected exitoso copiando `value`.
    constexpr Expected(const T& value) noexcept(std::is_nothrow_copy_constructible_v<T>)
        requires std::is_copy_constructible_v<T>
        : storage_(value), has_value_(true) {}

    /// @brief Construye un Expected exitoso moviendo `value`.
    constexpr Expected(T&& value) noexcept(std::is_nothrow_move_constructible_v<T>)
        requires std::is_move_constructible_v<T>
        : storage_(std::move(value)), has_value_(true) {}

    /// @brief Construye un Expected en estado de error.
    ///
    /// @post `has_value()` es `false` y `!status().ok()` siempre se cumple.
    constexpr Expected(Status error) noexcept
        : storage_(sanitize_error(error)), has_value_(false) {}

    /// @brief Constructor de copia (habilitado solo si `T` es copiable).
    constexpr Expected(const Expected& other) noexcept(std::is_nothrow_copy_constructible_v<T>)
        requires std::is_copy_constructible_v<T>
        : storage_(), has_value_(other.has_value_) {
        if (has_value_) {
            std::construct_at(std::addressof(storage_.value), other.storage_.value);
        } else {
            std::construct_at(std::addressof(storage_.error), other.storage_.error);
        }
    }

    /// @brief Constructor de movimiento (habilitado solo si `T` es movible).
    constexpr Expected(Expected&& other) noexcept(std::is_nothrow_move_constructible_v<T>)
        requires std::is_move_constructible_v<T>
        : storage_(), has_value_(other.has_value_) {
        if (has_value_) {
            std::construct_at(std::addressof(storage_.value), std::move(other.storage_.value));
        } else {
            std::construct_at(std::addressof(storage_.error), other.storage_.error);
        }
    }

    /// @brief Asignación por copia.
    constexpr Expected& operator=(const Expected& other) noexcept(
        std::is_nothrow_copy_constructible_v<T> && std::is_nothrow_copy_assignable_v<T>)
        requires(std::is_copy_constructible_v<T> && std::is_copy_assignable_v<T>)
    {
        if (this == &other) {
            return *this;
        }
        if (has_value_ && other.has_value_) {
            storage_.value = other.storage_.value;
        } else if (!has_value_ && !other.has_value_) {
            storage_.error = other.storage_.error;
        } else if (has_value_ && !other.has_value_) {
            std::destroy_at(std::addressof(storage_.value));
            std::construct_at(std::addressof(storage_.error), other.storage_.error);
            has_value_ = false;
        } else {
            std::destroy_at(std::addressof(storage_.error));
            std::construct_at(std::addressof(storage_.value), other.storage_.value);
            has_value_ = true;
        }
        return *this;
    }

    /// @brief Asignación por movimiento.
    constexpr Expected& operator=(Expected&& other) noexcept(
        std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>)
        requires(std::is_move_constructible_v<T> && std::is_move_assignable_v<T>)
    {
        if (this == &other) {
            return *this;
        }
        if (has_value_ && other.has_value_) {
            storage_.value = std::move(other.storage_.value);
        } else if (!has_value_ && !other.has_value_) {
            storage_.error = other.storage_.error;
        } else if (has_value_ && !other.has_value_) {
            std::destroy_at(std::addressof(storage_.value));
            std::construct_at(std::addressof(storage_.error), other.storage_.error);
            has_value_ = false;
        } else {
            std::destroy_at(std::addressof(storage_.error));
            std::construct_at(std::addressof(storage_.value), std::move(other.storage_.value));
            has_value_ = true;
        }
        return *this;
    }

    /// @brief Destruye únicamente el miembro activo de la unión.
    constexpr ~Expected() noexcept {
        if (has_value_) {
            std::destroy_at(std::addressof(storage_.value));
        } else {
            std::destroy_at(std::addressof(storage_.error));
        }
    }

    /// @brief Verdadero si contiene un valor válido `T`.
    [[nodiscard]] constexpr bool has_value() const noexcept { return has_value_; }

    /// @brief Alias semántico de `has_value()` alineado con `Status::ok()`.
    [[nodiscard]] constexpr bool ok() const noexcept { return has_value_; }

    /// @brief Retorna `Status::ok_status()` si contiene valor, o el error almacenado.
    [[nodiscard]] constexpr Status status() const noexcept {
        return has_value_ ? Status::ok_status() : storage_.error;
    }

    /// @brief Accede al valor contenido por referencia mutable.
    /// @pre `has_value()` debe ser verdadero; de lo contrario aborta de forma determinista.
    [[nodiscard]] constexpr T& value() & noexcept {
        if (!has_value_) {
            std::abort();
        }
        return storage_.value;
    }

    /// @brief Accede al valor contenido por referencia constante.
    /// @pre `has_value()` debe ser verdadero; de lo contrario aborta de forma determinista.
    [[nodiscard]] constexpr const T& value() const& noexcept {
        if (!has_value_) {
            std::abort();
        }
        return storage_.value;
    }

    /// @brief Extrae el valor contenido por movimiento.
    /// @pre `has_value()` debe ser verdadero; de lo contrario aborta de forma determinista.
    [[nodiscard]] constexpr T&& value() && noexcept {
        if (!has_value_) {
            std::abort();
        }
        return std::move(storage_.value);
    }

    /// @brief Retorna el valor almacenado o `fallback` si existe error.
    [[nodiscard]] constexpr T value_or(T fallback) const& noexcept(
        std::is_nothrow_copy_constructible_v<T> && std::is_nothrow_move_constructible_v<T>)
        requires std::is_copy_constructible_v<T>
    {
        return has_value_ ? storage_.value : std::move(fallback);
    }

    /// @brief Retorna el valor movido o `fallback` si existe error.
    [[nodiscard]] constexpr T value_or(T fallback) && noexcept(
        std::is_nothrow_move_constructible_v<T>)
        requires std::is_move_constructible_v<T>
    {
        return has_value_ ? std::move(storage_.value) : std::move(fallback);
    }

private:
    struct Empty {};

    union Storage {
        Empty empty;
        T value;
        Status error;

        constexpr Storage() noexcept : empty{} {}

        constexpr explicit Storage(const T& v) noexcept(std::is_nothrow_copy_constructible_v<T>)
            requires std::is_copy_constructible_v<T>
            : value(v) {}

        constexpr explicit Storage(T&& v) noexcept(std::is_nothrow_move_constructible_v<T>)
            requires std::is_move_constructible_v<T>
            : value(std::move(v)) {}

        constexpr explicit Storage(Status err) noexcept : error(err) {}

        constexpr ~Storage() noexcept {}
    };

    [[nodiscard]] static constexpr Status sanitize_error(Status err) noexcept {
        if (err.ok()) {
            return Status::error(ErrorCode::kInternalError,
                                 "Expected construido con Status::kOk");
        }
        return err;
    }

    Storage storage_;
    bool has_value_;
};

}  // namespace umagrad

