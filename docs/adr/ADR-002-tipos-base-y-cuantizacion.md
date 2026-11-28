# ADR-002: Manejo determinista de errores, aritmética segura y cuantización nativa en `DType`

- **Estado:** Aceptado
- **Fecha:** 2026-11-27
- **Ámbito:** Capa base `include/umagrad/` (`status.hpp`, `align.hpp`, `dtype.hpp`).

## Contexto

UmaGrad operará con punteros crudos sobre Memoria Unificada (UMA), mapeos `mmap` de archivos binarios grandes y bloques cuantizados que serán leídos directamente por NEON y shaders Metal. En este nivel, un desbordamiento silencioso en cálculos de tamaño (`size_t`), una dirección desalineada o una excepción C++ no controlada puede provocar corrupción de memoria, caídas del driver gráfico o costos ocultos de *stack unwinding*.

## Decisión

1. **Cero excepciones y cero *heap* en propagación de errores (`Status` / `Expected<T>`):** Toda operación falible retorna un `Status` (código `ErrorCode` + literal estático inmutable) o un `Expected<T>` implementado mediante unión discriminada sin asignaciones dinámicas y compatible con tipos solo-movibles (*move-only*) como manejadores de `mmap` y buffers Metal.
2. **Aritmética verificada obligatoria (`align.hpp`):** Toda suma, multiplicación, división por techo o redondeo a página (`16,384` bytes) y línea de caché (`128` bytes) se realiza mediante primitivas con detección explícita de desbordamiento (`checked_add`, `checked_mul`, `align_up`, `ceil_div`).
3. **Cuantización por bloques como ciudadano de primera clase (`dtype.hpp`):** Los formatos empaquetados `Q8_0`, `Q4_0` y `Q4_1` se definen en el mismo nivel ontológico que `F32`, `F16` y `BF16`, con bloques de **32 elementos** que coinciden 1:1 con el ancho del *simdgroup* de 32 hilos en las GPUs de Apple Silicon.
4. **Invariante estricta de divisibilidad por bloque:** `compute_storage_bytes` rechaza de forma determinista cualquier conteo de elementos no divisible por el tamaño de bloque en tipos cuantizados, evitando truncamientos o lecturas fuera de límites en GPU.

## Alternativas descartadas

- **Excepciones C++ (`std::runtime_error`):** Descartadas por introducir trayectorias implícitas de control, asignaciones dinámicas de mensajes y sobrecarga en rutas de bajo nivel.
- **Tratar la cuantización solo como metadato externo en capas altas:** Descartada porque el motor debe conocer el tamaño exacto de bloques desde la capa de memoria y el descriptor de `Tensor`.

## Consecuencias

- **Positivas:** Contratos verificables en tiempo de compilación (`constexpr`), seguridad estricta frente a *integer overflow* en cálculos de buffers y soporte nativo para tipos cuantizados desde el primer peldaño.
- **Negativas:** Las llamadas falibles requieren inspección explícita del resultado (`ok()` / `has_value()`), aumentando ligeramente la verbosidad a cambio de predictibilidad total.

