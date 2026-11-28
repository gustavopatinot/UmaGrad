# ADR-001: Arquitectura base de UmaGrad (C++20 + Frontera Objective-C++ + UMA 16 KiB)

- **Estado:** Aceptado
- **Fecha:** 2026-11-27
- **Ámbito:** Lenguajes, frontera con Metal, políticas de memoria y disciplina de ingeniería.

## Contexto

UmaGrad es una librería minimalista de tensores y diferenciación automática diseñada únicamente para Apple Silicon y construida íntegramente en Xcode. El diseño prioriza control exacto sobre la memoria física unificada, cero copias entre CPU y GPU, compilación directa en Xcode sin dependencias externas y verificabilidad rigurosa de cada capa.

## Decisión

1. **Núcleo en C++20 puro:** Toda la lógica de tipos, tensores, vistas por *strides*, grafo perezoso, autograd, planificador de memoria y compilador JIT se implementa en C++20 estándar sin librerías externas.
2. **Frontera Metal aislada en Objective-C++ (`.mm`):** La comunicación con `Metal.framework` y `Foundation.framework` queda encapsulada en `src/backend/metal/` detrás de encabezados C++20 puros en `include/umagrad/`. Ningún encabezado público puede importar `<Metal/Metal.h>` ni `<Foundation/Foundation.h>`.
3. **ARC obligatorio en la frontera `.mm`:** Todos los archivos `.mm` se compilan con `CLANG_ENABLE_OBJC_ARC = YES` y envuelven sus interacciones con el driver en bloques `@autoreleasepool` explícitos.
4. **Invariantes de hardware verificadas en arranque:** UmaGrad exige arquitectura nativa `arm64`, tamaño real de página física de `16,384` bytes y dispositivo Metal con `hasUnifiedMemory == YES`.
5. **Compilación estricta y sanitizadores:** Todo el código propio compila con `-Wall -Wextra -Werror`. El esquema `Debug` mantiene activos Address Sanitizer (ASan), Undefined Behavior Sanitizer (UBSan) y Metal API Validation.
6. **Construcción bottom-up con oráculo:** Cada peldaño se valida mediante pruebas automatizadas antes de avanzar al siguiente.

## Alternativas descartadas

- **`metal-cpp`:** Descartada para evitar incorporar y mantener manualmente encabezados de puente externos en el repositorio cuando Xcode ofrece soporte nativo de primera clase para Objective-C++.
- **Swift como lenguaje del núcleo:** Descartada para conservar control determinista sobre la disposición en memoria, `mmap`, alineación manual, punteros crudos y futura portabilidad del núcleo C++20 a una C-ABI mínima.

## Consecuencias

- **Positivas:** Cero dependencias de terceros, integración directa con los perfiladores de GPU y sanitizadores de Xcode, y separación estricta entre lógica matemática y driver gráfico.
- **Negativas:** Requiere mantener una frontera explícita entre tipos C++ y objetos Objective-C, y el proyecto no compilará en hardware no Apple Silicon.
