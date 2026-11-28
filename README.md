# UmaGrad

Motor minimalista de tensores, grafos perezosos y cómputo cuantizado en **C++20 + Objective-C++ / Metal**, diseñado exclusivamente para la **Memoria Unificada (UMA)** y páginas físicas de **16 KiB** de Apple Silicon.

## Filosofía y no-objetivos

UmaGrad elimina el impuesto de portabilidad de los frameworks multiplataforma para obtener control determinista al byte sobre chips serie M:

- **Solo Apple Silicon (`arm64` / macOS):** Sin soporte para x86, CUDA, ROCm ni Vulkan.
- **Cero copias host-device:** CPU y GPU operan sobre las mismas direcciones físicas en UMA.
- **Alineación física estricta:** Memoria y archivos mapeados (`mmap`) alineados a páginas de `16,384` bytes y líneas de caché de `128` bytes.
- **Sin excepciones ocultas en rutas críticas:** Todo error se propaga mediante estados deterministas.

## Estado actual de construcción

| Peldaño | Descripción | Estado |
|---|---|---|
| Peldaño 0 | Estructura del repositorio, ADR-001, configuración estricta de Xcode y sonda de hardware | En progreso |
| Peldaño 1 | Tipos base, `Status`/`Expected` y constantes de silicio | Pendiente |
| Peldaño 2 | Arena UMA, `mmap` 16 KiB y buffers Metal *zero-copy* | Pendiente |
| Peldaño 3 | Descriptor `Tensor`, vistas por *strides* y layouts 8×8 | Pendiente |
| Peldaño 4 | Oráculo CPU escalar y kernels NEON/AMX | Pendiente |
| Peldaño 5 | Ejecutor Metal base y paridad CPU vs. GPU | Pendiente |
| Peldaño 6 | Grafo perezoso (DAG), IR minimalista y Autograd | Pendiente |
| Peldaño 7 | Compilador JIT a MSL y cuantización nativa en registros | Pendiente |

## Estructura del proyecto

```text
├── docs/adr/               # Registros de Decisiones de Arquitectura (ADR)
├── include/umagrad/        # Encabezados públicos C++20 con contratos formales
├── src/
│   ├── core/               # Tensor, IR, DAG y Autograd
│   ├── memory/             # Arena estática UMA y mmap alineado a 16 KiB
│   ├── compiler/           # Fusión de grafos y emisor JIT MSL
│   └── backend/
│       ├── cpu/            # Oráculo escalar, NEON y AMX
│       └── metal/          # Frontera Objective-C++ aislada y shaders .metal
├── tests/                  # Pruebas unitarias, paridad numérica y auditoría UMA
└── benchmarks/             # Mediciones reproducibles de latencia, RSS y GB/s
```
