#include "../include/kernel.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// Macro de verificación estricta de errores de la API de CUDA
#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err = (call);                                                        \
        if (err != cudaSuccess) {                                                        \
            std::fprintf(stderr, "[CUDA Error] %s en %s:%d -> %s\n",                     \
                         #call, __FILE__, __LINE__, cudaGetErrorString(err));            \
            std::exit(EXIT_FAILURE);                                                     \
        }                                                                                \
    } while (0)

namespace {
    // ========================================================================
    // ESTADO PERSISTENTE EN VRAM (Evita realojar memoria en cada paso dt)
    // ========================================================================
    struct DeviceBuffers {
        bool initialized = false;
        int num_bodies   = 0;

        double* d_mass  = nullptr;
        double* d_pos_x = nullptr;
        double* d_pos_y = nullptr;
        double* d_pos_z = nullptr;
        double* d_acc_x = nullptr;
        double* d_acc_y = nullptr;
        double* d_acc_z = nullptr;
    };

    DeviceBuffers g_dev;
} // namespace

// ============================================================================
// TAREA 3.2: KERNEL CUDA DE N-CUERPOS CON SHARED MEMORY TILING
// ============================================================================

// ## [PARALELISMO - CUDA]: Cada hilo de la cuadrícula (Grid) se asigna a un único cuerpo
// receptor `i` para calcular su aceleración gravitacional neta en paralelo masivo SIMT.
// Para romper el cuello de botella de ancho de banda de la VRAM global, los hilos de un mismo
// bloque colaboran cargando por turnos baldosas (tiles) de `CUDA_BLOCK_SIZE` cuerpos fuente `j`
// en la memoria compartida L1 (`__shared__`), reduciendo los accesos a memoria global en un factor de 256x.
__global__ void compute_gravity_tiled_kernel(
    const double* __restrict__ d_mass,
    const double* __restrict__ d_px,
    const double* __restrict__ d_py,
    const double* __restrict__ d_pz,
    double* __restrict__ d_ax,
    double* __restrict__ d_ay,
    double* __restrict__ d_az,
    int total_bodies,
    int start_idx,
    int end_idx,
    double G_const,
    double eps2
) {
    // ## [PARALELISMO - CUDA]: Declaración de buffers de memoria compartida ultrarrápida (L1/Shared)
    // alojados directamente en el Streaming Multiprocessor (SM) de la arquitectura Ada Lovelace (sm_89).
    __shared__ double sh_px[CUDA_BLOCK_SIZE];
    __shared__ double sh_py[CUDA_BLOCK_SIZE];
    __shared__ double sh_pz[CUDA_BLOCK_SIZE];
    __shared__ double sh_mass[CUDA_BLOCK_SIZE];

    const int tid = threadIdx.x;
    // Índice global del cuerpo receptor `i` dentro del subdominio asignado a la GPU
    const int i = start_idx + blockIdx.x * blockDim.x + tid;
    const bool active_body = (i < end_idx);

    // Registro local de la posición del cuerpo `i` (lectura coalescente desde VRAM)
    double xi = 0.0;
    double yi = 0.0;
    double zi = 0.0;
    if (active_body) {
        xi = d_px[i];
        yi = d_py[i];
        zi = d_pz[i];
    }

    // Acumuladores de aceleración en registros de 64 bits privados del hilo
    double ax_acc = 0.0;
    double ay_acc = 0.0;
    double az_acc = 0.0;

    // Número total de baldosas (tiles) necesarias para cubrir los N cuerpos del sistema
    const int num_tiles = (total_bodies + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE;

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int j_idx = tile * CUDA_BLOCK_SIZE + tid;

        // ## [PARALELISMO - CUDA]: Carga colaborativa y coalescente: cada hilo `tid` del bloque
        // transfiere exactamente un cuerpo fuente `j_idx` desde la VRAM global hacia la memoria
        // compartida. Si `j_idx` excede `total_bodies` en la última baldosa, se rellena con masa 0.0
        // para que su contribución gravitacional sea nula sin introducir ramificaciones condicionales.
        if (j_idx < total_bodies) {
            sh_px[tid]   = d_px[j_idx];
            sh_py[tid]   = d_py[j_idx];
            sh_pz[tid]   = d_pz[j_idx];
            sh_mass[tid] = d_mass[j_idx];
        } else {
            sh_px[tid]   = 0.0;
            sh_py[tid]   = 0.0;
            sh_pz[tid]   = 0.0;
            sh_mass[tid] = 0.0;
        }

        // ## [PARALELISMO - CUDA]: Barrera de sincronización obligatoria a nivel de bloque.
        // Garantiza que los 256 hilos hayan terminado de escribir en `__shared__` antes de
        // comenzar a leer las posiciones y masas de la baldosa actual.
        __syncthreads();

        if (active_body) {
            // ## [PARALELISMO - CUDA]: Evaluación de las 256 interacciones gravitacionales de la baldosa
            // leyendo exclusivamente desde la memoria compartida L1 (latencia ~20-30 ciclos vs ~400 en VRAM).
            #pragma unroll 8
            for (int k = 0; k < CUDA_BLOCK_SIZE; ++k) {
                const double dx = sh_px[k] - xi;
                const double dy = sh_py[k] - yi;
                const double dz = sh_pz[k] - zi;

                // Distancia al cuadrado con suavizado (eps2 > 0 evita singularidades cuando i == j)
                const double dist_sq = (dx * dx) + (dy * dy) + (dz * dz) + eps2;
                // Intrínseca de hardware `rsqrt` para calcular 1.0 / sqrt(dist_sq)
                const double inv_dist = rsqrt(dist_sq);
                const double inv_dist_cube = inv_dist * inv_dist * inv_dist;

                const double s = sh_mass[k] * inv_dist_cube;

                ax_acc += dx * s;
                ay_acc += dy * s;
                az_acc += dz * s;
            }
        }

        // ## [PARALELISMO - CUDA]: Segunda barrera de sincronización obligatoria.
        // Impide que hilos rápidos sobrescriban la memoria compartida en la siguiente iteración
        // `tile + 1` mientras otros warps del bloque aún están leyendo la baldosa actual.
        __syncthreads();
    }

    // Escritura coalescente del resultado final en la VRAM global
    if (active_body) {
        d_ax[i] = G_const * ax_acc;
        d_ay[i] = G_const * ay_acc;
        d_az[i] = G_const * az_acc;
    }
}

// ============================================================================
// TAREA 3.1: IMPLEMENTACIÓN DE LA GESTIÓN PERSISTENTE DE VRAM Y TRANSFERENCIAS
// ============================================================================

void allocate_device_memory(const NBodySystem& sys) {
    if (g_dev.initialized && g_dev.num_bodies == sys.num_bodies) {
        return;
    }
    if (g_dev.initialized) {
        free_device_memory();
    }

    const int n = sys.num_bodies;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(double);

    // ## [PARALELISMO - CUDA]: Reserva única y estática en VRAM de los arreglos SoA.
    // Evita invocar `cudaMalloc` dentro del ciclo de integración temporal, protegiendo el presupuesto
    // de 6 GB de VRAM de la RTX 4050 y eliminando latencias del driver de NVIDIA en tiempo de ejecución.
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&g_dev.d_mass),  bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&g_dev.d_pos_x), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&g_dev.d_pos_y), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&g_dev.d_pos_z), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&g_dev.d_acc_x), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&g_dev.d_acc_y), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&g_dev.d_acc_z), bytes));

    // Las masas son invariantes en el tiempo: se transfieren a la GPU una sola vez al inicio
    CUDA_CHECK(cudaMemcpy(g_dev.d_mass, sys.mass, bytes, cudaMemcpyHostToDevice));

    g_dev.num_bodies  = n;
    g_dev.initialized = true;
}

void free_device_memory() {
    if (!g_dev.initialized) {
        return;
    }

    CUDA_CHECK(cudaFree(g_dev.d_mass));
    CUDA_CHECK(cudaFree(g_dev.d_pos_x));
    CUDA_CHECK(cudaFree(g_dev.d_pos_y));
    CUDA_CHECK(cudaFree(g_dev.d_pos_z));
    CUDA_CHECK(cudaFree(g_dev.d_acc_x));
    CUDA_CHECK(cudaFree(g_dev.d_acc_y));
    CUDA_CHECK(cudaFree(g_dev.d_acc_z));

    g_dev = DeviceBuffers{};
}

void copy_positions_H2D(const NBodySystem& sys) {
    if (!g_dev.initialized || g_dev.num_bodies != sys.num_bodies) {
        allocate_device_memory(sys);
    }

    const std::size_t bytes = static_cast<std::size_t>(sys.num_bodies) * sizeof(double);

    // ## [PARALELISMO - CUDA]: Transferencia selectiva Host-to-Device (H2D) por el bus PCIe.
    // Gracias al diseño SoA, solo se copian los 3 arreglos contiguos de posición (pos_x, pos_y, pos_z),
    // omitiendo velocidades y masas para minimizar el tráfico de datos en cada paso Leapfrog.
    CUDA_CHECK(cudaMemcpy(g_dev.d_pos_x, sys.pos_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_dev.d_pos_y, sys.pos_y, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_dev.d_pos_z, sys.pos_z, bytes, cudaMemcpyHostToDevice));
}

void copy_accelerations_D2H(NBodySystem& sys, int start_idx, int count) {
    const int active_count = (count < 0) ? (sys.num_bodies - start_idx) : count;
    if (active_count <= 0) return;

    const std::size_t bytes = static_cast<std::size_t>(active_count) * sizeof(double);

    // ## [PARALELISMO - CUDA]: Transferencia selectiva Device-to-Host (D2H) desde VRAM a RAM.
    // Solo se descargan las aceleraciones del subdominio calculado por el Nodo Maestro `[start_idx, start_idx + count)`.
    CUDA_CHECK(cudaMemcpy(sys.acc_x + start_idx, g_dev.d_acc_x + start_idx, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sys.acc_y + start_idx, g_dev.d_acc_y + start_idx, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sys.acc_z + start_idx, g_dev.d_acc_z + start_idx, bytes, cudaMemcpyDeviceToHost));
}

void compute_gravity_cuda(NBodySystem& sys, int start_idx, int count) {
    if (!g_dev.initialized || g_dev.num_bodies != sys.num_bodies) {
        allocate_device_memory(sys);
    }

    const int total_bodies = sys.num_bodies;
    const int active_count = (count < 0) ? (total_bodies - start_idx) : count;
    if (active_count <= 0) return;

    const int end_idx = start_idx + active_count;

    // Dimensionamiento de la cuadrícula CUDA (Grid / Block) para el subdominio local
    const dim3 block_dim(CUDA_BLOCK_SIZE);
    const dim3 grid_dim((active_count + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE);

    // ## [PARALELISMO - CUDA]: Lanzamiento del kernel gravitacional con Shared Memory Tiling en la GPU.
    // Se despliegan `grid_dim.x * 256` hilos organizados en bloques que colaboran en caché L1.
    compute_gravity_tiled_kernel<<<grid_dim, block_dim>>>(
        g_dev.d_mass,
        g_dev.d_pos_x,
        g_dev.d_pos_y,
        g_dev.d_pos_z,
        g_dev.d_acc_x,
        g_dev.d_acc_y,
        g_dev.d_acc_z,
        total_bodies,
        start_idx,
        end_idx,
        AstroConstants::G,
        AstroConstants::SOFTENING_EPS2
    );

    CUDA_CHECK(cudaGetLastError());
}
