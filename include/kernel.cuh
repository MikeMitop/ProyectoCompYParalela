#ifndef KERNEL_CUH
#define KERNEL_CUH

#include "astrodynamics.h"
#include "integrator.h"

// Tamaño de bloque CUDA (256 hilos = 8 Warps de 32 hilos, óptimo para Ada Lovelace sm_89)
constexpr int CUDA_BLOCK_SIZE = 256;

#ifdef NO_CUDA

// ============================================================================
// MODO SOLO-CPU (NODOS TRABAJADORES ARM SIN GPU / COMPILACIÓN CON -DNO_CUDA)
// ============================================================================

inline void allocate_device_memory(const NBodySystem& /*sys*/) {}
inline void free_device_memory() {}
inline void copy_positions_H2D(const NBodySystem& /*sys*/) {}
inline void copy_accelerations_D2H(NBodySystem& /*sys*/, int /*start_idx*/ = 0, int /*count*/ = -1) {}

inline void compute_gravity_cuda(NBodySystem& sys, int start_idx = 0, int count = -1) {
    // Respaldo automático en CPU con OpenMP cuando se compila sin soporte CUDA
    compute_gravity_cpu(sys, 0.0, start_idx, count);
}

#else

// ============================================================================
// TAREA 3.1: GESTIÓN PERSISTENTE DE MEMORIA EN GPU (VRAM) Y PUENTE H2D / D2H
// ============================================================================

/**
 * Reserva de manera persistente los buffers SoA en la memoria global de la GPU (VRAM)
 * y transfiere por única vez el arreglo estático de masas `mass`.
 * Diseñado para ejecutarse una sola vez al inicio de la simulación y evitar la sobrecarga
 * de `cudaMalloc` dentro del bucle temporal Leapfrog.
 *
 * @param sys Sistema N-cuerpos alojado en el Host.
 */
void allocate_device_memory(const NBodySystem& sys);

/**
 * Libera los buffers persistentes alojados en la VRAM de la GPU al finalizar la simulación.
 */
void free_device_memory();

/**
 * Transfiere únicamente los vectores de posición actualizados (pos_x, pos_y, pos_z)
 * desde la RAM del Host hacia la VRAM del Device (Host-to-Device) en cada paso temporal.
 *
 * @param sys Sistema N-cuerpos con las posiciones actualizadas tras la fase Drift.
 */
void copy_positions_H2D(const NBodySystem& sys);

/**
 * Recupera los vectores de aceleración gravitacional recién calculados (acc_x, acc_y, acc_z)
 * desde la VRAM del Device hacia la RAM del Host (Device-to-Host) para el subdominio local.
 *
 * @param sys       Sistema N-cuerpos en el Host donde se escribirán las aceleraciones.
 * @param start_idx Índice inicial del subdominio asignado al nodo maestro (por defecto 0).
 * @param count     Cantidad de cuerpos calculados en la GPU (por defecto -1 = todos).
 */
void copy_accelerations_D2H(NBodySystem& sys, int start_idx = 0, int count = -1);

// ============================================================================
// TAREA 3.2: LANZADOR DEL MOTOR GRAVITACIONAL CUDA CON SHARED MEMORY TILING
// ============================================================================

/**
 * Despliega y ejecuta el kernel gravitacional O(N^2) con Shared Memory Tiling en la GPU
 * para el subdominio `[start_idx, start_idx + count)`.
 * Requiere haber invocado previamente `copy_positions_H2D(sys)` y posteriormente
 * `copy_accelerations_D2H(sys, start_idx, count)`.
 *
 * @param sys       Sistema N-cuerpos en disposición SoA.
 * @param start_idx Índice inicial de los cuerpos objetivo a evaluar en la GPU (por defecto 0).
 * @param count     Cantidad de cuerpos objetivo a evaluar (por defecto -1 = todos).
 */
void compute_gravity_cuda(NBodySystem& sys, int start_idx = 0, int count = -1);

#endif // NO_CUDA

#endif // KERNEL_CUH
