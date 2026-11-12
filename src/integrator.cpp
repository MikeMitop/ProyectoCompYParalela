#include "../include/integrator.h"

#include <cmath>
#include <omp.h>

// ============================================================================
// TAREA 2.1: FASES KICK Y DRIFT DEL INTEGRADOR SIMPLÉCTICO LEAPFROG
// ============================================================================

void update_velocity_half_step(
    NBodySystem& sys,
    double dt,
    int start_idx,
    int count
) {
    const int end_idx = (count < 0) ? sys.num_bodies : (start_idx + count);
    const double half_dt = 0.5 * dt;

    // Punteros locales __restrict__ para garantizar al compilador ausencia de aliasing
    // sobre los arreglos contiguos del diseño Structure of Arrays (SoA)
    double* __restrict__ vx = sys.vel_x;
    double* __restrict__ vy = sys.vel_y;
    double* __restrict__ vz = sys.vel_z;
    const double* __restrict__ ax = sys.acc_x;
    const double* __restrict__ ay = sys.acc_y;
    const double* __restrict__ az = sys.acc_z;

    // ## [PARALELISMO - OPENMP]: Se dividen las iteraciones del bucle Fase 1 (Kick de medio paso)
    // entre los hilos lógicos de la CPU y se fuerza la vectorización SIMD (AVX/NEON) sobre los
    // arreglos contiguos SoA, ya que cada cuerpo i se actualiza de forma independiente sin
    // dependencias de datos (Operación FMA: v = v + a * dt/2).
    #pragma omp parallel for simd schedule(static)
    for (int i = start_idx; i < end_idx; ++i) {
        vx[i] += ax[i] * half_dt;
        vy[i] += ay[i] * half_dt;
        vz[i] += az[i] * half_dt;
    }
}

void update_position_full_step(
    NBodySystem& sys,
    double dt,
    int start_idx,
    int count
) {
    const int end_idx = (count < 0) ? sys.num_bodies : (start_idx + count);

    double* __restrict__ px = sys.pos_x;
    double* __restrict__ py = sys.pos_y;
    double* __restrict__ pz = sys.pos_z;
    const double* __restrict__ vx = sys.vel_x;
    const double* __restrict__ vy = sys.vel_y;
    const double* __restrict__ vz = sys.vel_z;

    // ## [PARALELISMO - OPENMP]: Se paraleliza y vectoriza con SIMD la Fase 2 (Drift de posición
    // a paso completo) repartiendo bloques contiguos de asteroides entre los núcleos de la CPU.
    // La disposición SoA permite cargar múltiples coordenadas x, y, z en un solo ciclo de caché L1.
    #pragma omp parallel for simd schedule(static)
    for (int i = start_idx; i < end_idx; ++i) {
        px[i] += vx[i] * dt;
        py[i] += vy[i] * dt;
        pz[i] += vz[i] * dt;
    }
}

void update_velocity_final_step(
    NBodySystem& sys,
    double dt,
    int start_idx,
    int count
) {
    const int end_idx = (count < 0) ? sys.num_bodies : (start_idx + count);
    const double half_dt = 0.5 * dt;

    double* __restrict__ vx = sys.vel_x;
    double* __restrict__ vy = sys.vel_y;
    double* __restrict__ vz = sys.vel_z;
    const double* __restrict__ ax = sys.acc_x;
    const double* __restrict__ ay = sys.acc_y;
    const double* __restrict__ az = sys.acc_z;

    // ## [PARALELISMO - OPENMP]: Se ejecuta el Kick final (Fase 4) en paralelo multihilo + SIMD
    // para completar el avance temporal de velocidad v(t + dt) usando las nuevas aceleraciones
    // gravitacionales a(t + dt), preservando la naturaleza simpléctica (conservación de energía).
    #pragma omp parallel for simd schedule(static)
    for (int i = start_idx; i < end_idx; ++i) {
        vx[i] += ax[i] * half_dt;
        vy[i] += ay[i] * half_dt;
        vz[i] += az[i] * half_dt;
    }
}

// ============================================================================
// TAREA 2.2: MOTOR FÍSICO GRAVITACIONAL O(N^2) EN CPU (NODOS TRABAJADORES ARM)
// ============================================================================

void compute_gravity_cpu(
    NBodySystem& sys,
    double dt,
    int start_idx,
    int count
) {
    (void)dt; // Parámetro de interfaz uniforme del integrador
    const int total_bodies = sys.num_bodies;
    const int end_idx = (count < 0) ? total_bodies : (start_idx + count);

    const double G_const = AstroConstants::G;
    const double eps2    = AstroConstants::SOFTENING_EPS2;

    const double* __restrict__ mass = sys.mass;
    const double* __restrict__ px   = sys.pos_x;
    const double* __restrict__ py   = sys.pos_y;
    const double* __restrict__ pz   = sys.pos_z;

    double* __restrict__ ax_out = sys.acc_x;
    double* __restrict__ ay_out = sys.acc_y;
    double* __restrict__ az_out = sys.acc_z;

    // ## [PARALELISMO - OPENMP]: Se paraleliza el bucle externo O(N^2) repartiendo los cuerpos
    // objetivo `i` entre los hilos físicos/lógicos del procesador (ej. núcleos ARM Ampere en la nube).
    // Cada hilo es dueño exclusivo de la escritura en `acc_x[i]`, `acc_y[i]` y `acc_z[i]`,
    // eliminando condiciones de carrera (race conditions) y falsos compartidos (false sharing).
    #pragma omp parallel for schedule(static)
    for (int i = start_idx; i < end_idx; ++i) {
        // Anclaje en registros escalares del cuerpo receptor `i` para evitar tráfico a RAM en el bucle interno
        const double xi = px[i];
        const double yi = py[i];
        const double zi = pz[i];

        double ax_acc = 0.0;
        double ay_acc = 0.0;
        double az_acc = 0.0;

        // ## [PARALELISMO - OPENMP]: Se vectoriza el bucle interno de interacciones con `#pragma omp simd`
        // y cláusula `reduction` sobre los acumuladores en registros. Al sumar el parámetro de suavizado
        // `eps2` (epsilon^2 > 0), cuando i == j el numerador (dx, dy, dz) es exactamente 0.0 y el
        // denominador es eps^3 != 0, eliminando saltos condicionales `if (i != j)` que romperían el pipeline SIMD.
        #pragma omp simd reduction(+:ax_acc, ay_acc, az_acc)
        for (int j = 0; j < total_bodies; ++j) {
            const double dx = px[j] - xi;
            const double dy = py[j] - yi;
            const double dz = pz[j] - zi;

            // Distancia al cuadrado suavizada: r_ij^2 + epsilon^2
            const double dist_sq = (dx * dx) + (dy * dy) + (dz * dz) + eps2;
            const double inv_dist = 1.0 / std::sqrt(dist_sq);
            const double inv_dist_cube = inv_dist * inv_dist * inv_dist;

            // Factor escalar gravitacional de la fuente j: m_j / (r_ij^2 + eps^2)^(3/2)
            const double s = mass[j] * inv_dist_cube;

            ax_acc += dx * s;
            ay_acc += dy * s;
            az_acc += dz * s;
        }

        // Factorización algebraica de la constante G fuera de la sumatoria (ahorra 3*N multiplicaciones por cuerpo)
        ax_out[i] = G_const * ax_acc;
        ay_out[i] = G_const * ay_acc;
        az_out[i] = G_const * az_acc;
    }
}

#ifndef NO_CUDA
// ============================================================================
// SÍMBOLOS DÉBILES (WEAK SYMBOLS) DE RESPALDO PARA COMPILACIÓN EN NODOS ARM SIN GPU
// ============================================================================
// Si se enlaza con `src/kernel.o` (Nodo Maestro con nvcc), las definiciones fuertes de CUDA
// reemplazan automáticamente estos símbolos. Si se compila omitiendo `src/kernel.cu` en un
// nodo trabajador ARM (incluso sin pasar -DNO_CUDA), el enlazador resuelve estos respaldos
// evitando errores `undefined reference` y redirigiendo el cálculo a `compute_gravity_cpu`.
__attribute__((weak)) void allocate_device_memory(const NBodySystem& /*sys*/) {}
__attribute__((weak)) void free_device_memory() {}
__attribute__((weak)) void copy_positions_H2D(const NBodySystem& /*sys*/) {}
__attribute__((weak)) void copy_accelerations_D2H(NBodySystem& /*sys*/, int /*start_idx*/, int /*count*/) {}
__attribute__((weak)) void compute_gravity_cuda(NBodySystem& sys, int start_idx, int count) {
    compute_gravity_cpu(sys, 0.0, start_idx, count);
}
#endif

