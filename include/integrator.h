#ifndef INTEGRATOR_H
#define INTEGRATOR_H

#include "astrodynamics.h"

// ============================================================================
// TAREA 2.1: INTEGRADOR NUMÉRICO SIMPLÉCTICO LEAPFROG (VERLET DE VELOCIDAD)
// ============================================================================

/**
 * Fase 1 - Kick Inicial (Medio paso de velocidad):
 *   \vec{v}_i(t + \Delta t / 2) = \vec{v}_i(t) + \vec{a}_i(t) * (\Delta t / 2)
 *
 * @param sys       Sistema N-cuerpos en disposición SoA.
 * @param dt        Paso de tiempo de integración \Delta t [s].
 * @param start_idx Índice inicial del subdominio a integrar (por defecto 0).
 * @param count     Cantidad de cuerpos a actualizar (por defecto -1 = todos).
 */
void update_velocity_half_step(
    NBodySystem& sys,
    double dt,
    int start_idx = 0,
    int count = -1
);

/**
 * Fase 2 - Drift (Paso completo de posición):
 *   \vec{r}_i(t + \Delta t) = \vec{r}_i(t) + \vec{v}_i(t + \Delta t / 2) * \Delta t
 *
 * @param sys       Sistema N-cuerpos en disposición SoA.
 * @param dt        Paso de tiempo de integración \Delta t [s].
 * @param start_idx Índice inicial del subdominio a integrar (por defecto 0).
 * @param count     Cantidad de cuerpos a actualizar (por defecto -1 = todos).
 */
void update_position_full_step(
    NBodySystem& sys,
    double dt,
    int start_idx = 0,
    int count = -1
);

/**
 * Fase 4 - Kick Final (Completar medio paso restante de velocidad con nueva aceleración):
 *   \vec{v}_i(t + \Delta t) = \vec{v}_i(t + \Delta t / 2) + \vec{a}_i(t + \Delta t) * (\Delta t / 2)
 *
 * @param sys       Sistema N-cuerpos en disposición SoA.
 * @param dt        Paso de tiempo de integración \Delta t [s].
 * @param start_idx Índice inicial del subdominio a integrar (por defecto 0).
 * @param count     Cantidad de cuerpos a actualizar (por defecto -1 = todos).
 */
void update_velocity_final_step(
    NBodySystem& sys,
    double dt,
    int start_idx = 0,
    int count = -1
);

// ============================================================================
// TAREA 2.2: MOTOR GRAVITACIONAL O(N^2) EN CPU (OPENMP PARA NODOS ARM/CPU)
// ============================================================================

/**
 * Fase 3 (Respaldo CPU / Nodos Trabajadores ARM):
 * Evalúa la aceleración gravitacional neta sobre cada cuerpo del rango [start_idx, start_idx + count)
 * inducida por la totalidad de los N cuerpos del sistema:
 *   \vec{a}_i = \sum_{j=0}^{N-1} G * m_j * (\vec{r}_j - \vec{r}_i) / (|\vec{r}_j - \vec{r}_i|^2 + \epsilon^2)^{3/2}
 *
 * @param sys       Sistema N-cuerpos en disposición SoA.
 * @param dt        Paso de tiempo \Delta t [s] (conector de interfaz del integrador, por defecto 0.0).
 * @param start_idx Índice inicial del subdominio local asignado al nodo (por defecto 0).
 * @param count     Número de cuerpos locales cuyas fuerzas se calcularán (por defecto -1 = todos).
 */
void compute_gravity_cpu(
    NBodySystem& sys,
    double dt = 0.0,
    int start_idx = 0,
    int count = -1
);

#endif // INTEGRATOR_H
