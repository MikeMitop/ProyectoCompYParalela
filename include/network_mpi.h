#ifndef NETWORK_MPI_H
#define NETWORK_MPI_H

#include "astrodynamics.h"

// ============================================================================
// TAREA 4.1: PARTICIÓN EQUITATIVA DE DOMINIO Y DISTRIBUCIÓN INICIAL (MPI)
// ============================================================================

/**
 * Calcula de forma equitativa la cantidad de cuerpos (`counts`) y el desplazamiento
 * inicial (`displs`) asignado a cada nodo del clúster MPI para balancear la carga O(N^2).
 *
 * @param total_bodies Número total de cuerpos N en la simulación.
 * @param size         Número total de procesos/nodos MPI en MPI_COMM_WORLD.
 * @param counts       Arreglo de tamaño `size` donde se escribirá el conteo de cada nodo.
 * @param displs       Arreglo de tamaño `size` donde se escribirá el índice inicial de cada nodo.
 */
void compute_domain_partition_mpi(
    int total_bodies,
    int size,
    int* counts,
    int* displs
);

/**
 * Distribuye el catálogo astrodinámico inicial desde el Nodo Maestro (rank == 0)
 * hacia todos los nodos trabajadores del clúster y calcula la tabla de partición (`counts`, `displs`).
 * Dado el alcance infinito de la gravedad, todos los nodos alojan y reciben el estado inicial
 * completo (masa, posiciones y velocidades), aunque cada nodo solo integrará su subrango
 * `[displs[rank], displs[rank] + counts[rank])`.
 *
 * @param sys    Sistema N-cuerpos (ya cargado en rank 0; será alojado automáticamente en rank > 0).
 * @param rank   Identificador del nodo actual en MPI_COMM_WORLD.
 * @param size   Total de nodos activos en MPI_COMM_WORLD.
 * @param counts Arreglo de tamaño `size` para almacenar los tamaños de subdominio por nodo.
 * @param displs Arreglo de tamaño `size` para almacenar los desplazamientos iniciales por nodo.
 */
void distribute_initial_catalog_mpi(
    NBodySystem& sys,
    int rank,
    int size,
    int* counts,
    int* displs
);

// ============================================================================
// TAREA 4.2: SINCRONIZACIÓN ESPACIAL GLOBAL DE POSICIONES (MPI_Allgatherv)
// ============================================================================

/**
 * Fase C del ciclo Leapfrog: Sincroniza las posiciones actualizadas tras la fase Drift
 * entre todos los nodos del clúster mediante `MPI_Allgatherv`.
 * Cada nodo aporta las coordenadas (pos_x, pos_y, pos_z) de su subconjunto local de asteroides
 * y recibe las de los demás nodos para reconstruir la nube completa de N cuerpos antes de
 * evaluar las fuerzas gravitacionales del paso t + dt.
 *
 * @param sys    Sistema N-cuerpos en disposición SoA.
 * @param rank   Identificador del nodo actual.
 * @param size   Número total de nodos MPI.
 * @param counts Arreglo con la cantidad de cuerpos asignados a cada nodo.
 * @param displs Arreglo con el desplazamiento inicial de cada nodo en los arreglos SoA.
 */
void sync_boundaries_mpi(
    NBodySystem& sys,
    int rank,
    int size,
    int* counts,
    int* displs
);

/**
 * Recolecta en el Nodo Maestro (rank == 0) las velocidades y aceleraciones actualizadas
 * por los nodos trabajadores mediante `MPI_Gatherv` antes de exportar archivos CSV de telemetría.
 *
 * @param sys    Sistema N-cuerpos en disposición SoA.
 * @param rank   Identificador del nodo actual.
 * @param size   Número total de nodos MPI.
 * @param counts Arreglo con la cantidad de cuerpos asignados a cada nodo.
 * @param displs Arreglo con el desplazamiento inicial de cada nodo.
 */
void gather_telemetry_state_mpi(
    NBodySystem& sys,
    int rank,
    int size,
    int* counts,
    int* displs
);

#endif // NETWORK_MPI_H
