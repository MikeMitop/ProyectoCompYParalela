#include "../include/network_mpi.h"

#include <mpi.h>

// ============================================================================
// TAREA 4.1: PARTICIÓN DE DOMINIO Y DISTRIBUCIÓN INICIAL DEL CATÁLOGO
// ============================================================================

void compute_domain_partition_mpi(
    int total_bodies,
    int size,
    int* counts,
    int* displs
) {
    // ## [DISTRIBUIDO - MPI]: Descomposición equitativa de dominio 1D sobre los arreglos SoA.
    // Si N no es exactamente divisible entre `size`, el residuo (remainder) se reparte asignando
    // 1 asteroide adicional a los primeros `remainder` nodos para evitar desbalance de carga.
    const int base_count = total_bodies / size;
    const int remainder  = total_bodies % size;

    int current_displ = 0;
    for (int r = 0; r < size; ++r) {
        counts[r] = base_count + ((r < remainder) ? 1 : 0);
        displs[r] = current_displ;
        current_displ += counts[r];
    }
}

void distribute_initial_catalog_mpi(
    NBodySystem& sys,
    int rank,
    int size,
    int* counts,
    int* displs
) {
    int total_bodies = (rank == 0) ? sys.num_bodies : 0;

    // ## [DISTRIBUIDO - MPI]: Difusión colectiva (Broadcast) del tamaño total N del enjambre
    // desde el Nodo Maestro (rank == 0) hacia todos los nodos trabajadores del clúster.
    MPI_Bcast(&total_bodies, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Los nodos trabajadores reservan su estructura SoA alineada para alojar los N cuerpos
    if (rank != 0) {
        sys = allocate_system_host(total_bodies);
    }

    // Todos los nodos calculan la misma tabla determinista de counts y displacements
    compute_domain_partition_mpi(total_bodies, size, counts, displs);

    if (size <= 1) {
        return;
    }

    // ## [DISTRIBUIDO - MPI]: Dado que la interacción gravitacional tiene alcance infinito O(N^2),
    // todos los nodos requieren conocer las masas y posiciones iniciales de toda la nube de N cuerpos.
    // Gracias a la memoria contigua SoA, `MPI_Bcast` transmite cada arreglo completo en una sola
    // operación de red sin necesidad de empaquetar estructuras (`MPI_Type_create_struct`).
    MPI_Bcast(sys.mass,  total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(sys.pos_x, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(sys.pos_y, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(sys.pos_z, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(sys.vel_x, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(sys.vel_y, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(sys.vel_z, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

// ============================================================================
// TAREA 4.2: SINCRONIZACIÓN ESPACIAL CON MPI_Allgatherv
// ============================================================================

void sync_boundaries_mpi(
    NBodySystem& sys,
    int rank,
    int size,
    int* counts,
    int* displs
) {
    (void)rank;
    if (size <= 1) {
        return;
    }

    // ## [DISTRIBUIDO - MPI]: Sincronización global de posiciones mediante `MPI_Allgatherv`.
    // Tras la fase Drift, cada nodo ha desplazado únicamente su subconjunto `[displs[rank], displs[rank] + counts[rank])`.
    // A diferencia de un Halo Exchange local de fluidos, la gravedad actúa a distancia infinita:
    // `MPI_Allgatherv` recolecta los segmentos actualizados de cada nodo y reconstruye el universo
    // completo (pos_x, pos_y, pos_z) en la memoria de TODAS las máquinas antes de evaluar la gravedad,
    // previniendo la pérdida de coherencia espacial del enjambre.
    // Se emplea `MPI_IN_PLACE` porque cada nodo ya tiene su segmento actualizado en la posición
    // exacta `displs[rank]` dentro de sus propios arreglos contiguos SoA.
    MPI_Allgatherv(
        MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
        sys.pos_x, counts, displs, MPI_DOUBLE,
        MPI_COMM_WORLD
    );

    MPI_Allgatherv(
        MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
        sys.pos_y, counts, displs, MPI_DOUBLE,
        MPI_COMM_WORLD
    );

    MPI_Allgatherv(
        MPI_IN_PLACE, 0, MPI_DATATYPE_NULL,
        sys.pos_z, counts, displs, MPI_DOUBLE,
        MPI_COMM_WORLD
    );
}

void gather_telemetry_state_mpi(
    NBodySystem& sys,
    int rank,
    int size,
    int* counts,
    int* displs
) {
    if (size <= 1) {
        return;
    }

    const int local_count = counts[rank];
    const int local_displ = displs[rank];

    // ## [DISTRIBUIDO - MPI]: Recolección asimétrica (`MPI_Gatherv`) hacia el Nodo Maestro (rank == 0)
    // de las velocidades y aceleraciones locales de cada nodo trabajador. Solo se ejecuta al escribir
    // telemetría a disco, ahorrando ancho de banda de red durante los pasos ordinarios de integración.
    if (rank == 0) {
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sys.vel_x, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sys.vel_y, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sys.vel_z, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sys.acc_x, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sys.acc_y, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sys.acc_z, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else {
        MPI_Gatherv(sys.vel_x + local_displ, local_count, MPI_DOUBLE, nullptr, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(sys.vel_y + local_displ, local_count, MPI_DOUBLE, nullptr, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(sys.vel_z + local_displ, local_count, MPI_DOUBLE, nullptr, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        MPI_Gatherv(sys.acc_x + local_displ, local_count, MPI_DOUBLE, nullptr, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(sys.acc_y + local_displ, local_count, MPI_DOUBLE, nullptr, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(sys.acc_z + local_displ, local_count, MPI_DOUBLE, nullptr, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    }
}
