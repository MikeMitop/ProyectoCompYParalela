#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <string>
#include <vector>

#include "../include/astrodynamics.h"
#include "../include/utils_io.h"
#include "../include/integrator.h"
#include "../include/kernel.cuh"
#include "../include/network_mpi.h"

int main(int argc, char** argv) {
    // ========================================================================
    // 1. INICIALIZACIÓN HÍBRIDA: ENTORNO DISTRIBUIDO (MPI) + MULTIHILO (OPENMP)
    // ========================================================================

    // ## [DISTRIBUIDO - MPI]: Inicialización del entorno de paso de mensajes en red.
    // Permite coordinar el Nodo Maestro local (x86_64 + GPU RTX 4050) con los Nodos Trabajadores (ARM).
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // ## [PARALELISMO - OPENMP]: Detección y configuración automática del máximo de hilos
    // lógicos disponibles en el procesador local de cada nodo del clúster.
    const int num_threads = omp_get_max_threads();
    omp_set_num_threads(num_threads);

    // Parámetros configurables por línea de comandos: ./bin/simulator [num_bodies] [num_steps] [telemetry_stride]
    const int default_num_bodies = (argc > 1) ? std::stoi(argv[1]) : 1024;
    const int num_steps          = (argc > 2) ? std::stoi(argv[2]) : 8760; // 1 año juliano en horas
    const int telemetry_stride   = (argc > 3) ? std::stoi(argv[3]) : 10;   // Frecuencia de exportación CSV
    const double dt              = 3600.0;                                 // Paso temporal: 3600 s (1 hora)

    const std::string input_csv  = "data/input/neas_initial_state.csv";
    const std::string output_csv = "data/output/telemetry_t0.csv";

    if (rank == 0) {
        std::cout << "=================================================================\n";
        std::cout << " Propagador Astrodinámico N-Cuerpos (Arquitectura Híbrida HPC)\n";
        std::cout << " Nodos MPI activos (Red):          " << size << "\n";
        std::cout << " Hilos OpenMP en Nodo Maestro:     " << num_threads << "\n";
        std::cout << " Aceleración GPU CUDA (sm_89):     Habilitada en Nodo 0\n";
        std::cout << " Pasos de integración (Leapfrog):  " << num_steps << " (dt = " << dt << " s)\n";
        std::cout << "=================================================================\n";
    }

    // ========================================================================
    // 2. CARGA DEL CATÁLOGO Y DISTRIBUCIÓN INICIAL DEL DOMINIO
    // ========================================================================
    NBodySystem sys{};

    // ## [ORQUESTACIÓN HÍBRIDA]: El Nodo Maestro (rank == 0) centraliza la lectura desde disco
    // (o genera el catálogo sintético con OpenMP si el archivo está vacío) en arreglos SoA.
    if (rank == 0) {
        if (!load_initial_state_csv(input_csv, sys, default_num_bodies)) {
            std::cerr << "[Error Fatal] Falló la carga o generación del catálogo inicial.\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    std::vector<int> counts(size, 0);
    std::vector<int> displs(size, 0);

    // ## [DISTRIBUIDO - MPI]: El Nodo Maestro difunde el catálogo completo hacia todos los nodos
    // y calcula la partición equitativa (`counts` y `displs`) del dominio de integración.
    distribute_initial_catalog_mpi(sys, rank, size, counts.data(), displs.data());

    const int local_displ = displs[rank];
    const int local_count = counts[rank];

    // ========================================================================
    // 3. ASIGNACIÓN DE HARDWARE GPU Y EVALUACIÓN GRAVITACIONAL INICIAL (t = 0)
    // ========================================================================

    // ## [PARALELISMO - CUDA]: El Nodo Maestro (rank == 0) aloja de forma estática y persistente
    // los buffers SoA en los 6 GB de VRAM de la GPU una sola vez antes de iniciar el ciclo temporal.
    if (rank == 0) {
        allocate_device_memory(sys);
        copy_positions_H2D(sys);
        compute_gravity_cuda(sys, local_displ, local_count);
        copy_accelerations_D2H(sys, local_displ, local_count);
    } else {
        // Los Nodos Trabajadores (ej. instancias ARM sin GPU) evalúan su subdominio con OpenMP + SIMD
        compute_gravity_cpu(sys, dt, local_displ, local_count);
    }

    // Exportación del estado inicial en t = 0
    gather_telemetry_state_mpi(sys, rank, size, counts.data(), displs.data());
    if (rank == 0) {
        save_telemetry_csv(output_csv, sys, 0, 0.0);
    }

    // ========================================================================
    // 4. CICLO PRINCIPAL DE SIMULACIÓN (LEAPFROG / VERLET DE VELOCIDAD)
    // ========================================================================
    MPI_Barrier(MPI_COMM_WORLD);
    const double start_time = MPI_Wtime();

    // ## [ORQUESTACIÓN HÍBRIDA]: Bucle temporal del integrador simpléctico Leapfrog donde
    // convergen las tres tecnologías de computación de alto rendimiento en cada paso dt:
    //   1) OpenMP + SIMD (CPU) actualiza velocidades y posiciones del subdominio local [O(N/P)].
    //   2) MPI (Red) sincroniza globalmente las posiciones con MPI_Allgatherv [O(N)].
    //   3) CUDA (GPU en rank 0) y OpenMP (CPU en rank > 0) evalúan simultáneamente la gravedad [O(N^2/P)].
    for (int step = 0; step < num_steps; ++step) {

        // Fase A (CPU - OpenMP + SIMD): Kick inicial (Medio paso de velocidad sobre el subdominio local)
        update_velocity_half_step(sys, dt, local_displ, local_count);

        // Fase B (CPU - OpenMP + SIMD): Drift (Paso completo de posición sobre el subdominio local)
        update_position_full_step(sys, dt, local_displ, local_count);

        // Fase C (Red - MPI): Sincronización espacial global (MPI_Allgatherv ensambla las N posiciones)
        sync_boundaries_mpi(sys, rank, size, counts.data(), displs.data());

        // Fase D (Híbrida GPU CUDA / CPU OpenMP): Evaluación de aceleraciones gravitacionales a(t + dt)
        // ## [ORQUESTACIÓN HÍBRIDA]: Solapamiento inter-nodo: mientras el Nodo Maestro transfiere las
        // posiciones por PCIe y ejecuta el kernel CUDA con Shared Memory Tiling en la GPU, los Nodos
        // Trabajadores calculan en paralelo sus respectivos subdominios en sus núcleos de CPU con OpenMP.
        if (rank == 0) {
            copy_positions_H2D(sys);
            compute_gravity_cuda(sys, local_displ, local_count);
            copy_accelerations_D2H(sys, local_displ, local_count);
        } else {
            compute_gravity_cpu(sys, dt, local_displ, local_count);
        }

        // Fase E (CPU - OpenMP + SIMD): Kick final (Completa el paso de velocidad sobre el subdominio local)
        update_velocity_final_step(sys, dt, local_displ, local_count);

        // Telemetría periódica cada 10 iteraciones (o según telemetry_stride)
        if ((step + 1) % telemetry_stride == 0) {
            // ## [ORQUESTACIÓN HÍBRIDA]: Se recolectan en el Nodo Maestro las velocidades y aceleraciones
            // de todos los nodos mediante MPI_Gatherv y se persiste la telemetría en disco.
            gather_telemetry_state_mpi(sys, rank, size, counts.data(), displs.data());
            if (rank == 0) {
                const double sim_time_sec = static_cast<double>(step + 1) * dt;
                save_telemetry_csv(output_csv, sys, step + 1, sim_time_sec);
            }
        }

        if (rank == 0 && (step + 1) % 1000 == 0) {
            std::cout << "[Progreso] Paso " << (step + 1) << " / " << num_steps << " completado.\n";
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double end_time = MPI_Wtime();

    if (rank == 0) {
        std::cout << "=================================================================\n";
        std::cout << " Simulación finalizada exitosamente en " << (end_time - start_time) << " segundos.\n";
        std::cout << " Telemetría exportada en: " << output_csv << "\n";
        std::cout << "=================================================================\n";
    }

    // ========================================================================
    // 5. LIBERACIÓN DE RECURSOS (VRAM + RAM) Y CIERRE LIMPIO DE MPI
    // ========================================================================
    if (rank == 0) {
        free_device_memory();
    }

    free_system_host(sys);

    MPI_Finalize();
    return 0;
}
