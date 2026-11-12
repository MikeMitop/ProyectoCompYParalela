#include "../include/utils_io.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <vector>

namespace {
    struct BodyRecord {
        double mass;
        double px, py, pz;
        double vx, vy, vz;
    };

    /**
     * Guarda el catálogo inicial en el formato de entrada CSV (para persistir datos sintéticos
     * cuando el archivo de entrada original está vacío).
     */
    bool write_initial_catalog_csv(const std::string& filepath, const NBodySystem& sys) {
        std::ofstream file(filepath);
        if (!file.is_open()) {
            return false;
        }

        file << "body_id,mass,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z\n";
        file << std::scientific << std::setprecision(10);

        for (int i = 0; i < sys.num_bodies; ++i) {
            file << i << ","
                 << sys.mass[i] << ","
                 << sys.pos_x[i] << ","
                 << sys.pos_y[i] << ","
                 << sys.pos_z[i] << ","
                 << sys.vel_x[i] << ","
                 << sys.vel_y[i] << ","
                 << sys.vel_z[i] << "\n";
        }
        return true;
    }
} // namespace

void generate_synthetic_neas_catalog(NBodySystem& sys, int num_bodies, unsigned int seed) {
    if (num_bodies < 2) {
        num_bodies = 2;
    }

    sys = allocate_system_host(num_bodies);

    // Cuerpo 0: Sol en el origen del sistema de referencia heliocéntrico
    sys.mass[0]  = AstroConstants::SOLAR_MASS;
    sys.pos_x[0] = 0.0;
    sys.pos_y[0] = 0.0;
    sys.pos_z[0] = 0.0;
    sys.vel_x[0] = 0.0;
    sys.vel_y[0] = 0.0;
    sys.vel_z[0] = 0.0;

    // Cuerpo 1: Tierra en órbita cuasi-circular a 1.0 UA
    double earth_r = AstroConstants::AU_TO_METERS;
    double earth_v = std::sqrt(AstroConstants::MU_SUN / earth_r); // ~29,784 m/s
    sys.mass[1]  = AstroConstants::EARTH_MASS;
    sys.pos_x[1] = earth_r;
    sys.pos_y[1] = 0.0;
    sys.pos_z[1] = 0.0;
    sys.vel_x[1] = 0.0;
    sys.vel_y[1] = earth_v;
    sys.vel_z[1] = 0.0;

    // ## [PARALELISMO - OPENMP]: Se paraleliza la generación sintética de los N-2 asteroides (NEAs)
    // repartiendo las iteraciones entre los hilos de la CPU. Cada hilo instancia su propio generador
    // PRNG determinista con semilla única (seed + i) para evitar condiciones de carrera (race conditions)
    // y garantizar reproducibilidad exacta independientemente del número de hilos.
    #pragma omp parallel for schedule(static)
    for (int i = 2; i < num_bodies; ++i) {
        std::mt19937_64 rng(static_cast<std::uint64_t>(seed) + static_cast<std::uint64_t>(i) * 2654435761ULL);

        // Distribuciones astrodinámicas para NEAs (grupos Atón, Apolo y Amor)
        // Semieje / radio heliocéntrico entre 0.70 UA y 1.80 UA
        std::uniform_real_distribution<double> dist_r_au(0.70, 1.80);
        // Ángulo acimutal (ascensión recta / longitud eclíptica) [0, 2*pi]
        std::uniform_real_distribution<double> dist_alpha(0.0, 2.0 * 3.14159265358979323846);
        // Inclinación / declinación moderada [-15 deg, +15 deg]
        std::uniform_real_distribution<double> dist_delta(-15.0 * AstroConstants::DEG_TO_RAD,
                                                           15.0 * AstroConstants::DEG_TO_RAD);
        // Perturbación de excentricidad sobre la velocidad circular [-8%, +8%]
        std::uniform_real_distribution<double> dist_ecc_factor(0.92, 1.08);
        // Masa típica de un NEA (entre 10^10 kg y 10^15 kg)
        std::uniform_real_distribution<double> dist_log_mass(10.0, 15.0);

        double r_m   = dist_r_au(rng) * AstroConstants::AU_TO_METERS;
        double alpha = dist_alpha(rng);
        double delta = dist_delta(rng);

        // Uso de las ecuaciones del Método de Gauss (astrodynamics.h) asumiendo vector nulo Sol-Observador
        // para proyectar las coordenadas esféricas heliocéntricas al espacio cartesiano 3D
        GaussMethod::Vec3 pos = GaussMethod::compute_geocentric_position(r_m, alpha, delta);

        // Velocidad orbital kepleriana base (v = sqrt(G * M_sol / r)) perpendicular al vector radial
        double v_mag = std::sqrt(AstroConstants::MU_SUN / r_m) * dist_ecc_factor(rng);
        double vx = -v_mag * std::sin(alpha);
        double vy =  v_mag * std::cos(alpha);
        double vz =  v_mag * std::sin(delta) * 0.15;

        // Escritura directa y sin colisiones en las posiciones i-ésimas de los arreglos SoA
        sys.mass[i]  = std::pow(10.0, dist_log_mass(rng));
        sys.pos_x[i] = pos.x;
        sys.pos_y[i] = pos.y;
        sys.pos_z[i] = pos.z;
        sys.vel_x[i] = vx;
        sys.vel_y[i] = vy;
        sys.vel_z[i] = vz;
    }
}

bool load_initial_state_csv(
    const std::string& filepath,
    NBodySystem& sys,
    int fallback_num_bodies
) {
    // ## [DISTRIBUIDO - MPI (I/O CENTRALIZADO)]: Esta función está diseñada para ser invocada
    // exclusivamente por el Nodo Maestro (rank == 0), evitando cuellos de botella de acceso
    // concurrente a disco. Una vez poblada la estructura SoA en el Maestro, los arreglos contiguos
    // se distribuirán por red mediante primitivas colectivas de MPI.
    std::ifstream file(filepath);
    std::vector<BodyRecord> records;

    if (file.is_open()) {
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty()) continue;

            // Ignorar cabecera si contiene texto no numérico al inicio
            char first_char = line[0];
            if ((first_char < '0' || first_char > '9') && first_char != '-' && first_char != '+') {
                continue;
            }

            std::stringstream ss(line);
            std::string token;
            std::vector<double> cols;

            while (std::getline(ss, token, ',')) {
                try {
                    cols.push_back(std::stod(token));
                } catch (...) {
                    break;
                }
            }

            // Formato soportado 1: body_id,mass,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z (8 columnas)
            // Formato soportado 2: mass,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z (7 columnas)
            if (cols.size() >= 8) {
                records.push_back(BodyRecord{
                    cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7]
                });
            } else if (cols.size() == 7) {
                records.push_back(BodyRecord{
                    cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6]
                });
            }
        }
        file.close();
    }

    // Si el archivo no existe o está vacío (como data/input/neas_initial_state.csv recién creado),
    // generamos el catálogo sintético y lo persistimos en disco.
    if (records.empty()) {
        std::cout << "[I/O] Archivo '" << filepath << "' vacío o inexistente. "
                  << "Generando catálogo sintético de " << fallback_num_bodies << " cuerpos (Sol + Tierra + NEAs)...\n";
        generate_synthetic_neas_catalog(sys, fallback_num_bodies);
        if (write_initial_catalog_csv(filepath, sys)) {
            std::cout << "[I/O] Catálogo inicial persistido en '" << filepath << "'.\n";
        }
        return true;
    }

    int n = static_cast<int>(records.size());
    sys = allocate_system_host(n);

    // ## [PARALELISMO - OPENMP]: Se vuelcan los registros leídos del buffer temporal hacia
    // los arreglos contiguos SoA en paralelo para inicializar rápidamente las líneas de caché.
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        sys.mass[i]  = records[i].mass;
        sys.pos_x[i] = records[i].px;
        sys.pos_y[i] = records[i].py;
        sys.pos_z[i] = records[i].pz;
        sys.vel_x[i] = records[i].vx;
        sys.vel_y[i] = records[i].vy;
        sys.vel_z[i] = records[i].vz;
    }

    std::cout << "[I/O] Cargados exitosamente " << n << " cuerpos desde '" << filepath << "'.\n";
    return true;
}

bool save_telemetry_csv(
    const std::string& filepath,
    const NBodySystem& sys,
    int step,
    double sim_time_sec
) {
    const std::ios_base::openmode mode = (step == 0)
        ? (std::ios::out | std::ios::trunc)
        : (std::ios::out | std::ios::app);
    std::ofstream file(filepath, mode);
    if (!file.is_open()) {
        std::cerr << "[I/O Error] No se pudo abrir el archivo de telemetría para escritura: "
                  << filepath << "\n";
        return false;
    }

    if (step == 0) {
        file << "body_id,step,time_s,mass,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z,acc_x,acc_y,acc_z\n";
    }
    file << std::scientific << std::setprecision(10);

    for (int i = 0; i < sys.num_bodies; ++i) {
        file << i << ","
             << step << ","
             << sim_time_sec << ","
             << sys.mass[i] << ","
             << sys.pos_x[i] << ","
             << sys.pos_y[i] << ","
             << sys.pos_z[i] << ","
             << sys.vel_x[i] << ","
             << sys.vel_y[i] << ","
             << sys.vel_z[i] << ","
             << sys.acc_x[i] << ","
             << sys.acc_y[i] << ","
             << sys.acc_z[i] << "\n";
    }

    file.close();
    return true;
}
