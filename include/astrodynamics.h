#ifndef ASTRODYNAMICS_H
#define ASTRODYNAMICS_H

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

// ============================================================================
// 1. CONSTANTES ASTRODINÁMICAS Y FÍSICAS (Sistema Internacional - SI)
// ============================================================================
namespace AstroConstants {
    // Constante de gravitación universal G [m^3 / (kg * s^2)]
    constexpr double G = 6.67430e-11;

    // Parámetro de suavizado al cuadrado (epsilon^2) [m^2]
    // Evita singularidades matemáticas (divisiones por cero) en encuentros cercanos
    constexpr double SOFTENING_EPS2 = 1.0e12; // epsilon = 1,000 km

    // Masas de referencia [kg]
    constexpr double SOLAR_MASS = 1.98847e30;
    constexpr double EARTH_MASS = 5.9722e24;
    constexpr double JUPITER_MASS = 1.89813e27;

    // Unidad Astronómica [m] y conversión angular
    constexpr double AU_TO_METERS = 1.495978707e11;
    constexpr double DEG_TO_RAD = 3.14159265358979323846 / 180.0;

    // Parámetro gravitacional estándar heliocéntrico mu = G * M_sol [m^3 / s^2]
    constexpr double MU_SUN = G * SOLAR_MASS;

    // Alineación de memoria en bytes (64 bytes = línea de caché L1 / AVX-512)
    constexpr std::size_t CACHE_LINE_ALIGNMENT = 64;
}

// ============================================================================
// 2. ESTRUCTURA DE MEMORIA: STRUCTURE OF ARRAYS (SoA)
// ============================================================================

// ## [PARALELISMO - MEMORIA SoA (OPENMP / CUDA)]: Se implementa el patrón Structure of Arrays (SoA)
// en lugar de Array of Structures (AoS) para garantizar que las propiedades físicas homólogas
// (ej. todas las coordenadas pos_x) residan de forma contigua en la memoria RAM y VRAM.
// Esto permite:
// 1) Vectorización SIMD automática en los núcleos de la CPU con OpenMP.
// 2) Coalescencia de memoria global en los Warps de la GPU con CUDA.
// 3) Envío directo de buffers contiguos por red mediante MPI sin empaquetado (zero-serialization).
struct NBodySystem {
    int num_bodies;

    // Propiedades escalares y vectoriales desacopladas en arreglos 1D contiguos
    double* mass;   // Masa de cada cuerpo [kg]

    double* pos_x;  // Posición heliocéntrica X [m]
    double* pos_y;  // Posición heliocéntrica Y [m]
    double* pos_z;  // Posición heliocéntrica Z [m]

    double* vel_x;  // Velocidad heliocéntrica Vx [m/s]
    double* vel_y;  // Velocidad heliocéntrica Vy [m/s]
    double* vel_z;  // Velocidad heliocéntrica Vz [m/s]

    double* acc_x;  // Aceleración gravitacional neta Ax [m/s^2]
    double* acc_y;  // Aceleración gravitacional neta Ay [m/s^2]
    double* acc_z;  // Aceleración gravitacional neta Az [m/s^2]
};

// ============================================================================
// 3. GESTIÓN DE MEMORIA ALINEADA EN HOST (CPU)
// ============================================================================

/**
 * Reserva un arreglo contiguo de tipo double alineado a frontera de línea de caché (64 bytes).
 */
inline double* allocate_aligned_array(int count) {
    if (count <= 0) return nullptr;
    std::size_t raw_bytes = static_cast<std::size_t>(count) * sizeof(double);
    std::size_t alignment = AstroConstants::CACHE_LINE_ALIGNMENT;
    // std::aligned_alloc requiere que el tamaño total sea múltiplo de la alineación
    std::size_t aligned_bytes = ((raw_bytes + alignment - 1) / alignment) * alignment;

    // ## [PARALELISMO - OPENMP / SIMD]: La reserva alineada a 64 bytes evita penalizaciones
    // por lecturas partidas (cache-line splits) cuando múltiples hilos de CPU ejecutan instrucciones AVX.
    void* ptr = std::aligned_alloc(alignment, aligned_bytes);
    if (!ptr) {
        throw std::bad_alloc();
    }
    std::memset(ptr, 0, aligned_bytes);
    return static_cast<double*>(ptr);
}

/**
 * Inicializa y reserva en RAM todos los arreglos SoA para `num_bodies` cuerpos.
 */
inline NBodySystem allocate_system_host(int num_bodies) {
    NBodySystem sys{};
    sys.num_bodies = num_bodies;

    sys.mass  = allocate_aligned_array(num_bodies);
    sys.pos_x = allocate_aligned_array(num_bodies);
    sys.pos_y = allocate_aligned_array(num_bodies);
    sys.pos_z = allocate_aligned_array(num_bodies);
    sys.vel_x = allocate_aligned_array(num_bodies);
    sys.vel_y = allocate_aligned_array(num_bodies);
    sys.vel_z = allocate_aligned_array(num_bodies);
    sys.acc_x = allocate_aligned_array(num_bodies);
    sys.acc_y = allocate_aligned_array(num_bodies);
    sys.acc_z = allocate_aligned_array(num_bodies);

    return sys;
}

/**
 * Libera de forma segura los arreglos SoA alojados en el Host.
 */
inline void free_system_host(NBodySystem& sys) {
    std::free(sys.mass);
    std::free(sys.pos_x);
    std::free(sys.pos_y);
    std::free(sys.pos_z);
    std::free(sys.vel_x);
    std::free(sys.vel_y);
    std::free(sys.vel_z);
    std::free(sys.acc_x);
    std::free(sys.acc_y);
    std::free(sys.acc_z);

    sys = NBodySystem{0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
}

// ============================================================================
// 4. MÉTODO DE GAUSS (Determinación Preliminar de Órbitas / Condiciones Iniciales)
// ============================================================================
namespace GaussMethod {

    struct Vec3 {
        double x, y, z;
    };

    /**
     * Convierte coordenadas esféricas observacionales (ascensión recta alpha [rad],
     * declinación delta [rad] y rango topocéntrico/geocéntrico rho [m]) en el vector
     * de posición geocéntrica:
     *   \vec{\rho}_i = \rho_i (\cos\alpha_i \cos\delta_i \hat{i} + \sin\alpha_i \cos\delta_i \hat{j} + \sin\delta_i \hat{k})
     */
    inline Vec3 compute_geocentric_position(double rho, double alpha_rad, double delta_rad) {
        double cos_delta = std::cos(delta_rad);
        return Vec3{
            rho * std::cos(alpha_rad) * cos_delta,
            rho * std::sin(alpha_rad) * cos_delta,
            rho * std::sin(delta_rad)
        };
    }

    /**
     * Calcula el vector de posición heliocéntrica a partir de la posición geocéntrica
     * y el vector Sol-Tierra (\vec{R}_2):
     *   \vec{r}_2 = \rho_2 \hat{u}_2 - \vec{R}_2
     */
    inline Vec3 compute_heliocentric_position(const Vec3& rho_vec, const Vec3& sun_to_earth_R) {
        return Vec3{
            rho_vec.x - sun_to_earth_R.x,
            rho_vec.y - sun_to_earth_R.y,
            rho_vec.z - sun_to_earth_R.z
        };
    }

    /**
     * Calcula el vector de estado de velocidad central (\vec{v}_2) mediante las series
     * de coeficientes de Lagrange f y g:
     *   \vec{v}_2 = (f_1 \vec{r}_3 - f_3 \vec{r}_1) / (f_1 g_3 - f_3 g_1)
     */
    inline Vec3 compute_velocity_lagrange(
        const Vec3& r1, const Vec3& r3,
        double f1, double g1, double f3, double g3
    ) {
        double denom = (f1 * g3) - (f3 * g1);
        if (std::abs(denom) < 1e-15) {
            return Vec3{0.0, 0.0, 0.0};
        }
        return Vec3{
            (f1 * r3.x - f3 * r1.x) / denom,
            (f1 * r3.y - f3 * r1.y) / denom,
            (f1 * r3.z - f3 * r1.z) / denom
        };
    }

} // namespace GaussMethod

#endif // ASTRODYNAMICS_H
