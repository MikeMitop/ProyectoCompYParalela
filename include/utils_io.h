#ifndef UTILS_IO_H
#define UTILS_IO_H

#include <string>
#include "astrodynamics.h"

/**
 * Genera un catálogo sintético realista de N cuerpos en disposición SoA:
 *   - Cuerpo 0: Sol (en el origen heliocéntrico)
 *   - Cuerpo 1: Tierra (órbita terrestre a 1 UA)
 *   - Cuerpos 2..N-1: Enjambre de Asteroides Cercanos a la Tierra (NEAs: órbitas entre 0.7 y 1.8 UA)
 *
 * @param sys        Referencia al sistema NBodySystem (será alojado en memoria alineada).
 * @param num_bodies Número total de cuerpos a generar.
 * @param seed       Semilla para reproducibilidad estadística del enjambre.
 */
void generate_synthetic_neas_catalog(NBodySystem& sys, int num_bodies, unsigned int seed = 42);

/**
 * Carga las condiciones iniciales desde un archivo CSV hacia los arreglos SoA.
 * Si el archivo no existe o está vacío (0 bytes), genera automáticamente un catálogo
 * sintético de `fallback_num_bodies` asteroides y lo guarda en `filepath`.
 *
 * @param filepath            Ruta al archivo CSV de entrada (ej. "data/input/neas_initial_state.csv").
 * @param sys                 Referencia al sistema SoA que recibirá los datos en el Host.
 * @param fallback_num_bodies Cantidad de cuerpos a generar si el CSV de entrada está vacío.
 * @return                    true si la carga o generación fue exitosa, false en caso de error.
 */
bool load_initial_state_csv(
    const std::string& filepath,
    NBodySystem& sys,
    int fallback_num_bodies = 1024
);

/**
 * Exporta el estado actual de los vectores SoA (masa, posición, velocidad y aceleración)
 * a un archivo CSV de telemetría para su análisis o visualización post-mortem.
 *
 * @param filepath     Ruta de salida (ej. "data/output/telemetry_t0.csv").
 * @param sys          Sistema N-cuerpos en disposición SoA.
 * @param step         Paso de integración actual.
 * @param sim_time_sec Tiempo físico acumulado de simulación [s].
 * @return             true si la escritura fue exitosa.
 */
bool save_telemetry_csv(
    const std::string& filepath,
    const NBodySystem& sys,
    int step = 0,
    double sim_time_sec = 0.0
);

#endif // UTILS_IO_H
