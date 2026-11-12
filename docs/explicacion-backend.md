# Documentación de Arquitectura Backend y Pipeline de Datos (C++ HPC a Visor 3D)

Este documento explica la arquitectura del motor físico en C++/CUDA/MPI/OpenMP, el modelo matemático astrodinámico implementado detrás del visor web y el flujo completo de datos desde la generación del catálogo orbital hasta la entrega del archivo JSON consumido por el frontend.

---

## 1. Visión General del Flujo de Datos (End-to-End Pipeline)

Para evitar que el renderizado gráfico 3D compita por recursos de GPU/CPU o introduzca latencia de red durante la integración numérica de alta precisión (FP64), el sistema desacopla el **Motor de Simulación HPC (Backend en C++)** del **Visor Científico (Frontend en Three.js)** mediante un pipeline estático por lotes de tres etapas:

```mermaid
flowchart LR
    subgraph STAGE1["Etapa 1: Inicialización y Catálogo (C++ / OpenMP)"]
        CSV_IN["data/input/neas_initial_state.csv\n(Condiciones Iniciales J2000)"]
        GEN["generate_synthetic_neas_catalog()\nMétodo de Gauss + Semillas PRNG por hilo"]
        SOA["Memoria Host Alineada (64B)\nstruct NBodySystem (SoA)"]
        CSV_IN -->|Lectura o Fallback| GEN --> SOA
    end

    subgraph STAGE2["Etapa 2: Motor Híbrido de Integración (MPI + CUDA + OpenMP)"]
        BCAST["distribute_initial_catalog_mpi()\nMPI_Bcast + Partición 1D (counts/displs)"]
        LOOP["Bucle Simpléctico Leapfrog K-D-K\n1. Kick v(t+dt/2) [OpenMP SIMD]\n2. Drift r(t+dt) [OpenMP SIMD]\n3. Sync Global r [MPI_Allgatherv]\n4. Gravedad O(N²) [CUDA Tile 256 / OpenMP]\n5. Kick Final v(t+dt) [OpenMP SIMD]"]
        GATHER["gather_telemetry_state_mpi()\nMPI_Gatherv hacia Rank 0"]
        CSV_OUT["data/output/telemetry_t0.csv\n(Vectores de Estado por Época)"]
        SOA --> BCAST --> LOOP --> GATHER --> CSV_OUT
    end

    subgraph STAGE3["Etapa 3: Conversión Analítica (Python / Pandas)"]
        PY["scripts/convert_telemetry.py\nCálculo de Elementos Keplerianos (a, e, i, q, Q)\nClasificación Atón/Apolo/Amor + PHA\nDiagnóstico Simpléctico ΔE/E₀"]
        JSON["astrodynamics-viewer/public/data/telemetry.json\n(121 Épocas × 1024 Cuerpos)"]
        CSV_OUT --> PY --> JSON
    end
```

---

## 2. Módulos del Motor Backend en C++ (`include/` y `src/`)

El backend está compuesto por cinco módulos altamente especializados compilados con `mpicxx` (`-O3 -fopenmp -std=c++17`) y `nvcc` (`-O3 -std=c++17 -arch=sm_89`):

| Módulo (Cabecera / Implementación) | Responsabilidad Principal en el Backend |
| :--- | :--- |
| [`include/astrodynamics.h`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h) | Define las constantes físicas SI (`G`, suavizado $\epsilon^2 = 10^{12}\text{ m}^2$, masas solares/planetarias), la estructura de memoria contigua [`NBodySystem`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L48-L65) en formato **Structure of Arrays (SoA)**, el asignador alineado a caché L1 [`allocate_aligned_array`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L74-L89) y las ecuaciones del **Método de Gauss** ([`GaussMethod`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L133-L187)). |
| [`include/utils_io.h`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/utils_io.h)<br>[`src/utils_io.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp) | Gestiona la lectura del catálogo inicial ([`load_initial_state_csv`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L119-L199)), la generación sintética reproducible de $N$ cuerpos ([`generate_synthetic_neas_catalog`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L46-L117)) y la exportación incremental de telemetría tabular ([`save_telemetry_csv`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L201-L240)). |
| [`include/integrator.h`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/integrator.h)<br>[`src/integrator.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp) | Implementa las fases numéricas del integrador simpléctico **Leapfrog** ([`update_velocity_half_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L10-L38), [`update_position_full_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L40-L64), [`update_velocity_final_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L66-L91)) y el motor gravitacional $O(N^2)$ en CPU ([`compute_gravity_cpu`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L97-L162)) para los nodos trabajadores sin GPU. |
| [`include/kernel.cuh`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/kernel.cuh)<br>[`src/kernel.cu`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu) | Administra la memoria persistente en la VRAM de la GPU ([`allocate_device_memory`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L156-L183)), las transferencias selectivas por PCIe ([`copy_positions_H2D`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L201-L214), [`copy_accelerations_D2H`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L216-L227)) y el kernel CUDA con *Shared Memory Tiling* ([`compute_gravity_tiled_kernel`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L47-L150)). |
| [`include/network_mpi.h`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/network_mpi.h)<br>[`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp) | Orquesta la descomposición de dominio 1D ([`compute_domain_partition_mpi`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L9-L27)), la difusión inicial del catálogo ([`distribute_initial_catalog_mpi`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L29-L65)), la sincronización global de posiciones ([`sync_boundaries_mpi`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L71-L108)) y la recolección de telemetría ([`gather_telemetry_state_mpi`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L110-L144)). |
| [`src/main.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/main.cpp) | Punto de entrada que inicializa MPI + OpenMP + CUDA, ejecuta el bucle temporal de integración durante `num_steps` pasos y coordina la persistencia periódica de telemetría. |

---

## 3. Flujo Detallado de Ejecución en el Backend

### 3.1. Disposición de Memoria: Structure of Arrays (SoA) y Alineación a 64 Bytes
En lugar de crear un arreglo de objetos `Body` (*Array of Structures — AoS*), que intercalaría `[mass, x, y, z, vx, vy, vz, ax, ay, az]` en memoria provocando fallos de caché cuando se necesitan solo las posiciones, [`NBodySystem`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L48-L65) desacopla cada propiedad física en **10 arreglos unidimensionales contiguos** de precisión doble (`double*` de $8\text{ bytes}$):

```cpp
struct NBodySystem {
    int num_bodies;
    double* mass;
    double* pos_x; double* pos_y; double* pos_z;
    double* vel_x; double* vel_y; double* vel_z;
    double* acc_x; double* acc_y; double* acc_z;
};
```

Cada arreglo se reserva mediante [`allocate_aligned_array`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L74-L89) invocando `std::aligned_alloc(64, aligned_bytes)`. Dado que una línea de caché L1 y un registro vectorial AVX-512 miden exactamente **$64\text{ bytes}$ ($8\text{ variables `double`}$)**, esta decisión permite:
1. Cargar 4 u 8 coordenadas consecutivas en una sola instrucción vectorial de CPU sin penalización por *cache-line split*.
2. Lograr **acceso coalescente** en los *Warps* de 32 hilos de la GPU CUDA.
3. Transmitir subrangos `[displs[r], displs[r] + counts[r])` directamente a través de la red con `MPI_Allgatherv` sin empaquetar ni serializar estructuras (*Zero-Serialization*).

---

### 3.2. Condiciones Iniciales y Método de Gauss ([`src/utils_io.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp))
Al arrancar la simulación, únicamente el **Nodo Maestro (`rank == 0`)** invoca [`load_initial_state_csv`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L119-L199) sobre `data/input/neas_initial_state.csv`. Si el archivo no existe o está vacío, invoca [`generate_synthetic_neas_catalog`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L46-L117):
- **Cuerpo `0` (Sol):** Situado en el origen heliocéntrico $(0, 0, 0)$ con $M_{\odot} = 1.98847 \times 10^{30}\text{ kg}$.
- **Cuerpo `1` (Tierra):** Situada a $r_{\oplus} = 1.0\text{ UA}$ ($1.495978707 \times 10^{11}\text{ m}$) sobre el eje $+X$, con velocidad kepleriana circular $v_y = \sqrt{\mu_{\odot}/r_{\oplus}} \approx 29,785.14\text{ m/s}$.
- **Cuerpos `2..1023` (Enjambre de 1022 NEAs):** Para cada asteroide $i$, se muestrea una distancia heliocéntrica $r \in [0.70, 1.80]\text{ UA}$, longitud eclíptica $\alpha \in [0, 2\pi]$, inclinación $\delta \in [-15^\circ, +15^\circ]$, masa $m_i \in [10^{10}, 10^{15}]\text{ kg}$ y un factor de perturbación de excentricidad $[0.92, 1.08]$. Sus coordenadas esféricas se proyectan al espacio cartesiano tridimensional mediante [`GaussMethod::compute_geocentric_position`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L145-L152):
  $$\vec{r}_i = r_i (\cos\alpha_i \cos\delta_i \,\hat{i} + \sin\alpha_i \cos\delta_i \,\hat{j} + \sin\delta_i \,\hat{k})$$

---

### 3.3. Ciclo Temporal Simpléctico Leapfrog (Verlet de Velocidad K-D-K)
Una vez difundido el catálogo a todos los nodos mediante [`distribute_initial_catalog_mpi`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L29-L65) y calculada la aceleración inicial $\vec{a}(0)$, el bucle principal en [`src/main.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/main.cpp#L108-L148) avanza el tiempo paso a paso ($\Delta t = 3600\text{ s}$) ejecutando el esquema **Kick-Drift-Kick (K-D-K)** sobre el subdominio local `[local_displ, local_displ + local_count)` asignado a cada proceso MPI:

1. **Fase A — Kick Inicial (Medio paso de velocidad en CPU):**
   $$\vec{v}_i\left(t + \frac{\Delta t}{2}\right) = \vec{v}_i(t) + \vec{a}_i(t)\frac{\Delta t}{2}$$
   Ejecutado por [`update_velocity_half_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L10-L38).

2. **Fase B — Drift (Paso completo de posición en CPU):**
   $$\vec{r}_i(t + \Delta t) = \vec{r}_i(t) + \vec{v}_i\left(t + \frac{\Delta t}{2}\right)\Delta t$$
   Ejecutado por [`update_position_full_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L40-L64).

3. **Fase C — Sincronización Espacial Global en Red (`MPI_Allgatherv`):**
   Dado que la gravedad tiene alcance infinito ($O(N^2)$), cada nodo necesita conocer las nuevas posiciones $\vec{r}_j(t + \Delta t)$ de **todos** los $N$ cuerpos antes de evaluar las fuerzas del nuevo paso. [`sync_boundaries_mpi`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L71-L108) invoca `MPI_Allgatherv` con `MPI_IN_PLACE` sobre `pos_x`, `pos_y` y `pos_z`, ensamblando el estado espacial global en la RAM de todos los nodos.

4. **Fase D — Evaluación Gravitacional Heterogénea $O(N^2)$:**
   Se calcula la aceleración gravitacional suavizada inducida por los $N$ cuerpos sobre el subdominio local de cada nodo:
   $$\vec{a}_i(t + \Delta t) = G \sum_{j=0}^{N-1} \frac{m_j}{\left(|\vec{r}_j - \vec{r}_i|^2 + \epsilon^2\right)^{3/2}} (\vec{r}_j - \vec{r}_i)$$
   - En el **Nodo Maestro (`rank == 0`)**, se transfieren las posiciones a la GPU ([`copy_positions_H2D`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L201-L214)), se lanza [`compute_gravity_cuda`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L229-L262) y se descargan únicamente las aceleraciones del subrango maestro ([`copy_accelerations_D2H`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L216-L227)).
   - Simultáneamente, en los **Nodos Trabajadores (`rank > 0`)**, se evalúa [`compute_gravity_cpu`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L97-L162) usando paralelismo multihilo y reducción vectorial SIMD.

5. **Fase E — Kick Final (Segundo medio paso de velocidad en CPU):**
   $$\vec{v}_i(t + \Delta t) = \vec{v}_i\left(t + \frac{\Delta t}{2}\right) + \vec{a}_i(t + \Delta t)\frac{\Delta t}{2}$$
   Ejecutado por [`update_velocity_final_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L66-L91).

6. **Exportación Periódica de Telemetría:**
   Cada `telemetry_stride` pasos, [`gather_telemetry_state_mpi`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L110-L144) recolecta en el Nodo Maestro las velocidades y aceleraciones actualizadas mediante `MPI_Gatherv` y [`save_telemetry_csv`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L201-L240) anexa el bloque de $1024$ filas a `data/output/telemetry_t0.csv`.

---

## 4. Pipeline Python de Post-Procesamiento ([`scripts/convert_telemetry.py`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/scripts/convert_telemetry.py))

El script [`scripts/convert_telemetry.py`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/scripts/convert_telemetry.py) actúa como puente analítico entre la telemetría tabular cruda (`data/output/telemetry_t0.csv`) y el visor web (`astrodynamics-viewer/public/data/telemetry.json`):

1. **Deducción de Elementos Orbitales Keplerianos ([`compute_orbital_catalog`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/scripts/convert_telemetry.py#L26-L119)):**
   A partir del estado inicial $(\vec{r}_0, \vec{v}_0)$ de cada cuerpo, calcula:
   - Momento angular específico $\vec{h} = \vec{r} \times \vec{v}$ e inclinación eclíptica $i = \arccos(h_z / |\vec{h}|)$.
   - Energía orbital específica por la ecuación de *Vis-Viva* $\mathcal{E} = \frac{v^2}{2} - \frac{\mu_{\odot}}{r}$ y semieje mayor $a = -\frac{\mu_{\odot}}{2\mathcal{E}}$.
   - Vector de excentricidad $\vec{e} = \frac{\vec{v} \times \vec{h}}{\mu_{\odot}} - \frac{\vec{r}}{r}$, distancia perihélica $q = a(1 - e)$, distancia afélica $Q = a(1 + e)$ y período orbital $P = 365.25 \cdot a^{3/2}\text{ días}$.
   - **Clasificación Taxonómica CNEOS/JPL:**
     - **Grupo Atón (`Aten`):** $a < 1.0\text{ UA}$.
     - **Grupo Apolo (`Apollo`):** $a \ge 1.0\text{ UA}$ y $q \le 1.017\text{ UA}$ (cruzan la órbita de la Tierra).
     - **Grupo Amor (`Amor`):** $a \ge 1.0\text{ UA}$ y $q > 1.017\text{ UA}$ (rozan exteriormente la órbita terrestre).
     - **Indicador PHA (*Potentially Hazardous Asteroid*):** Cuerpos masivos con intersección orbital cercana a $1.0\text{ UA}$ y baja inclinación.

2. **Diagnóstico Simpléctico e Invariantes por Fotograma ([`convert_csv_to_json`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/scripts/convert_telemetry.py#L122-L246)):**
   Agrupa el CSV por `step` de forma vectorizada con `numpy`, calculando en cada época:
   - Energía cinética total $K(t) = \sum \frac{1}{2} m_i v_i^2$ y energía potencial gravitatoria $U(t) = -\sum \frac{G M_{\odot} m_i}{r_i}$.
   - Deriva energética relativa $\frac{\Delta E(t)}{|E(0)|} = \frac{(K(t)+U(t)) - E(0)}{|E(0)|}$.
   - Distancia euclidiana mínima entre la Tierra (`body_id == 1`) y todos los asteroides (`body_id >= 2`), identificando el `closest_body_id` de cada época.

3. **Estructura del JSON Resultante (`telemetry.json`):**
   ```json
   {
     "total_steps": 8760,
     "num_frames": 121,
     "num_bodies": 1024,
     "dt": 3600,
     "step_stride": 73,
     "hpc_metadata": {
       "architecture": "Hybrid MPI + CUDA (sm_89) + OpenMP SIMD",
       "memory_layout": "Structure of Arrays (SoA, 64-byte AVX-512 / L1 Cache Aligned)",
       "cuda_block_size": 256,
       "cuda_warps_per_block": 8,
       "softening_eps_m": 1000.0,
       "integrator": "Symplectic Leapfrog (Velocity Verlet K-D-K)",
       "mpi_collective": "MPI_Allgatherv (In-Place Zero-Serialization)"
     },
     "catalog": [ ... ],
     "frames": [
       {
         "step": 0,
         "time_s": 0.0,
         "energy_k": 2.6695e33,
         "energy_u": -5.3081e33,
         "energy_drift": 0.0,
         "min_earth_dist_au": 0.09124,
         "closest_body_id": 15,
         "bodies": [
           { "id": 0, "x": 0.0, "y": 0.0, "z": 0.0, "v": 0.0, "a": 0.0 },
           { "id": 1, "x": 1.49598e11, "y": 0.0, "z": 0.0, "v": 29785.1, "a": 5.9303e-3 }
         ]
       }
     ]
   }
   ```

---

## 5. Comandos de Compilación y Ejecución del Pipeline

Desde la raíz del proyecto ([`makefile`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/makefile)):

```bash
# 1. Compilar el binario híbrido (MPI + OpenMP + CUDA sm_89)
make

# 2. (Alternativa en nodos ARM sin GPU) Compilar en modo solo-CPU con stubs CUDA
make cpu

# 3. Ejecutar la simulación distribuida con 2 procesos MPI (1024 cuerpos, 8760 horas, muestreo cada 73 pasos)
mpirun -np 2 ./bin/simulator 1024 8760 73

# 4. Convertir el CSV de telemetría a JSON enriquecido para Three.js
make telemetry

# 5. Iniciar el servidor de desarrollo del visor 3D
make viewer
```

