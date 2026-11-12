# Documentación de Computación Paralela y Distribuida: Mapa Exacto de Implementación en Código

Este documento detalla **dónde, cómo y por qué** se aplica cada paradigma de computación de alto rendimiento (**Memoria Contigua SoA / Alineación L1**, **OpenMP Multihilo**, **Vectorización SIMD**, **Aceleración GPU con CUDA Shared Memory Tiling** y **Computación Distribuida con MPI**) dentro del código fuente del proyecto, especificando el archivo exacto, las líneas de código y los fragmentos implementados.

---

## 1. Resumen Taxonómico de Paralelismo y Distribución en el Proyecto

| Nivel / Paradigma | Tecnología / Primitiva | Archivo | Líneas Exactas | Complejidad / Propósito |
| :--- | :--- | :--- | :--- | :--- |
| **Jerarquía de Memoria** | Patrón **Structure of Arrays (SoA)** + Alineación `std::aligned_alloc(64)` | [`include/astrodynamics.h`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L41-L89) | `L41–L65`<br>`L74–L89` | Garantiza contigüidad espacial en caché L1 ($64\text{ B}$), coalescencia en *Warps* CUDA y envío de red sin serialización. |
| **Distribuido (Inicialización y Control)** | `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`, `MPI_Barrier`, `MPI_Wtime`, `MPI_Finalize` | [`src/main.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/main.cpp#L20-L169) | `L20–L25`<br>`L99–L100`<br>`L150–L169` | Coordinación del ciclo de vida del clúster heterogéneo (Nodo Maestro GPU + Nodos Trabajadores CPU). |
| **Distribuido (Partición de Dominio)** | Descomposición 1D equitativa con reparto de residuo (`counts` y `displs`) | [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L9-L27) | `L9–L27` | Balancea la carga $O(N^2/P)$ asignando a cada rango MPI un subconjunto contiguo `[displs[r], displs[r]+counts[r])`. |
| **Distribuido (Difusión Colectiva)** | `MPI_Bcast` sobre escalares y los 7 arreglos contiguos SoA | [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L29-L65) | `L40`<br>`L58–L64` | Difunde el catálogo inicial desde el Nodo Maestro (`rank == 0`) hacia todos los trabajadores en $O(\log P)$. |
| **Distribuido (Sincronización Global)** | `MPI_Allgatherv` con `MPI_IN_PLACE` (Zero-Serialization) | [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L71-L108) | `L91–L107` | Sincroniza globalmente las posiciones `pos_x, pos_y, pos_z` tras cada paso *Drift* en todos los nodos. |
| **Distribuido (Recolección I/O)** | `MPI_Gatherv` asimétrico hacia el Nodo Maestro | [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L110-L144) | `L127–L143` | Recolecta velocidades y aceleraciones en `rank == 0` únicamente al exportar telemetría a disco. |
| **Paralelismo Multihilo (CPU)** | `#pragma omp parallel for schedule(static)` + PRNG por hilo | [`src/utils_io.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L73-L116) | `L77–L116`<br>`L186–L195` | Generación sintética paralela libre de condiciones de carrera y volcado paralelo a memoria SoA. |
| **Paralelismo Multihilo + SIMD (CPU)** | `#pragma omp parallel for simd schedule(static)` + `__restrict__` | [`src/integrator.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L10-L91) | `L32–L37`<br>`L58–L63`<br>`L85–L90` | Paraleliza y vectoriza con AVX/NEON las fases *Kick Inicial*, *Drift* y *Kick Final* en $O(N/P)$. |
| **Paralelismo Anidado + Reducción SIMD (CPU)** | `#pragma omp parallel for schedule(static)` + `#pragma omp simd reduction(+:...)` | [`src/integrator.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L97-L162) | `L123–L161`<br>`L138–L155` | Evalúa las fuerzas gravitacionales $O(N^2/P)$ en nodos CPU/ARM repartiendo receptores por hilo y vectorizando fuentes. |
| **Paralelismo Masivo SIMT (GPU CUDA)** | `__global__` Kernel + `__shared__` Memory Tiling ($256\text{ hilos}$) + `__syncthreads()` | [`src/kernel.cu`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L47-L150) | `L47–L150` | Acelera en GPU el cálculo gravitacional $O(N^2/P)$ reduciendo en $256\times$ los accesos a VRAM global. |
| **Gestión VRAM y Bus PCIe (CUDA)** | `cudaMalloc` persistente y copias selectivas `cudaMemcpy` H2D / D2H | [`src/kernel.cu`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L156-L262) | `L156–L262` | Evita realojamientos por paso y transfiere por PCIe exclusivamente los subarreglos necesarios. |
| **Orquestación Híbrida Inter-Nodo** | Solapamiento concurrente GPU (`rank == 0`) + CPU OpenMP (`rank > 0`) | [`src/main.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/main.cpp#L102-L148) | `L108–L148` | Combina MPI, CUDA y OpenMP dentro de cada iteración del integrador simpléctico Leapfrog. |

---

## 2. Nivel de Memoria: Patrón Structure of Arrays (SoA) y Alineación a Caché

### Archivo: [`include/astrodynamics.h`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/astrodynamics.h#L41-L89) (Líneas `41–89`)
- **Tipo de Optimización:** Paralelismo a nivel de jerarquía de memoria (preparación para vectorización SIMD, coalescencia CUDA y transmisión directa MPI).
- **Código Implementado:**
  ```cpp
  // include/astrodynamics.h (Líneas 48-65)
  struct NBodySystem {
      int num_bodies;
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

  // include/astrodynamics.h (Líneas 74-89)
  inline double* allocate_aligned_array(int count) {
      if (count <= 0) return nullptr;
      std::size_t raw_bytes = static_cast<std::size_t>(count) * sizeof(double);
      std::size_t alignment = AstroConstants::CACHE_LINE_ALIGNMENT; // 64 bytes
      std::size_t aligned_bytes = ((raw_bytes + alignment - 1) / alignment) * alignment;

      void* ptr = std::aligned_alloc(alignment, aligned_bytes);
      if (!ptr) {
          throw std::bad_alloc();
      }
      std::memset(ptr, 0, aligned_bytes);
      return static_cast<double*>(ptr);
  }
  ```
- **Explicación Técnica:** Al almacenar todas las coordenadas `pos_x[0..N-1]` en un bloque contiguo alineado a múltiplos de $64\text{ bytes}$, cada línea de caché L1 contiene exactamente $8$ elementos `double` adyacentes. Esto permite que tanto las unidades vectoriales SIMD de la CPU como los *Warps* de la GPU lean datos a máxima velocidad de bus sin desperdiciar ancho de banda.

---

## 3. Paralelismo de Memoria Compartida y Vectorización SIMD (OpenMP)

### 3.1. Generación Sintética Paralela con PRNG Independiente por Hilo
- **Archivo:** [`src/utils_io.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L73-L116) (Líneas `73–116`)
- **Tipo de Paralelismo:** Paralelismo de datos multihilo en CPU (`#pragma omp parallel for schedule(static)`).
- **Código Implementado:**
  ```cpp
  // src/utils_io.cpp (Líneas 77-80 y 108-116)
  #pragma omp parallel for schedule(static)
  for (int i = 2; i < num_bodies; ++i) {
      std::mt19937_64 rng(static_cast<std::uint64_t>(seed) + static_cast<std::uint64_t>(i) * 2654435761ULL);
      // ... muestreo orbital y proyección con Método de Gauss ...
      sys.mass[i]  = std::pow(10.0, dist_log_mass(rng));
      sys.pos_x[i] = pos.x;
      sys.pos_y[i] = pos.y;
      sys.pos_z[i] = pos.z;
      sys.vel_x[i] = vx;
      sys.vel_y[i] = vy;
      sys.vel_z[i] = vz;
  }
  ```
- **Explicación Técnica:** En lugar de usar un generador aleatorio global protegido por un cerrojo (*mutex*) que serializaría los hilos, cada iteración $i$ instancia en la pila local del hilo su propio motor `std::mt19937_64` inicializado con un hash de Knuth (`seed + i * 2654435761ULL`). Así, la generación del catálogo es **100 % paralela, libre de condiciones de carrera y reproducible** sin importar cuántos hilos ejecuten el bucle.

---

### 3.2. Inicialización Paralela de Buffers SoA tras Lectura de Disco
- **Archivo:** [`src/utils_io.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/utils_io.cpp#L184-L195) (Líneas `184–195`)
- **Tipo de Paralelismo:** Paralelismo multihilo en memoria compartida (`#pragma omp parallel for schedule(static)`).
- **Código Implementado:**
  ```cpp
  // src/utils_io.cpp (Líneas 186-195)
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
  ```
- **Explicación Técnica:** Transpone en paralelo los registros leídos del CSV (`AoS` temporal en `records`) hacia los arreglos contiguos `SoA`, aprovechando además la política *first-touch* de asignación de páginas NUMA en Linux.

---

### 3.3. Integrador Numérico Leapfrog (Fases Kick y Drift con Multihilo + SIMD)
- **Archivo:** [`src/integrator.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L10-L91) (Líneas `10–38`, `40–64` y `66–91`)
- **Tipo de Paralelismo:** Paralelismo híbrido de hilos + vectorización SIMD (`#pragma omp parallel for simd schedule(static)`) con calificación `__restrict__`.
- **Código Implementado:**
  ```cpp
  // src/integrator.cpp (Líneas 21-38: Kick Inicial)
  double* __restrict__ vx = sys.vel_x;
  double* __restrict__ vy = sys.vel_y;
  double* __restrict__ vz = sys.vel_z;
  const double* __restrict__ ax = sys.acc_x;
  const double* __restrict__ ay = sys.acc_y;
  const double* __restrict__ az = sys.acc_z;

  #pragma omp parallel for simd schedule(static)
  for (int i = start_idx; i < end_idx; ++i) {
      vx[i] += ax[i] * half_dt;
      vy[i] += ay[i] * half_dt;
      vz[i] += az[i] * half_dt;
  }
  ```
  *(El mismo patrón `#pragma omp parallel for simd schedule(static)` se aplica en [`update_position_full_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L58-L63) en las líneas `58–63` y en [`update_velocity_final_step`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L85-L90) en las líneas `85–90`).*
- **Explicación Técnica:**
  1. `parallel for schedule(static)` divide el subrango local `[start_idx, end_idx)` equitativamente entre los núcleos de la CPU.
  2. `simd` instruye al compilador para empaquetar las operaciones `v[i] += a[i] * half_dt` en instrucciones vectoriales **FMA (*Fused Multiply-Add*)** (ej. `vfmadd231pd` en x86_64 AVX2/AVX-512 o `fmla` en ARM NEON).
  3. Los punteros `__restrict__` certifican al compilador que los arreglos de velocidad, posición y aceleración no se solapan en memoria.

---

### 3.4. Motor Gravitacional $O(N^2)$ en CPU con Reducción SIMD (Nodos Trabajadores ARM/CPU)
- **Archivo:** [`src/integrator.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/integrator.cpp#L97-L162) (Líneas `97–162`)
- **Tipo de Paralelismo:** Paralelismo de hilos en el bucle externo (`#pragma omp parallel for schedule(static)`, Línea `123`) combinado con reducción vectorial en registros en el bucle interno (`#pragma omp simd reduction(+:ax_acc, ay_acc, az_acc)`, Línea `138`).
- **Código Implementado:**
  ```cpp
  // src/integrator.cpp (Líneas 123-161)
  #pragma omp parallel for schedule(static)
  for (int i = start_idx; i < end_idx; ++i) {
      const double xi = px[i];
      const double yi = py[i];
      const double zi = pz[i];

      double ax_acc = 0.0;
      double ay_acc = 0.0;
      double az_acc = 0.0;

      #pragma omp simd reduction(+:ax_acc, ay_acc, az_acc)
      for (int j = 0; j < total_bodies; ++j) {
          const double dx = px[j] - xi;
          const double dy = py[j] - yi;
          const double dz = pz[j] - zi;

          const double dist_sq = (dx * dx) + (dy * dy) + (dz * dz) + eps2;
          const double inv_dist = 1.0 / std::sqrt(dist_sq);
          const double inv_dist_cube = inv_dist * inv_dist * inv_dist;
          const double s = mass[j] * inv_dist_cube;

          ax_acc += dx * s;
          ay_acc += dy * s;
          az_acc += dz * s;
      }

      ax_out[i] = G_const * ax_acc;
      ay_out[i] = G_const * ay_acc;
      az_out[i] = G_const * az_acc;
  }
  ```
- **Explicación Técnica:**
  - **Ausencia de *False Sharing*:** Cada hilo externo es propietario exclusivo del cuerpo receptor $i$ y acumula las fuerzas en variables escalares privadas en registros (`ax_acc, ay_acc, az_acc`), escribiendo en memoria RAM una sola vez al terminar el bucle interno.
  - **Eliminación de Ramificaciones (*Branchless SIMD*):** Al incluir el término de suavizado $\epsilon^2 > 0$ (`eps2`), cuando $i == j$ el vector diferencia $(\Delta x, \Delta y, \Delta z)$ vale exactamente $(0, 0, 0)$ y el denominador vale $\epsilon^3 \neq 0$, aportando $0.0$ a la suma sin necesidad de un condicional `if (i != j)` que destruiría la vectorización SIMD.

---

## 4. Paralelismo Masivo de Datos en GPU (CUDA + Shared Memory Tiling)

### 4.1. Kernel Gravitacional con Baldosas en Memoria Compartida (`__shared__`)
- **Archivo:** [`src/kernel.cu`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L47-L150) (Líneas `47–150`) y [`include/kernel.cuh`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/include/kernel.cuh#L8) (Línea `8`: `CUDA_BLOCK_SIZE = 256`)
- **Tipo de Paralelismo:** Paralelismo masivo **SIMT (*Single Instruction, Multiple Threads*)** en GPU con optimización de ancho de banda mediante **Shared Memory Tiling** y sincronización de barrera por bloque (`__syncthreads()`).
- **Código Implementado:**
  ```cuda
  // src/kernel.cu (Líneas 47-150)
  __global__ void compute_gravity_tiled_kernel(
      const double* __restrict__ d_mass,
      const double* __restrict__ d_px,
      const double* __restrict__ d_py,
      const double* __restrict__ d_pz,
      double* __restrict__ d_ax,
      double* __restrict__ d_ay,
      double* __restrict__ d_az,
      int total_bodies, int start_idx, int end_idx, double G_const, double eps2
  ) {
      __shared__ double sh_px[CUDA_BLOCK_SIZE];
      __shared__ double sh_py[CUDA_BLOCK_SIZE];
      __shared__ double sh_pz[CUDA_BLOCK_SIZE];
      __shared__ double sh_mass[CUDA_BLOCK_SIZE];

      const int tid = threadIdx.x;
      const int i = start_idx + blockIdx.x * blockDim.x + tid;
      const bool active_body = (i < end_idx);
      // ...
      const int num_tiles = (total_bodies + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE;

      for (int tile = 0; tile < num_tiles; ++tile) {
          const int j_idx = tile * CUDA_BLOCK_SIZE + tid;
          if (j_idx < total_bodies) {
              sh_px[tid]   = d_px[j_idx];
              sh_py[tid]   = d_py[j_idx];
              sh_pz[tid]   = d_pz[j_idx];
              sh_mass[tid] = d_mass[j_idx];
          } else {
              sh_px[tid] = 0.0; sh_py[tid] = 0.0; sh_pz[tid] = 0.0; sh_mass[tid] = 0.0;
          }

          __syncthreads(); // Barrera 1: Baldosa cargada en caché L1 compartida

          if (active_body) {
              #pragma unroll 8
              for (int k = 0; k < CUDA_BLOCK_SIZE; ++k) {
                  const double dx = sh_px[k] - xi;
                  const double dy = sh_py[k] - yi;
                  const double dz = sh_pz[k] - zi;
                  const double dist_sq = (dx * dx) + (dy * dy) + (dz * dz) + eps2;
                  const double inv_dist = rsqrt(dist_sq);
                  const double inv_dist_cube = inv_dist * inv_dist * inv_dist;
                  const double s = sh_mass[k] * inv_dist_cube;

                  ax_acc += dx * s;
                  ay_acc += dy * s;
                  az_acc += dz * s;
              }
          }

          __syncthreads(); // Barrera 2: Todos los warps terminaron de leer la baldosa actual
      }

      if (active_body) {
          d_ax[i] = G_const * ax_acc;
          d_ay[i] = G_const * ay_acc;
          d_az[i] = G_const * az_acc;
      }
  }
  ```
- **Explicación Técnica:**
  1. **Mapeo Hilo-Cuerpo:** Cada hilo CUDA calcula la aceleración total sobre un único cuerpo receptor `i = start_idx + blockIdx.x * 256 + threadIdx.x`.
  2. **Reducción de Tráfico a VRAM en $256\times$:** En una implementación ingenua, los $256$ hilos de un bloque solicitarían cada uno $N$ posiciones a la memoria global VRAM. Con *Shared Memory Tiling*, cada hilo `tid` carga **un solo cuerpo fuente** `j_idx` hacia los arreglos `__shared__` (alojados en la memoria SRAM L1 del *Streaming Multiprocessor* con latencia de $\sim 25\text{ ciclos}$ frente a $\sim 400\text{ ciclos}$ de la VRAM). Tras `__syncthreads()`, los $256$ hilos reutilizan esos datos desde la memoria compartida.
  3. **Intrínseca `rsqrt` y `#pragma unroll 8`:** Utiliza la unidad de funciones especiales (SFU) de la GPU para evaluar directamente $1/\sqrt{r_{ij}^2 + \epsilon^2}$ y desenrolla el bucle interno para maximizar el paralelismo a nivel de instrucción (ILP).

---

### 4.2. Gestión Persistente de VRAM y Transferencias Selectivas PCIe
- **Archivo:** [`src/kernel.cu`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L156-L262) (Líneas `156–262`)
- **Código y Líneas Clave:**
  - [`allocate_device_memory`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L156-L183) (Líneas `156–183`): Invoca `cudaMalloc` **una sola vez** antes del bucle temporal y copia `d_mass` de forma permanente (`cudaMemcpyHostToDevice`), evitando la sobrecarga del driver de NVIDIA en cada paso $\Delta t$.
  - [`copy_positions_H2D`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L201-L214) (Líneas `201–214`): Transfiere por el bus PCIe hacia la GPU únicamente los 3 arreglos de posición (`pos_x, pos_y, pos_z`).
  - [`copy_accelerations_D2H`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L216-L227) (Líneas `216–227`): Descarga desde la GPU hacia la RAM únicamente el segmento de aceleraciones calculado por el Nodo Maestro (`sys.acc_x + start_idx`, tamaño `active_count * sizeof(double)`), ahorrando ancho de banda en el bus PCIe.
  - [`compute_gravity_cuda`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/kernel.cu#L229-L262) (Líneas `229–262`): Calcula dinámicamente el tamaño de la cuadrícula CUDA (`grid_dim = (active_count + 255) / 256`, `block_dim = 256`) para el subdominio local del Nodo Maestro.

---

## 5. Computación Distribuida en Red (MPI — Message Passing Interface)

### 5.1. Partición Equitativa de Dominio 1D con Balanceo de Residuo
- **Archivo:** [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L9-L27) (Líneas `9–27`)
- **Tipo de Distribución:** Descomposición de dominio 1D sobre arreglos SoA.
- **Código Implementado:**
  ```cpp
  // src/network_mpi.cpp (Líneas 9-27)
  void compute_domain_partition_mpi(int total_bodies, int size, int* counts, int* displs) {
      const int base_count = total_bodies / size;
      const int remainder  = total_bodies % size;

      int current_displ = 0;
      for (int r = 0; r < size; ++r) {
          counts[r] = base_count + ((r < remainder) ? 1 : 0);
          displs[r] = current_displ;
          current_displ += counts[r];
      }
  }
  ```
- **Explicación Técnica:** Divide los $N$ cuerpos entre los `size` procesos MPI. Si $N$ no es múltiplo exacto de `size`, distribuye el residuo asignando $+1$ cuerpo a los primeros `remainder` rangos, garantizando que ningún nodo quede sobrecargado.

---

### 5.2. Difusión Colectiva del Catálogo Inicial (`MPI_Bcast`)
- **Archivo:** [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L29-L65) (Líneas `29–65`)
- **Primitiva MPI:** Comunicación colectiva Uno-a-Todos (`MPI_Bcast`, Líneas `40` y `58–64`).
- **Código Implementado:**
  ```cpp
  // src/network_mpi.cpp (Líneas 40-64)
  MPI_Bcast(&total_bodies, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (rank != 0) {
      sys = allocate_system_host(total_bodies);
  }
  compute_domain_partition_mpi(total_bodies, size, counts, displs);
  if (size <= 1) return;

  MPI_Bcast(sys.mass,  total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(sys.pos_x, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(sys.pos_y, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(sys.pos_z, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(sys.vel_x, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(sys.vel_y, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(sys.vel_z, total_bodies, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  ```

---

### 5.3. Sincronización Espacial Global Colectiva (`MPI_Allgatherv` In-Place)
- **Archivo:** [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L71-L108) (Líneas `71–108`)
- **Primitiva MPI:** Comunicación colectiva Todos-a-Todos de longitud variable en el lugar (`MPI_Allgatherv` con `MPI_IN_PLACE`, Líneas `91–107`).
- **Código Implementado:**
  ```cpp
  // src/network_mpi.cpp (Líneas 91-107)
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
  ```
- **Explicación Técnica:** Tras la fase *Drift*, cada nodo `rank` ha actualizado en su propia memoria local el segmento `sys.pos_x[displs[rank] .. displs[rank] + counts[rank] - 1]`. Al usar `MPI_IN_PLACE` junto con las tablas `counts` y `displs`, cada nodo transmite su bloque contiguo por red y recibe los bloques de los demás nodos directamente en las posiciones exactas de sus arreglos `pos_x`, `pos_y` y `pos_z`, sin buffers intermedios ni copias adicionales en RAM.

---

### 5.4. Recolección Asimétrica de Telemetría (`MPI_Gatherv`)
- **Archivo:** [`src/network_mpi.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/network_mpi.cpp#L110-L144) (Líneas `110–144`)
- **Primitiva MPI:** Comunicación colectiva Todos-a-Uno (`MPI_Gatherv`, Líneas `127–143`).
- **Explicación Técnica:** Durante los pasos ordinarios de integración no es necesario compartir por red las velocidades ni las aceleraciones (cada nodo mantiene las de su propio subdominio). Solo cuando `(step + 1) % telemetry_stride == 0`, los nodos trabajadores envían sus segmentos de velocidad y aceleración hacia `rank == 0` mediante `MPI_Gatherv` para que el Nodo Maestro escriba el archivo CSV consolidado.

---

## 6. Orquestación Híbrida Inter-Nodo (MPI + CUDA + OpenMP en [`src/main.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/main.cpp))

### Archivo: [`src/main.cpp`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/src/main.cpp#L102-L148) (Líneas `102–148`)
- **Tipo de Paralelismo:** **Solapamiento funcional y heterogéneo multinivel** (Red Distribuida MPI + GPU CUDA + CPU OpenMP SIMD).
- **Código Implementado:**
  ```cpp
  // src/main.cpp (Líneas 108-143)
  for (int step = 0; step < num_steps; ++step) {
      // Fase A (CPU - OpenMP + SIMD): Kick inicial sobre subdominio local
      update_velocity_half_step(sys, dt, local_displ, local_count);

      // Fase B (CPU - OpenMP + SIMD): Drift de posición sobre subdominio local
      update_position_full_step(sys, dt, local_displ, local_count);

      // Fase C (Red - MPI): Sincronización espacial global (MPI_Allgatherv)
      sync_boundaries_mpi(sys, rank, size, counts.data(), displs.data());

      // Fase D (Híbrida GPU CUDA en rank 0 / CPU OpenMP en rank > 0):
      if (rank == 0) {
          copy_positions_H2D(sys);
          compute_gravity_cuda(sys, local_displ, local_count);
          copy_accelerations_D2H(sys, local_displ, local_count);
      } else {
          compute_gravity_cpu(sys, dt, local_displ, local_count);
      }

      // Fase E (CPU - OpenMP + SIMD): Kick final sobre subdominio local
      update_velocity_final_step(sys, dt, local_displ, local_count);

      // Recolección periódica MPI_Gatherv e I/O centralizado en rank 0
      if ((step + 1) % telemetry_stride == 0) {
          gather_telemetry_state_mpi(sys, rank, size, counts.data(), displs.data());
          if (rank == 0) {
              const double sim_time_sec = static_cast<double>(step + 1) * dt;
              save_telemetry_csv(output_csv, sys, step + 1, sim_time_sec);
          }
      }
  }
  ```
- **Diagrama de Secuencia del Solapamiento Híbrido por Paso $\Delta t$:**

```mermaid
sequenceDiagram
    participant R0_CPU as Nodo Maestro (Rank 0: CPU OpenMP+SIMD)
    participant R0_GPU as Nodo Maestro (Rank 0: GPU CUDA sm_89)
    participant NET as Red Clúster (MPI_COMM_WORLD)
    participant R1_CPU as Nodos Workers (Rank 1..P-1: CPU OpenMP+SIMD)

    par Fase A y B: Integración Local O(N/P)
        R0_CPU->>R0_CPU: Kick Inicial + Drift [displs[0]..end[0]] (#pragma omp parallel for simd)
    and
        R1_CPU->>R1_CPU: Kick Inicial + Drift [displs[r]..end[r]] (#pragma omp parallel for simd)
    end

    R0_CPU->>NET: MPI_Allgatherv (MPI_IN_PLACE pos_x, pos_y, pos_z)
    R1_CPU->>NET: MPI_Allgatherv (MPI_IN_PLACE pos_x, pos_y, pos_z)
    NET-->>R0_CPU: N posiciones globales sincronizadas
    NET-->>R1_CPU: N posiciones globales sincronizadas

    par Fase D: Evaluación Gravitacional Heterogénea O(N²/P)
        R0_CPU->>R0_GPU: copy_positions_H2D (PCIe)
        R0_GPU->>R0_GPU: compute_gravity_tiled_kernel<<<grid, 256>>> (__shared__ L1 Tiling)
        R0_GPU-->>R0_CPU: copy_accelerations_D2H (Subrango Maestro)
    and
        R1_CPU->>R1_CPU: compute_gravity_cpu (#pragma omp parallel for + #pragma omp simd reduction)
    end

    par Fase E: Kick Final O(N/P)
        R0_CPU->>R0_CPU: update_velocity_final_step (#pragma omp parallel for simd)
    and
        R1_CPU->>R1_CPU: update_velocity_final_step (#pragma omp parallel for simd)
    end
```

