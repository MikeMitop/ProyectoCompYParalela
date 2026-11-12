# Propagador Astrodinámico N-Cuerpos para Asteroides Cercanos a la Tierra (NEAs)

**Arquitectura Híbrida de Alto Rendimiento (HPC): MPI + CUDA (`sm_89`) + OpenMP + SIMD y Consola Científica 3D (Three.js / WebGL)**

---

## 1. Descripción General del Proyecto

Este proyecto implementa un **propagador orbital gravitacional de $N$-cuerpos ($O(N^2)$)** en precisión doble (`FP64`, IEEE 754) diseñado para simular la evolución dinámica de un enjambre de **$N = 1024$ cuerpos celestes** (Sol, Tierra y $1022$ Asteroides Cercanos a la Tierra — NEAs de las familias **Atón**, **Apolo**, **Amor** y **PHAs**) a lo largo de **1 año juliano ($8760\text{ horas}$, $\Delta t = 3600\text{ s}$)**.

El motor numérico está construido en **C++17** y **CUDA**, combinando tres niveles de paralelismo y distribución para resolver el cuello de botella cuadrático $O(N^2)$, junto con un pipeline analítico en **Python** y un **Visor Científico Interactivo 3D en Three.js / TypeScript**:

```mermaid
flowchart LR
    subgraph STAGE1["1. Catálogo y Memoria SoA (C++ / OpenMP)"]
        CSV_IN["data/input/neas_initial_state.csv\n(Condiciones Iniciales J2000)"]
        GEN["generate_synthetic_neas_catalog()\nMétodo de Gauss + Semillas PRNG por hilo"]
        SOA["Memoria Host Alineada (64B)\nstruct NBodySystem (SoA)"]
        CSV_IN -->|Lectura o Fallback| GEN --> SOA
    end

    subgraph STAGE2["2. Motor Híbrido HPC (MPI + CUDA + OpenMP)"]
        BCAST["distribute_initial_catalog_mpi()\nMPI_Bcast + Partición 1D (counts/displs)"]
        LOOP["Integrador Simpléctico Leapfrog K-D-K\n1. Kick v(t+dt/2) [OpenMP SIMD]\n2. Drift r(t+dt) [OpenMP SIMD]\n3. Sync Global r [MPI_Allgatherv]\n4. Gravedad O(N²) [CUDA Tile 256 / OpenMP]\n5. Kick Final v(t+dt) [OpenMP SIMD]"]
        GATHER["gather_telemetry_state_mpi()\nMPI_Gatherv hacia Rank 0"]
        CSV_OUT["data/output/telemetry_t0.csv\n(Vectores de Estado por Época)"]
        SOA --> BCAST --> LOOP --> GATHER --> CSV_OUT
    end

    subgraph STAGE3["3. Pipeline Analítico y Visor 3D"]
        PY["scripts/convert_telemetry.py\nElementos Keplerianos (a, e, i, q, Q)\nConservación Simpléctica ΔE/E₀"]
        JSON["astrodynamics-viewer/public/data/telemetry.json"]
        WEB["Visor Científico 3D (Three.js + Vite)\nInstancedMesh GPU + Telemetría HPC"]
        CSV_OUT --> PY --> JSON --> WEB
    end
```

---

## 2. Documentación Técnica Detallada (`docs/`)

Toda la documentación arquitectónica, matemática y de implementación línea por línea se encuentra en el directorio [`docs/`](docs/):

1. 📄 **[Documentación del Proyecto Astrodinámico (`docs/Documentación del Proyecto Astrodinámico.md`)](docs/Documentación%20del%20Proyecto%20Astrodinámico.md)**
   - Planteamiento del problema $O(N^2)$, arquitectura de hardware heterogénea, estrategia de paralelización y formulación matemática (Método de Gauss, Ley de Gravitación Universal con suavizado $\epsilon$ e Integrador Simpléctico Leapfrog).
2. ⚡ **[Mapa Exacto de Computación Paralela y Distribuida (`docs/explicacion-computacion-y-paralelismo.md`)](docs/explicacion-computacion-y-paralelismo.md)**
   - Referencia exhaustiva con archivos y líneas exactas de código para:
     - **Jerarquía de Memoria:** Patrón *Structure of Arrays (SoA)* con alineación a línea de caché L1 de $64\text{ bytes}$ (`std::aligned_alloc(64)`).
     - **Paso de Mensajes en Red (MPI):** `MPI_Bcast`, descomposición 1D equitativa (`counts`/`displs`), sincronización espacial `MPI_Allgatherv` con `MPI_IN_PLACE` (*Zero-Serialization*) y recolección asimétrica `MPI_Gatherv`.
     - **Aceleración GPU (CUDA `sm_89`):** Reserva persistente en VRAM y kernel gravitacional con *Shared Memory Tiling* (`__shared__` de $256\text{ hilos}$ por bloque y barreras `__syncthreads()`), reduciendo en $256\times$ el tráfico a VRAM global.
     - **Multihilo y Vectorización (OpenMP + SIMD):** `#pragma omp parallel for simd` en las fases *Kick-Drift-Kick* y `#pragma omp simd reduction(+:ax_i,ay_i,az_i)` en el motor gravitacional de CPU/ARM.
3. 🔧 **[Arquitectura Backend y Pipeline de Datos (`docs/explicacion-backend.md`)](docs/explicacion-backend.md)**
   - Diseño modular del motor en C++/CUDA (`include/` y `src/`), esquema de archivos CSV/JSON, deducción de elementos orbitales keplerianos osculatrices y auditoría de conservación de energía mecánica ($\Delta E / E_0$).
4. 🖥️ **[Arquitectura Frontend: Visor Científico 3D (`docs/explicacion-frontend.md`)](docs/explicacion-frontend.md)**
   - Documentación del visor WebGL en Three.js + TypeScript (`astrodynamics-viewer/`), renderizado por instancias en GPU (`THREE.InstancedMesh`), modos de coloreado (**Topología MPI**, **Baldosas CUDA**, **Familias NEA**, **Velocidad Heliocéntrica**), inspector de memoria SoA y gráfica simpléctica en tiempo real.

---

## 3. Estructura del Repositorio

```plaintext
ProyectoCompYParalela/
├── include/
│   ├── astrodynamics.h         # Constantes físicas (SI), estructura SoA alineada a 64B y Método de Gauss
│   ├── integrator.h            # Interfaz del integrador simpléctico Leapfrog (K-D-K) y gravedad CPU
│   ├── kernel.cuh              # Interfaz CUDA (VRAM persistente, H2D/D2H, Tiling) y stubs -DNO_CUDA
│   ├── network_mpi.h           # Primitivas de red MPI (partición 1D, Bcast, Allgatherv, Gatherv)
│   └── utils_io.h              # Lectura/escritura CSV y generador sintético paralelo de NEAs
├── src/
│   ├── main.cpp                # Orquestador híbrido principal (MPI + CUDA en Rank 0 + OpenMP en Rank > 0)
│   ├── integrator.cpp          # Implementación Leapfrog y gravedad O(N²) en CPU con OpenMP + SIMD
│   ├── kernel.cu               # Kernel CUDA O(N²) con Shared Memory Tiling (256 hilos, sm_89)
│   ├── network_mpi.cpp         # Comunicación colectiva MPI_Bcast, MPI_Allgatherv y MPI_Gatherv
│   └── utils_io.cpp            # Persistencia CSV y síntesis orbital con PRNG independiente por hilo
├── scripts/
│   └── convert_telemetry.py    # Conversor analítico CSV -> JSON (elementos keplerianos y energía ΔE/E₀)
├── astrodynamics-viewer/       # Consola de visualización científica 3D (Three.js + TypeScript + Vite)
│   ├── index.html              # Interfaz HUD e instrumentación HPC
│   ├── package.json            # Configuración de paquetes frontend
│   ├── public/data/            # Telemetría procesada lista para visualización (telemetry.json)
│   └── src/                    # Módulos TypeScript (main, dataLoader, sceneManager, particleSystem, uiControls)
├── data/
│   ├── input/                  # Catálogo inicial J2000 (neas_initial_state.csv)
│   └── output/                 # Telemetría generada por el motor C++ (telemetry_t0.csv)
├── docs/                       # Documentación técnica completa del proyecto
├── Dockerfile                  # Imagen Ubuntu 24.04 + OpenMPI + OpenSSH para clúster distribuido en contenedores
├── hostfile                    # Mapa de topología de nodos MPI
└── makefile                    # Automatización de compilación híbrida (CUDA), solo-CPU (-DNO_CUDA) y visor
```

---

## 4. Modelo Matemático Implementado

### 4.1. Condiciones Iniciales (Método de Gauss)
A partir de la distancia geocéntrica $\rho_2$, ascensión recta $\alpha_2$, declinación $\delta_2$ y el vector heliocéntrico terrestre $\vec{R}_2$:

$$\vec{\rho}_i = \rho_i (\cos\alpha_i \cos\delta_i\,\hat{i} + \sin\alpha_i \cos\delta_i\,\hat{j} + \sin\delta_i\,\hat{k}), \qquad \vec{r}_2 = \vec{\rho}_2 - \vec{R}_2$$

$$\vec{v}_2 = \frac{f_1\vec{r}_3 - f_3\vec{r}_1}{f_1 g_3 - f_3 g_1}$$

### 4.2. Aceleración Gravitacional de $N$-Cuerpos con Suavizado ($\epsilon$)
Para cada cuerpo receptor $i \in [0, N)$, la aceleración gravitacional neta inducida por los $N$ cuerpos fuente $j$ es:

$$\vec{a}_i = G \sum_{j=0}^{N-1} \frac{m_j}{\left(\|\vec{r}_j - \vec{r}_i\|^2 + \epsilon^2\right)^{3/2}} (\vec{r}_j - \vec{r}_i)$$

donde $G = 6.67430 \times 10^{-11}\text{ m}^3\,\text{kg}^{-1}\,\text{s}^{-2}$ y $\epsilon^2 = 10^6\text{ m}^2$ previene singularidades numéricas cuando $i = j$.

### 4.3. Integrador Simpléctico Leapfrog (Verlet de Velocidad — Esquema *Kick-Drift-Kick*)
1. **Kick Inicial ($\Delta t / 2$):** $\vec{v}_i\left(t + \frac{\Delta t}{2}\right) = \vec{v}_i(t) + \vec{a}_i(t)\frac{\Delta t}{2}$
2. **Drift ($\Delta t$):** $\vec{r}_i(t + \Delta t) = \vec{r}_i(t) + \vec{v}_i\left(t + \frac{\Delta t}{2}\right)\Delta t$
3. **Sincronización Espacial Global (`MPI_Allgatherv`):** Reconstrucción en memoria SoA de $\vec{r}(t + \Delta t)$ en todos los nodos del clúster.
4. **Evaluación Gravitacional Híbrida:** Cálculo de $\vec{a}_i(t + \Delta t)$ en **GPU CUDA (`rank == 0`)** y **CPU OpenMP + SIMD (`rank > 0`)**.
5. **Kick Final ($\Delta t / 2$):** $\vec{v}_i(t + \Delta t) = \vec{v}_i\left(t + \frac{\Delta t}{2}\right) + \vec{a}_i(t + \Delta t)\frac{\Delta t}{2}$

---

## 5. Guía de Compilación y Ejecución

### 5.1. Compilación y Ejecución Híbrida Local (MPI + CUDA + OpenMP)
Requiere `mpicxx` (OpenMPI) y `nvcc` (NVIDIA CUDA Toolkit):

```bash
# En Fedora Linux, cargar el módulo de OpenMPI si no está en el PATH por defecto:
source /etc/profile.d/modules.sh && module load mpi/openmpi-x86_64

# Compilar el motor híbrido (C++17 + OpenMP + CUDA sm_89)
make

# Ejecutar simulación con 2 procesos MPI (Rank 0 en GPU RTX 4050 + Rank 1 en CPU OpenMP)
mpirun -hostfile hostfile -np 2 ./bin/simulator 1024 8760
```

### 5.2. Compilación Solo-CPU para Nodos Trabajadores sin GPU (`-DNO_CUDA`)
Para nodos trabajadores (ej. servidores ARM o contenedores sin GPU NVIDIA), la regla `make cpu` activa automáticamente los *stubs* en [`include/kernel.cuh`](include/kernel.cuh) mediante la bandera `-DNO_CUDA`:

```bash
make cpu
mpirun -np 2 ./bin/simulator 1024 100
```

### 5.3. Despliegue Distribuido sobre Red TCP/IP en Clúster Docker
El repositorio incluye un [`Dockerfile`](Dockerfile) para levantar un clúster de múltiples nodos interconectados por SSH sobre una subred puente aislada (`172.28.0.0/16`):

```bash
# 1. Crear red aislada y construir imagen del nodo MPI
docker network inspect cluster_net >/dev/null 2>&1 || docker network create --subnet=172.28.0.0/16 cluster_net
docker build -t mpi-node .

# 2. Levantar nodo maestro (172.28.0.10) y nodo trabajador (172.28.0.11)
docker rm -f mpi-master mpi-worker 2>/dev/null || true
docker run -d --name mpi-master --net cluster_net --ip 172.28.0.10 mpi-node
docker run -d --name mpi-worker --net cluster_net --ip 172.28.0.11 mpi-node

# 3. Compilar con -DNO_CUDA y ejecutar simulación distribuida por red TCP/IP
docker exec mpi-master mkdir -p /app
docker cp . mpi-master:/app/
docker exec mpi-master bash -c "cd /app && make clean && make cpu"
docker exec mpi-master bash -c "rsync -az /app/ root@172.28.0.11:/app/"
docker exec mpi-master bash -c "echo -e '172.28.0.10 slots=1\n172.28.0.11 slots=1' > /app/hostfile_docker"
docker exec mpi-master mpirun --allow-run-as-root -wdir /app -hostfile /app/hostfile_docker -np 2 /app/bin/simulator 1024 100
```

### 5.4. Pipeline de Telemetría y Visor Científico 3D (Three.js)
```bash
# 1. Convertir telemetría CSV de C++ a JSON estructurado con elementos keplerianos
make telemetry

# 2. Iniciar el servidor web interactivo 3D en http://localhost:5173
cd astrodynamics-viewer
npm install
npm run dev
```

---

## 6. Resultados de Rendimiento y Precisión Numérica

| Escenario de Ejecución | Nodos MPI | Motor Nodo 0 (`Rank 0`) | Motor Nodo 1 (`Rank 1`) | Pasos ($\Delta t = 3600\text{ s}$) | Tiempo de Ejecución | Deriva Energética $\|\Delta E / E_0\|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clúster Híbrido Local (1 Año Juliano)** | 2 | GPU NVIDIA RTX 4050 (`CUDA sm_89`) | CPU (`OpenMP + SIMD`) | $8760$ | **$13.65\text{ s}$** | $\le 1.38 \times 10^{-7}$ |
| **Clúster Híbrido Local (Prueba Rápida)** | 2 | GPU NVIDIA RTX 4050 (`CUDA sm_89`) | CPU (`OpenMP + SIMD`) | $100$ | **$0.162\text{ s}$** | $\sim 10^{-8}$ |
| **Clúster Docker TCP/IP (`172.28.0.0/16`)** | 2 | CPU (`-DNO_CUDA` OpenMP) | CPU (`OpenMP + SIMD`) | $100$ | **$0.991\text{ s}$** | $\sim 10^{-8}$ |
