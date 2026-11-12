# Documentación de Arquitectura Frontend: Visor Científico 3D de Astrodinámica y Telemetría HPC

Este documento describe en detalle la arquitectura, el diseño de interfaz de usuario (UI/UX), los módulos TypeScript y el funcionamiento interno del visor interactivo 3D ubicado en [`astrodynamics-viewer/`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer).

---

## 1. Propósito y Filosofía de Diseño

El frontend es una **consola de instrumentación científica y diagnóstico de Computación de Alto Rendimiento (HPC)** construida con **Three.js**, **TypeScript** y **Vite**. Su objetivo es doble:

1. **Demostración de Computación Paralela y Distribuida:** Permitir observar visualmente sobre la nube de $N = 1024$ cuerpos cómo el motor en C++ particiona el dominio entre nodos de red (**MPI**), cómo agrupa los cuerpos en baldosas (*tiles*) de memoria compartida de $256$ hilos en la GPU (**CUDA `sm_89`**) y cómo alinea cada índice en arreglos contiguos de $64\text{ bytes}$ (**Structure of Arrays — SoA** para **OpenMP SIMD**).
2. **Análisis Astrodinámico y Verificación Simpléctica:** Reproducir la evolución orbital de $1\text{ año juliano}$ ($8760\text{ horas}$), diferenciando las familias orbitales de Asteroides Cercanos a la Tierra (**Atón**, **Apolo**, **Amor** y **PHAs**), trazando elipses keplerianas osculatrices analíticas y verificando en tiempo real la conservación de la energía mecánica total ($\Delta E / E_0$) del integrador simpléctico **Leapfrog (Verlet de Velocidad)**.

### Sistema de Diseño Aplicado (UI/UX Pro Max)
- **Estética OLED de Bajo Ruido Visual:** Paleta de alto contraste sobre negro profundo (`#020617`) y paneles translúcidos (`rgba(9, 13, 24, 0.90)`) con bordes estructurales de `1px` (`rgba(148, 163, 184, 0.16)`), evitando degradados decorativos o elementos superfluos.
- **Tipografía de Precisión:** Combinación de `Fira Sans` para encabezados de instrumentación y `Fira Code` con `font-variant-numeric: tabular-nums` para todos los vectores físicos, garantizando que las cifras numéricas nunca desplacen el layout al actualizarse a $60\text{ FPS}$.
- **Iconografía 100 % Vectorial (SVG):** Todos los controles de transporte, topología de red y capas astronómicas utilizan iconos SVG técnicos de trazo uniforme, sin emplear emojis.

---

## 2. Estructura Modular del Proyecto Frontend

```plaintext
astrodynamics-viewer/
├── index.html                  # Estructura DOM, estilos CSS de la consola e instrumentación HUD
├── package.json                # Dependencias (three, typescript, vite) y scripts de construcción
├── tsconfig.json               # Configuración estricta de TypeScript (ES2022)
├── public/
│   └── data/
│       └── telemetry.json      # Telemetría por épocas e invariantes orbitales generados desde C++
└── src/
    ├── main.ts                 # Orquestador de arranque, Raycasting 3D y bucle requestAnimationFrame
    ├── dataLoader.ts           # Descarga de JSON, tipado de telemetría y partición de dominio MPI
    ├── sceneManager.ts         # Escena Three.js, cámara Z-up eclíptica, luces y grilla en UA
    ├── particleSystem.ts       # InstancedMesh (GPU), elipses keplerianas, estelas y red MPI 3D
    └── uiControls.ts           # Eventos de interfaz, tabla MPI, inspector SoA y gráfico simpléctico
```

---

## 3. Desglose de la Página y Componentes Visuales ([`index.html`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/index.html))

La interfaz se organiza en **cuatro regiones periféricas acopladas** alrededor del lienzo WebGL a pantalla completa (`#canvas-container`), dejando despejado el centro para la inspección tridimensional:

```mermaid
flowchart TD
    subgraph UI["Consola WebGL + HUD Científico (index.html)"]
        TOP["Barra Superior de Telemetría Global (.top-bar)\nPaso Leapfrog | Época Física | Conservación |ΔE/E₀| | Alerta Mín. Δ⊕ | FPS | Toggle Paneles"]
        LEFT["Panel Izquierdo: Computación Paralela y Distribuida (.dock-left)\n1. Modo de Color 3D (MPI / NEA / CUDA / |v|)\n2. Tabla Interactiva de Partición MPI (2, 4, 8 Nodos)\n3. Toggles: Red MPI_Allgatherv & Traza SoA\n4. Fases del Bucle Híbrido Leapfrog + Métricas PCIe/Red"]
        VIEWPORT["Lienzo Central 3D (#canvas-container)\nSol + Tierra + 1022 NEAs (InstancedMesh) + Grilla UA + Elipses + Raycaster"]
        RIGHT["Panel Derecho: Astrodinámica e Inspector (.dock-right)\n1. Capas Astronómicas (Grilla UA, Estelas, Kepler, Vectores v, PHAs)\n2. Cámara y Marco de Referencia (3D, XY, XZ / Sol, Tierra, Activo)\n3. Inspector de Cuerpo + Tira de Memoria SoA / Warp CUDA\n4. Sparkline Simpléctico en Vivo (ΔE/E₀ y Δ⊕)"]
        BOTTOM["Barra Inferior de Transporte Temporal (.bottom-bar)\nReset (t=0) | Paso -1 | Play/Pause | Paso +1 | Slider de Interpolación | Velocidad (0.25x–4x)"]
    end

    TOP --> VIEWPORT
    LEFT --> VIEWPORT
    RIGHT --> VIEWPORT
    VIEWPORT --> BOTTOM
```

### 3.1. Barra Superior de Estado y Telemetría Global (`.top-bar`)
Ubicada en la parte superior ([`index.html`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/index.html#L446-L491)), presenta en todo momento los indicadores críticos de la corrida:
- **Identificador de Arquitectura:** Muestra el estado activo del motor (`MPI_Allgatherv · CUDA sm_89 · OpenMP SIMD`).
- **Paso Leapfrog (`#metric-step`):** Paso de integración actual interpolado respecto al total (`0000 / 8760`).
- **Época Física (`#metric-time-days`):** Tiempo físico acumulado en días y horas julianas ($\Delta t = 3600\text{ s}$).
- **Conservación Simpléctica (`#metric-energy-drift`):** Deriva relativa de la energía mecánica total $\left|\frac{E(t) - E(0)}{E(0)}\right|$, confirmando que el integrador de segundo orden no degrada las órbitas.
- **Botón de Aproximación Mínima a la Tierra (`#btn-closest-earth`):** Muestra en tiempo real qué asteroide del catálogo se encuentra más cerca de la Tierra en Unidades Astronómicas ($\text{UA}$) y Distancias Lunares ($\text{LD}$). **Al hacer clic sobre él, el visor selecciona y enfoca automáticamente dicho asteroide en 3D.**
- **Contador de Rendimiento (`#metric-fps`) y Conmutador de Paneles (`#btn-toggle-hud`):** Permite ocultar ambos paneles laterales (`.hud-collapsed`) para disfrutar de una vista limpia a pantalla completa.

---

### 3.2. Panel Izquierdo: Computación Paralela y Distribuida (`.dock-left`)
Diseñado específicamente para exponer la arquitectura HPC del motor C++ ([`index.html`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/index.html#L494-L621)):

1. **Selector de Modo de Partición / Color 3D (`[data-color-mode]`):**
   - **`Dominio MPI`:** Colorea cada partícula según el nodo de red (`Rank 0..P-1`) responsable de integrar su física.
   - **`Grupos NEA`:** Colorea por familia orbital astronómica (**Sol** en dorado, **Tierra** en cian, **Atón** en naranja, **Apolo** en esmeralda y **Amor** en índigo).
   - **`Tiles CUDA (256)`:** Colorea los $1024$ cuerpos en bloques contiguos de $256$ hilos (`Tile 0: [0..255]`, `Tile 1: [256..511]`, `Tile 2: [512..767]`, `Tile 3: [768..1023]`), reflejando exactamente cómo el kernel CUDA carga baldosas en la memoria compartida `__shared__` de la GPU.
   - **`Campo |v| (km/s)`:** Aplica un mapa de calor continuo según la velocidad orbital instantánea (azul en el afelio lento $\sim 18\text{ km/s}$ hasta rojo en el perihelio rápido $> 38\text{ km/s}$).
   - **Leyenda Dinámica (`#color-mode-legend`):** Se actualiza automáticamente explicando el código de colores activo.

2. **Partición Distribuida MPI (`[data-mpi-size]` y `#mpi-partition-tbody`):**
   - Permite conmutar en vivo la topología del clúster entre **`2 Nodos`**, **`4 Nodos`** y **`8 Nodos`** MPI.
   - Muestra la tabla exacta de partición 1D (`Rank`, `Motor Hardware` [GPU `sm_89` en Rank 0 vs CPU `OpenMP SIMD` en Workers], `Rango SoA [displ..end]` y `Conteo`).
   - **Aislamiento Interactivo de Subdominio:** Al hacer clic sobre cualquier fila de la tabla (`Rank 0`, `Rank 1`, etc.), el visor atenúa en el espacio 3D el resto del universo y **destaca únicamente el subconjunto de asteroides procesado por ese nodo MPI**. El botón **`Todos`** restaura la vista global.

3. **Primitivas de Red y Memoria (`#btn-toggle-mpi-sync` y `#btn-toggle-soa`):**
   - **`Red MPI_Allgatherv`:** Dibuja en el espacio 3D los centroides geométricos del subdominio de cada nodo MPI (marcadores octaédricos), enlaces hacia sus asteroides locales y el anillo de sincronización colectiva que representa la llamada `MPI_Allgatherv` de la Fase C.
   - **`Traza SoA / Warp`:** Muestra u oculta la tira de mapeo de hardware y memoria alineada en el inspector.

4. **Monitor del Bucle Leapfrog K-D-K y Ancho de Banda:**
   - Documenta las 5 etapas ejecutadas por cada paso $\Delta t$ (`omp parallel for simd` $\rightarrow$ `MPI_Allgatherv` $\rightarrow$ `CUDA __shared__ [256] / OMP`) y calcula dinámicamente los pares gravitacionales evaluados ($N^2 = 1,048,576\text{ pares/paso}$), la carga aritmética ($\approx 20.97\text{ MFLOP/paso}$), el tráfico por el bus PCIe (`H2D + D2H`) y el tamaño del mensaje de red en `MPI_Allgatherv`.

---

### 3.3. Panel Derecho: Astrodinámica e Inspector de Estado (`.dock-right`)
Dedicado a la exploración astronómica y física de precisión ([`index.html`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/index.html#L624-L746)):

1. **Capas de Visualización Astronómica:**
   - **`Grilla Eclíptica (UA)` (`#btn-layer-grid`):** Activa o desactiva los anillos concéntricos de referencia heliocéntrica en el plano $XY$ ($0.5\text{ UA}$, frontera interior $0.7\text{ UA}$, órbita terrestre $1.0\text{ UA}$, $1.5\text{ UA}$, frontera exterior $1.8\text{ UA}$ y $2.2\text{ UA}$) junto con el eje del Equinoccio Vernal ($\Upsilon$).
   - **`Estelas Orbitales` (`#btn-layer-trails`):** Dibuja la cola histórica de movimiento de los cuerpos a lo largo de los últimos fotogramas.
   - **`Elipse Kepleriana` (`#btn-layer-kepler`):** Calcula y traza en 3D la **órbita kepleriana osculatriz completa ($360^\circ$)** del cuerpo seleccionado a partir de su posición $\vec{r}$ y velocidad $\vec{v}$ instantáneas.
   - **`Vectores Velocidad` (`#btn-layer-velocity`):** Renderiza vectores tangentes 3D proporcionales a $\vec{v}$ sobre los cuerpos.
   - **`Resaltar PHAs + Puente Tierra (MOID Δ⊕)` (`#btn-layer-pha`):** Destaca en rojo carmesí los Asteroides Potencialmente Peligrosos (PHAs) y traza una línea punteada de telemetría directa en 3D entre la Tierra (`ID 1`) y el asteroide seleccionado/más cercano.

2. **Cámara y Marco de Referencia:**
   - **Proyecciones Geométricas (`[data-cam-preset]`):**
     - `3D Oblicua`: Perspectiva heliocéntrica general.
     - `Cenital XY`: Vista desde el Polo Norte Eclíptico ($+Z$) perpendicular al plano orbital para apreciar excentricidades y cruces de órbita.
     - `Perfil XZ`: Vista de canto sobre el plano eclíptico para observar la dispersión vertical de inclinaciones ($i \in [-15^\circ, +15^\circ]$).
   - **Anclaje de Seguimiento (`[data-follow-mode]`):** Permite fijar el pivote de la cámara en el **`Sol (Origen)`**, **`Seguir Tierra`** en su movimiento anual o **`Seguir Activo`** (viajar junto al asteroide seleccionado).

3. **Inspector de Cuerpo y Tira de Memoria SoA:**
   - Permite seleccionar cualquier cuerpo haciendo **clic directamente sobre él en el espacio 3D** (mediante `THREE.Raycaster`), usando los botones rápidos (**`Sol (0)`**, **`Tierra (1)`**, **`Mín Δ⊕`**, **`Sig. PHA`**) o ingresando su índice `0..1023` en `#input-body-id`.
   - Muestra en tiempo real:
     - Radio heliocéntrico $r$ ($\text{UA}$) y distancia a la Tierra $\Delta_{\oplus}$ ($\text{UA}$ y Distancias Lunares $\text{LD}$).
     - Magnitud de velocidad orbital $|\vec{v}|$ ($\text{km/s}$) y aceleración gravitacional neta $|\vec{a}|$ ($\text{mm/s}^2$).
     - Elementos keplerianos: semieje mayor $a$, excentricidad $e$, inclinación $i$, período $P$ ($\text{días}$), vector cartesiano $(x, y, z)$ y masa en $\text{kg}$.
   - **Tira de Mapeo de Hardware (`#soa-memory-strip`):** Revela para el cuerpo seleccionado su **`MPI Rank`**, su **`CUDA Block / Thread / Warp`** (`B = id / 256`, `T = id % 256`, `W = T / 32`) y su desplazamiento exacto en bytes (`+id * 8 B`) y número de línea de caché L1 (`64B #id/8`) dentro de la estructura `NBodySystem`.

4. **Gráfico Simpléctico en Tiempo Real (`#symplectic-sparkline`):**
   - Lienzo HTML5 Canvas 2D que grafica simultáneamente la curva de conservación de energía ($\Delta E / E_0$, en verde esmeralda) y la evolución de la distancia mínima a la Tierra ($\Delta_{\oplus}(t)$, en cian), con un cabezal blanco vertical sincronizado con el instante actual.

---

### 3.4. Barra Inferior de Transporte y Línea de Tiempo (`.bottom-bar`)
Ubicada en la parte inferior ([`index.html`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/index.html#L749-L814)):
- **Controles de Reproducción:** Reinicio a $t=0$ (`#btn-reset`), retroceso de 1 fotograma (`#btn-step-prev` o tecla `←`), reproducción/pausa (`#btn-play-pause` o `Barra Espaciadora`) y avance de 1 fotograma (`#btn-step-next` o tecla `→`).
- **Slider de Interpolación Continua (`#timeline-slider`):** Permite desplazarse con precisión sub-fotograma (`step="0.05"`) a lo largo de las $8760\text{ horas}$ simuladas.
- **Selector de Velocidad (`[data-speed]`):** Escala la velocidad de reproducción entre `0.25x`, `0.5x`, `1x`, `2x` y `4x`.

---

## 4. Arquitectura de los Módulos TypeScript (`src/`)

### 4.1. [`src/dataLoader.ts`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/dataLoader.ts)
- Define las constantes físicas de escala: `AU_TO_METERS = 1.495978707e11` y `SCENE_UNITS_PER_AU = 10.0` ($1\text{ UA} = 10\text{ unidades}$ en Three.js).
- Exporta [`computeMpiDomainPartition`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/dataLoader.ts#L88-L112) y [`getBodyMpiRank`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/dataLoader.ts#L117-L124), reproduciendo con exactitud matemática el reparto de cuerpos `counts[r]` y `displs[r]` del backend C++.
- Exporta [`loadTelemetryData`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/dataLoader.ts#L126-L208), que realiza la petición `fetch('/data/telemetry.json')`, valida los arreglos de fotogramas y garantiza retrocompatibilidad incluso si se carga un JSON mínimo sin metadatos precalculados.

### 4.2. [`src/sceneManager.ts`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/sceneManager.ts)
- En [`SceneManager`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/sceneManager.ts#L17-L246), configura `camera.up.set(0, 0, 1)` para que el plano eclíptico $XY$ del motor físico C++ sea horizontal y el Polo Norte Eclíptico apunte hacia $+Z$, evitando permutaciones artificiales de coordenadas.
- Construye mediante [`createEclipticGrid`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/sceneManager.ts#L81-L157) los anillos graduados en Unidades Astronómicas, los rayos acimutales cada $30^\circ$ y el campo estelar de fondo ([`createBackgroundStarfield`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/sceneManager.ts#L162-L203)).
- Gestiona el seguimiento suave del objetivo de cámara en [`updateCameraTracking`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/sceneManager.ts#L219-L234) trasladando simultáneamente `controls.target` y `camera.position` sin perder el ángulo de observación del usuario.

### 4.3. [`src/particleSystem.ts`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/particleSystem.ts)
- **Renderizado Instanciado en GPU:** Utiliza un único objeto `THREE.InstancedMesh` (`neaInstancedMesh`) con `THREE.DynamicDrawUsage` para dibujar los $1022$ asteroides en una sola llamada de renderizado (*single draw call*), logrando tasas sostenidas de $60\text{–}120\text{ FPS}$.
- **Interpolación Sub-Fotograma ([`updateFrame`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/particleSystem.ts#L228-L353)):** Dado un tiempo flotante `frameFloat`, interpola linealmente posición, rapidez y aceleración entre el fotograma $\lfloor t \rfloor$ y $\lceil t \rceil$:
  $$\vec{r}(\alpha) = \vec{r}_k + \alpha (\vec{r}_{k+1} - \vec{r}_k), \quad \alpha = t - \lfloor t \rfloor \in [0, 1)$$
- **Cálculo Analítico de la Elipse Osculatriz ([`computeOsculatingOrbitPoints`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/particleSystem.ts#L389-L445)):** A partir de $(\vec{r}, \vec{v})$, calcula el vector momento angular específico $\vec{h} = \vec{r} \times \vec{v}$, el vector de excentricidad de Laplace-Runge-Lenz $\vec{e} = \frac{\vec{v} \times \vec{h}}{\mu_{\odot}} - \frac{\vec{r}}{|\vec{r}|}$ y la base ortonormal perifocal $(\hat{P}, \hat{Q})$ para evaluar la ecuación cónica $r(\nu) = \frac{h^2/\mu_{\odot}}{1 + e\cos\nu}$ en $160$ segmentos alrededor del Sol.

### 4.4. [`src/uiControls.ts`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/uiControls.ts) y [`src/main.ts`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/main.ts)
- [`UIControls`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/uiControls.ts#L21-L492) enlaza todos los botones del DOM con los métodos de `ParticleSystem` y `SceneManager`, regenera la tabla MPI, actualiza el inspector de memoria SoA y dibuja el gráfico Canvas en [`drawSymplecticSparkline`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/uiControls.ts#L431-L491).
- [`bootstrap`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/main.ts#L16-L115) en `main.ts` coordina la carga asíncrona inicial, distingue clics de selección 3D respecto a arrastres de cámara (`moveDist <= 5 px`) para invocar [`pickBodyFromRaycaster`](file:///home/mikey/Documentos/Programming/ProyectoCompYParalela/astrodynamics-viewer/src/particleSystem.ts#L604-L619) y ejecuta el bucle principal `requestAnimationFrame`.

