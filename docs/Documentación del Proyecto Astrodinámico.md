# Propagador Astrodinámico N-Cuerpos para Asteroides Cercanos a la Tierra (NEAs)

## Arquitectura Híbrida: MPI \+ CUDA \+ OpenMP

---

## 1\. Definición y Alcance del Proyecto

### 1.1. Planteamiento del Problema

La simulación de la evolución temporal de múltiples cuerpos celestes bajo su influencia gravitacional mutua es un problema clásico de N-cuerpos. El cálculo directo de estas fuerzas gravitacionales presenta una complejidad temporal de $O({N}^{2})$, lo que significa que el costo computacional crece cuadráticamente con el número de asteroides. La ejecución secuencial tradicional en CPU se vuelve un cuello de botella prohibitivo para simular enjambres masivos a largo plazo, haciendo indispensable el uso de técnicas de computación de alto rendimiento (HPC).

### 1.2. Objetivo General

Desarrollar un simulador orbital distribuido, programado en C/C++, que optimice la resolución del problema de N-cuerpos delegando y orquestando la carga computacional a través de redes de nodos mediante MPI, aceleración masiva por hardware con CUDA y ejecución multihilo en procesador utilizando OpenMP.

### 1.3. Alcance y Limitaciones

* **Enfoque en Rendimiento:** El sistema prioriza la optimización algorítmica y el manejo de memoria a bajo nivel. No se implementará renderizado gráfico 3D en tiempo real.  
* **Salida de Datos:** El resultado será telemetría pura (archivos CSV/HDF5 con vectores de estado) que podrá ser consumida por herramientas analíticas o graficada a posteriori.  
* **Dominio Físico:** Se modelarán interacciones gravitacionales sin colisiones inelásticas.

---

## 2\. Arquitectura de Hardware y Despliegue

La infraestructura física operará bajo un modelo de clúster heterogéneo:

* **Nodo Maestro (Procesamiento Híbrido CPU/GPU):**  
  * *Entorno:* Local (ej. Fedora Linux).  
  * *Hardware:* CPU multinúcleo y GPU NVIDIA (ej. RTX 4050 con 6GB VRAM).  
  * *Rol:* Orquestador principal. Procesa el "núcleo denso" del sistema solar (Sol, planetas, asteroides interiores) enviando la carga matemática pesada a la GPU.  
* **Nodos Trabajadores (Procesamiento Distribuido):**  
  * *Entorno:* Instancias en la nube (ej. Oracle Cloud ARM Ampere).  
  * *Rol:* Procesan cuadrantes espaciales periféricos utilizando paralelismo de CPU, comunicándose con el maestro a través de la red.

---

## 3\. Estrategia de Paralelización y Distribución

El sistema implementa una arquitectura híbrida para resolver cuellos de botella en tres niveles distintos:

### 3.1. Descomposición de Dominio (MPI \- Nivel Macro)

El volumen total del universo de simulación se fragmenta geométricamente.

* **Halo Exchange:** Se utilizará un patrón de intercambio de mensajes donde los nodos solo comparten por red las posiciones y velocidades de los cuerpos que cruzan las fronteras de su dominio computacional, minimizando la latencia de red.

### 3.2. Paralelismo Masivo de Datos (CUDA \- Nivel Micro)

El cálculo iterativo de aceleraciones gravitacionales $O({N}^{2})$ se ejecuta en la GPU.

* **Optimización de Memoria (Tiling):** Para evitar la saturación del bus de memoria global, el *kernel* de CUDA dividirá la matriz de interacciones en baldosas (tiles), cargando subconjuntos de datos en la memoria compartida ultrarrápida (L1) de los Streaming Multiprocessors.

### 3.3. Concurrencia Funcional (OpenMP \- Nivel Intermedio)

Se aplicará el patrón de *Compute Overlap* (Solapamiento de Cómputo).

* Mientras la GPU emplea sus recursos en calcular las fuerzas del tiempo $T$, la CPU paralelizará el integrador numérico (actualización de posiciones $x,y,z$ y velocidades ${v}_{x},{v}_{y},{v}_{z}$) correspondiente al tiempo $T-1$ distribuyendo las iteraciones del bucle for a través de sus núcleos físicos.

---

## 4\. Diseño de Software y Estructuras de Datos

### 4.1. Disposición de Memoria: SoA vs AoS

Para garantizar un rendimiento óptimo en la jerarquía de memoria (caché de CPU y VRAM de GPU), los datos **no** se estructurarán como objetos individuales (Array of Structures \- AoS). En su lugar, se implementará el patrón **Structure of Arrays (SoA)**:

```c
// Estructura SoA para coalescencia de memoria
struct NBodySystem {
    int num_bodies;
    float* mass;
    float* pos_x;
    float* pos_y;
    float* pos_z;
    float* vel_x;
    float* vel_y;
    float* vel_z;
};
```

Esta disposición garantiza que los hilos concurrentes accedan a bloques de memoria contiguos.

### 4.2. Patrones de Diseño

* **Strategy Pattern:** Se definirá una interfaz común para el motor de integración. Esto permitirá cambiar la precisión de la simulación alternando entre integradores como Euler, Leapfrog o Verlet sin modificar el motor de cálculo de fuerzas.

---

## 5\. Modelo Matemático (Por desarrollar)

*Esta sección detallará las ecuaciones de Newton, la constante gravitacional $G$, el suavizado (softening parameter) para evitar singularidades matemáticas en divisiones por cero, y el funcionamiento del integrador numérico elegido.*

&nbsp;

### 1\. Ecuaciones del Método de Gauss (Condiciones Iniciales)

&nbsp;

Vector de posición geocéntrica del asteroide expresado en coordenadas esféricas:

&nbsp;

**${\vec{\rho }}_{i}={\rho }_{i}(\cos {\alpha }_{i}\cos {\delta }_{i}\hat{i}+\sin {\alpha }_{i}\cos {\delta }_{i}\hat{j}+\sin {\delta }_{i}\hat{k})={\rho }_{i}{\hat{u}}_{i}$**

&nbsp;

&nbsp;

Vector de posición heliocéntrica (respecto al Sol):

&nbsp;

${\vec{r}}_{2}={\rho }_{2}{\hat{u}}_{2}-{\vec{R}}_{2}$

&nbsp;

&nbsp;

Vector de estado de velocidad (calculado mediante los coeficientes de Lagrange $f$ y $g$):

&nbsp;

${\vec{v}}_{2}=\frac{{f}_{1}{\vec{r}}_{3}-{f}_{3}{\vec{r}}_{1}}{{f}_{1}{g}_{3}-{f}_{3}{g}_{1}}$

&nbsp;

&nbsp;

&nbsp;

### &nbsp;2\. Ecuaciones Gravitacionales de N-Cuerpos (Modelo Físico para CUDA)

&nbsp;

Fuerza gravitacional vectorial entre dos cuerpos $i$ y $j$ (Ley de Gravitación Universal):

&nbsp;

${\vec{F}}_{ij}=G\frac{{m}_{i}{m}_{j}}{|{\vec{r}}_{ij}{|}^{3}}{\vec{r}}_{ij}$

&nbsp;

&nbsp;

Fuerza neta total ejercida sobre el cuerpo $i$ por el resto del enjambre (Complejidad $O({N}^{2})$):

&nbsp;

${\vec{F}}_{i}=\sum\limits_{j\ne i}^{N}G\frac{{m}_{i}{m}_{j}}{|{\vec{r}}_{j}-{\vec{r}}_{i}{|}^{3}}({\vec{r}}_{j}-{\vec{r}}_{i})$

&nbsp;

&nbsp;

Aceleración neta del cuerpo $i$ incluyendo el parámetro de suavizado ($\epsilon$) para evitar singularidades (colisiones algorítmicas):

&nbsp;

${\vec{a}}_{i}=\sum\limits_{j\ne i}^{N}G\frac{{m}_{j}}{(|{\vec{r}}_{j}-{\vec{r}}_{i}{|}^{2}+{\epsilon }^{2}{)}^{3/2}}({\vec{r}}_{j}-{\vec{r}}_{i})$

&nbsp;

&nbsp;

&nbsp;

### &nbsp;3\. Integrador Numérico Simpléctico (Leapfrog / Verlet de Velocidad)

&nbsp;

Fase 1 \- Kick (Actualización de medio paso de velocidad con la aceleración actual):

&nbsp;

${\vec{v}}_{i}\left({t+\frac{\Delta t}{2}}\right)={\vec{v}}_{i}(t)+{\vec{a}}_{i}(t)\frac{\Delta t}{2}$

&nbsp;

&nbsp;

Fase 2 \- Drift (Actualización del paso completo de posición):

&nbsp;

${\vec{r}}_{i}(t+\Delta t)={\vec{r}}_{i}(t)+{\vec{v}}_{i}\left({t+\frac{\Delta t}{2}}\right)\Delta t$

&nbsp;

&nbsp;

Fase 3 \- Evaluación Gravitacional:

\*(En este punto se invoca el Kernel de CUDA para recalcular ${\vec{a}}_{i}(t+\Delta t)$ usando las nuevas posiciones).\*

&nbsp;

Fase 4 \- Kick Final (Actualización del medio paso de velocidad restante):

&nbsp;

${\vec{v}}_{i}(t+\Delta t)={\vec{v}}_{i}\left({t+\frac{\Delta t}{2}}\right)+{\vec{a}}_{i}(t+\Delta t)\frac{\Delta t}{2}$

&nbsp;

&nbsp;

&nbsp;