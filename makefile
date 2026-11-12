# ============================================================================
# Makefile - Propagador Astrodinámico N-Cuerpos (MPI + CUDA + OpenMP)
# ============================================================================

# Compiladores
CXX  = mpicxx
NVCC = nvcc

# Directorios de cabeceras
INCLUDES = -Iinclude

# Banderas de optimización extrema (-O3), OpenMP y estándar C++17
CXXFLAGS  = -O3 -fopenmp -std=c++17 -Wall $(INCLUDES)
# sm_89 corresponde a la arquitectura NVIDIA Ada Lovelace (RTX 4050)
NVCCFLAGS = -O3 -std=c++17 -arch=sm_89 $(INCLUDES)

# Librerías de enlace para el runtime de CUDA
LDFLAGS = -L/usr/local/cuda/lib64 -lcudart

# Archivos objeto del proyecto
OBJS = src/main.o \
       src/utils_io.o \
       src/integrator.o \
       src/network_mpi.o \
       src/kernel.o

TARGET = bin/simulator
CPU_SRCS = src/main.cpp src/utils_io.cpp src/integrator.cpp src/network_mpi.cpp

.PHONY: all cpu clean run telemetry viewer

all: $(TARGET)

# Compilación solo-CPU para nodos trabajadores ARM sin GPU (activa stubs con -DNO_CUDA)
cpu:
	@mkdir -p bin data/input data/output
	$(CXX) $(CXXFLAGS) -DNO_CUDA -o $(TARGET) $(CPU_SRCS)

# Regla principal de enlazado híbrido (MPI + OpenMP + CUDA)
$(TARGET): $(OBJS)
	@mkdir -p bin data/input data/output
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LDFLAGS)

# Regla para compilar módulos C++ (MPI + OpenMP + SIMD)
src/%.o: src/%.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Regla para compilar kernels CUDA (Device VRAM + Shared Memory Tiling)
src/%.o: src/%.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Ejecución local de prueba con 2 procesos MPI
run: $(TARGET)
	mpirun -np 2 ./$(TARGET)

# Conversión de la telemetría CSV (C++) a JSON estructurado por épocas para Three.js
telemetry:
	python3 scripts/convert_telemetry.py --input data/output/telemetry_t0.csv --output astrodynamics-viewer/public/data/telemetry.json

# Levantar el servidor de desarrollo local del visor científico 3D (Vite + Three.js)
viewer:
	cd astrodynamics-viewer && npm run dev

# Limpieza de artefactos de compilación
clean:
	rm -f src/*.o $(TARGET)
