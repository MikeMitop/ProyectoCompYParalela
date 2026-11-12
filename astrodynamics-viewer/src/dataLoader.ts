/**
 * dataLoader.ts
 * -------------
 * Módulo encargado de descargar, validar y estructurar la telemetría JSON
 * generada a partir de la salida tabular C++ (data/output/telemetry_t0.csv).
 * Incluye utilidades para calcular la partición de dominio MPI (idéntica a
 * compute_domain_partition_mpi en src/network_mpi.cpp) y clasificación orbital.
 */

export const AU_TO_METERS = 1.495978707e11;
export const SCENE_UNITS_PER_AU = 10.0; // 1 UA = 10 unidades en el espacio 3D de Three.js
export const METERS_TO_SCENE = SCENE_UNITS_PER_AU / AU_TO_METERS;

export type OrbitClass = 'Sun' | 'Earth' | 'Aten' | 'Apollo' | 'Amor';

export type ColorMode = 'mpi' | 'astronomy' | 'cuda' | 'velocity';

export interface BodyCatalogEntry {
  id: number;
  name: string;
  orbit_class: OrbitClass;
  mass: number;
  a_au: number;
  ecc: number;
  inc_deg: number;
  q_au: number;
  Q_au: number;
  period_days: number;
  pha: boolean;
}

export interface FrameBodyState {
  id: number;
  x: number; // Posición heliocéntrica X [m]
  y: number; // Posición heliocéntrica Y [m]
  z: number; // Posición heliocéntrica Z [m]
  v?: number; // Magnitud de velocidad [m/s]
  a?: number; // Magnitud de aceleración gravitacional [m/s^2]
}

export interface TelemetryFrame {
  step: number;
  time_s?: number;
  energy_k?: number;
  energy_u?: number;
  energy_drift?: number;
  min_earth_dist_au?: number;
  closest_body_id?: number;
  bodies: FrameBodyState[];
}

export interface HpcMetadata {
  architecture: string;
  memory_layout: string;
  cuda_block_size: number;
  cuda_warps_per_block: number;
  softening_eps_m: number;
  integrator: string;
  mpi_collective: string;
}

export interface TelemetryDataset {
  total_steps: number;
  num_frames: number;
  num_bodies: number;
  dt: number;
  step_stride: number;
  hpc_metadata: HpcMetadata;
  catalog: BodyCatalogEntry[];
  frames: TelemetryFrame[];
}

export interface MpiPartitionEntry {
  rank: number;
  count: number;
  displ: number;
  end: number;
  role: string;
  arch: string;
  colorHex: string;
}

export const MPI_RANK_COLORS = [
  '#38bdf8', // Rank 0: Nodo Maestro (GPU CUDA sm_89 + OpenMP) - Cyan
  '#f59e0b', // Rank 1: Worker 1 (ARM Ampere OpenMP SIMD) - Amber
  '#a855f7', // Rank 2: Worker 2 (ARM Ampere OpenMP SIMD) - Purple
  '#10b981', // Rank 3: Worker 3 (ARM Ampere OpenMP SIMD) - Emerald
  '#f43f5e', // Rank 4: Worker 4 - Rose
  '#3b82f6', // Rank 5: Worker 5 - Blue
  '#eab308', // Rank 6: Worker 6 - Yellow
  '#14b8a6', // Rank 7: Worker 7 - Teal
];

export const CUDA_TILE_COLORS = [
  '#22d3ee', // Tile / Block 0 (Bodies 0..255)
  '#818cf8', // Tile / Block 1 (Bodies 256..511)
  '#34d399', // Tile / Block 2 (Bodies 512..767)
  '#fb923c', // Tile / Block 3 (Bodies 768..1023)
  '#f472b6', // Tile / Block 4+
];

export const ORBIT_CLASS_COLORS: Record<OrbitClass, string> = {
  Sun: '#fbbf24',    // Sol G2V
  Earth: '#38bdf8',  // Tierra (1.0 UA)
  Aten: '#f97316',   // Grupo Atón (a < 1.0 UA)
  Apollo: '#22c55e', // Grupo Apolo (a >= 1.0 UA, q <= 1.017 UA)
  Amor: '#818cf8',   // Grupo Amor (1.017 < q <= 1.3 UA)
};

/**
 * Réplica exacta en TypeScript de `compute_domain_partition_mpi` (src/network_mpi.cpp).
 * Calcula `counts` y `displs` para `size` procesos en MPI_COMM_WORLD sobre el arreglo SoA.
 */
export function computeMpiDomainPartition(totalBodies: number, mpiSize: number): MpiPartitionEntry[] {
  const baseCount = Math.floor(totalBodies / mpiSize);
  const remainder = totalBodies % mpiSize;
  const partitions: MpiPartitionEntry[] = [];

  let currentDispl = 0;
  for (let r = 0; r < mpiSize; r++) {
    const count = baseCount + (r < remainder ? 1 : 0);
    const displ = currentDispl;
    currentDispl += count;

    partitions.push({
      rank: r,
      count,
      displ,
      end: displ + count - 1,
      role: r === 0 ? 'Maestro (GPU CUDA + OpenMP)' : `Worker ${r} (CPU OpenMP SIMD)`,
      arch: r === 0 ? 'x86_64 + RTX 4050 (sm_89)' : 'ARM64 Ampere (OCI / Docker)',
      colorHex: MPI_RANK_COLORS[r % MPI_RANK_COLORS.length],
    });
  }

  return partitions;
}

/**
 * Determina a qué rango MPI pertenece el cuerpo `bodyId` dada una tabla de partición.
 */
export function getBodyMpiRank(bodyId: number, partitions: MpiPartitionEntry[]): number {
  for (let i = 0; i < partitions.length; i++) {
    const p = partitions[i];
    if (bodyId >= p.displ && bodyId <= p.end) {
      return p.rank;
    }
  }
  return 0;
}

/**
 * Carga y normaliza el archivo `telemetry.json` desde `public/data/telemetry.json`.
 * Soporta tanto el formato enriquecido del pipeline como el formato base `{ total_steps, dt, frames }`.
 */
export async function loadTelemetryData(url = '/data/telemetry.json'): Promise<TelemetryDataset> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Error HTTP ${response.status} al descargar ${url}`);
  }

  const raw = await response.json();
  const frames: TelemetryFrame[] = Array.isArray(raw.frames) ? raw.frames : [];
  if (frames.length === 0) {
    throw new Error('El archivo telemetry.json no contiene fotogramas en "frames".');
  }

  const numBodies = raw.num_bodies ?? frames[0].bodies.length;
  const dt = raw.dt ?? 3600;
  const stepStride =
    raw.step_stride ??
    (frames.length >= 2 ? Math.max(1, frames[1].step - frames[0].step) : 10);

  // Si el JSON proviene de una conversión mínima sin catálogo precalculado, lo sintetizamos al vuelo
  let catalog: BodyCatalogEntry[] = Array.isArray(raw.catalog) ? raw.catalog : [];
  if (catalog.length === 0) {
    const firstBodies = frames[0].bodies;
    catalog = firstBodies.map((b) => {
      const rMeters = Math.sqrt(b.x * b.x + b.y * b.y + b.z * b.z);
      const rAu = rMeters / AU_TO_METERS;
      const incRad = rMeters > 0 ? Math.asin(Math.max(-1, Math.min(1, b.z / rMeters))) : 0;
      let orbitClass: OrbitClass = 'Apollo';
      if (b.id === 0) orbitClass = 'Sun';
      else if (b.id === 1) orbitClass = 'Earth';
      else if (rAu < 0.98) orbitClass = 'Aten';
      else if (rAu > 1.15) orbitClass = 'Amor';

      return {
        id: b.id,
        name: b.id === 0 ? 'Sol (G2V)' : b.id === 1 ? 'Tierra (Terra)' : `NEA-${String(b.id).padStart(4, '0')}`,
        orbit_class: orbitClass,
        mass: b.id === 0 ? 1.98847e30 : b.id === 1 ? 5.9722e24 : 2.5e12,
        a_au: Number(rAu.toFixed(4)),
        ecc: 0.04,
        inc_deg: Number(((incRad * 180) / Math.PI).toFixed(2)),
        q_au: Number((rAu * 0.96).toFixed(4)),
        Q_au: Number((rAu * 1.04).toFixed(4)),
        period_days: Number((365.25 * Math.pow(Math.max(0.1, rAu), 1.5)).toFixed(1)),
        pha: b.id > 1 && Math.abs(rAu - 1.0) < 0.04,
      };
    });
  }

  // Asegurar que cada fotograma tenga time_s y métricas derivadas
  for (let f = 0; f < frames.length; f++) {
    const frame = frames[f];
    if (frame.time_s === undefined) {
      frame.time_s = frame.step * dt;
    }
    if (frame.min_earth_dist_au === undefined && frame.bodies.length > 2) {
      const earth = frame.bodies[1];
      let minDistSq = Infinity;
      let closestId = 2;
      for (let i = 2; i < frame.bodies.length; i++) {
        const b = frame.bodies[i];
        const dx = b.x - earth.x;
        const dy = b.y - earth.y;
        const dz = b.z - earth.z;
        const dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < minDistSq) {
          minDistSq = dSq;
          closestId = b.id;
        }
      }
      frame.min_earth_dist_au = Math.sqrt(minDistSq) / AU_TO_METERS;
      frame.closest_body_id = closestId;
    }
  }

  return {
    total_steps: raw.total_steps ?? frames[frames.length - 1].step,
    num_frames: frames.length,
    num_bodies: numBodies,
    dt,
    step_stride: stepStride,
    hpc_metadata: raw.hpc_metadata ?? {
      architecture: 'Hybrid MPI + CUDA (sm_89) + OpenMP SIMD',
      memory_layout: 'Structure of Arrays (SoA, 64-byte Aligned)',
      cuda_block_size: 256,
      cuda_warps_per_block: 8,
      softening_eps_m: 1000.0,
      integrator: 'Symplectic Leapfrog (Velocity Verlet K-D-K)',
      mpi_collective: 'MPI_Allgatherv (In-Place Zero-Serialization)',
    },
    catalog,
    frames,
  };
}

