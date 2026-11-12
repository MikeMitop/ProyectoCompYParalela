/**
 * particleSystem.ts
 * -----------------
 * Gestión de mallas 3D (InstancedMesh de alto rendimiento para el enjambre de NEAs,
 * esferas dedicadas para el Sol y la Tierra) y capas de visualización científica:
 *  - Modos de coloración: Dominio MPI, Clasificación Astronómica NEA, Tiles CUDA (256), Campo |v|
 *  - Filtro de aislamiento por rango MPI (subdominio local [displs[r], displs[r]+counts[r]))
 *  - Topología de sincronización colectiva MPI_Allgatherv en 3D
 *  - Estelas orbitales históricas, elipse kepleriana osculatriz, vectores de velocidad y línea MOID/PHA
 */

import * as THREE from 'three';
import {
  AU_TO_METERS,
  BodyCatalogEntry,
  ColorMode,
  CUDA_TILE_COLORS,
  METERS_TO_SCENE,
  MpiPartitionEntry,
  ORBIT_CLASS_COLORS,
  SCENE_UNITS_PER_AU,
  TelemetryDataset,
  computeMpiDomainPartition,
  getBodyMpiRank,
} from './dataLoader';

const G_CONST = 6.67430e-11;
const SOLAR_MASS = 1.98847e30;
const MU_SUN = G_CONST * SOLAR_MASS;

export interface InterpolatedBodyTelemetry {
  id: number;
  name: string;
  orbitClass: string;
  pha: boolean;
  mass: number;
  xMeters: number;
  yMeters: number;
  zMeters: number;
  rAu: number;
  earthDistAu: number;
  earthDistLd: number; // Distancias lunares (1 LD = 384,400 km)
  vx: number;
  vy: number;
  vz: number;
  vMagKmS: number;
  aMagMmS2: number;
  mpiRank: number;
  cudaBlock: number;
  cudaThread: number;
  cudaWarp: number;
  soaByteOffset: number;
  cacheLineIndex: number;
  catalogEntry: BodyCatalogEntry;
}

export class ParticleSystem {
  private readonly scene: THREE.Scene;
  private readonly dataset: TelemetryDataset;

  // Mallas principales
  private readonly sunMesh: THREE.Mesh;
  private readonly sunCoronaSprite: THREE.Sprite;
  private readonly earthMesh: THREE.Mesh;
  private readonly neaInstancedMesh: THREE.InstancedMesh;
  private readonly dummy = new THREE.Object3D();

  // Capas de superposición astronómica y HPC
  private readonly trailsGroup: THREE.Group;
  private readonly velocityLines: THREE.LineSegments;
  private readonly keplerOrbitLine: THREE.Line;
  private readonly earthOrbitLine: THREE.Line;
  private readonly phaBridgeLine: THREE.Line;
  private readonly selectionReticle: THREE.Group;
  private readonly mpiSyncGroup: THREE.Group;

  // Estado actual interpolado en coordenadas de escena y metros
  private readonly currentPosMeters: Float64Array;
  private readonly currentVelMeters: Float64Array;
  private readonly currentSpeedMS: Float64Array;
  private readonly currentAccMS2: Float64Array;

  // Configuración visual interactiva
  private colorMode: ColorMode = 'mpi';
  private mpiSize = 2;
  private mpiPartitions: MpiPartitionEntry[];
  private isolatedMpiRank: number | null = null;
  private selectedBodyId = 1; // Por defecto inspecciona la Tierra (ID 1)
  private currentFrameFloat = 0;

  // Banderas de visibilidad de capas
  private trailsVisible = true;
  private keplerOrbitVisible = true;
  private velocityVectorsVisible = false;
  private phaHighlight = false;
  private mpiSyncVisible = false;

  constructor(scene: THREE.Scene, dataset: TelemetryDataset) {
    this.scene = scene;
    this.dataset = dataset;

    const n = dataset.num_bodies;
    this.currentPosMeters = new Float64Array(n * 3);
    this.currentVelMeters = new Float64Array(n * 3);
    this.currentSpeedMS = new Float64Array(n);
    this.currentAccMS2 = new Float64Array(n);

    this.mpiPartitions = computeMpiDomainPartition(n, this.mpiSize);

    // 1. Cuerpo 0: Sol (G2V) en el origen heliocéntrico
    const sunGeom = new THREE.SphereGeometry(0.42, 32, 32);
    const sunMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
    this.sunMesh = new THREE.Mesh(sunGeom, sunMat);
    this.sunMesh.name = 'Body_0_Sun';
    this.scene.add(this.sunMesh);

    this.sunCoronaSprite = this.createSolarGlowSprite();
    this.sunMesh.add(this.sunCoronaSprite);

    // 2. Cuerpo 1: Tierra (1.0 UA)
    const earthGeom = new THREE.SphereGeometry(0.22, 24, 24);
    const earthMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.65,
      roughness: 0.3,
      metalness: 0.1,
    });
    this.earthMesh = new THREE.Mesh(earthGeom, earthMat);
    this.earthMesh.name = 'Body_1_Earth';
    this.scene.add(this.earthMesh);

    // 3. Cuerpos 2..N-1: Enjambre de Asteroides Cercanos a la Tierra (InstancedMesh)
    const neaGeom = new THREE.IcosahedronGeometry(0.095, 1);
    const neaMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.45,
      metalness: 0.15,
    });
    this.neaInstancedMesh = new THREE.InstancedMesh(neaGeom, neaMat, n);
    this.neaInstancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.neaInstancedMesh.name = 'NEA_Swarm_Instanced';
    this.scene.add(this.neaInstancedMesh);

    // 4. Órbita kepleriana de referencia de la Tierra (1.0 UA) y del cuerpo seleccionado
    this.earthOrbitLine = this.createCircularReferenceOrbit(1.0 * SCENE_UNITS_PER_AU, 0x0ea5e9, 0.4);
    this.scene.add(this.earthOrbitLine);

    const keplerGeom = new THREE.BufferGeometry();
    const keplerMat = new THREE.LineBasicMaterial({
      color: 0x22c55e,
      transparent: true,
      opacity: 0.85,
    });
    this.keplerOrbitLine = new THREE.Line(keplerGeom, keplerMat);
    this.scene.add(this.keplerOrbitLine);

    // 5. Grupo de estelas orbitales dinámicas
    this.trailsGroup = new THREE.Group();
    this.scene.add(this.trailsGroup);

    // 6. Vectores de velocidad tangencial
    const velGeom = new THREE.BufferGeometry();
    velGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 6), 3));
    const velMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.55,
    });
    this.velocityLines = new THREE.LineSegments(velGeom, velMat);
    this.velocityLines.visible = this.velocityVectorsVisible;
    this.scene.add(this.velocityLines);

    // 7. Puente de telemetría Tierra <-> Asteroide cercano/seleccionado (MOID / Delta_Earth)
    const phaGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(),
      new THREE.Vector3(),
    ]);
    const phaMat = new THREE.LineDashedMaterial({
      color: 0xf43f5e,
      dashSize: 0.25,
      gapSize: 0.15,
      transparent: true,
      opacity: 0.85,
    });
    this.phaBridgeLine = new THREE.Line(phaGeom, phaMat);
    this.scene.add(this.phaBridgeLine);

    // 8. Retícula 3D de selección de cuerpo
    this.selectionReticle = this.createSelectionReticle();
    this.scene.add(this.selectionReticle);

    // 9. Visualizador de sincronización de red MPI_Allgatherv
    this.mpiSyncGroup = new THREE.Group();
    this.mpiSyncGroup.visible = this.mpiSyncVisible;
    this.scene.add(this.mpiSyncGroup);

    // Inicializar colores y estado en el fotograma 0
    this.refreshBodyColors();
    this.updateFrame(0);
  }

  private createSolarGlowSprite(): THREE.Sprite {
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d')!;
    const grad = ctx.createRadialGradient(64, 64, 6, 64, 64, 64);
    grad.addColorStop(0.0, 'rgba(254, 243, 199, 1.0)');
    grad.addColorStop(0.25, 'rgba(251, 191, 36, 0.65)');
    grad.addColorStop(0.6, 'rgba(217, 119, 6, 0.18)');
    grad.addColorStop(1.0, 'rgba(2, 6, 23, 0.0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);

    const texture = new THREE.CanvasTexture(canvas);
    const mat = new THREE.SpriteMaterial({
      map: texture,
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(2.4, 2.4, 1.0);
    return sprite;
  }

  private createCircularReferenceOrbit(radius: number, colorHex: number, opacity: number): THREE.Line {
    const pts: THREE.Vector3[] = [];
    const segs = 160;
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * radius, Math.sin(a) * radius, 0));
    }
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity });
    return new THREE.Line(geom, mat);
  }

  private createSelectionReticle(): THREE.Group {
    const group = new THREE.Group();
    const r = 0.36;
    const segs = 32;
    const ptsXY: THREE.Vector3[] = [];
    const ptsXZ: THREE.Vector3[] = [];
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      ptsXY.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0));
      ptsXZ.push(new THREE.Vector3(Math.cos(a) * r, 0, Math.sin(a) * r));
    }
    const mat = new THREE.LineBasicMaterial({ color: 0x22c55e, transparent: true, opacity: 0.9 });
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ptsXY), mat));
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ptsXZ), mat));
    return group;
  }

  /**
   * Actualiza las posiciones de los N cuerpos mediante interpolación lineal continua
   * entre el fotograma floor(frameFloat) y ceil(frameFloat).
   */
  public updateFrame(frameFloat: number): void {
    const frames = this.dataset.frames;
    const maxIdx = frames.length - 1;
    const clamped = Math.max(0, Math.min(maxIdx, frameFloat));
    this.currentFrameFloat = clamped;

    const idx0 = Math.floor(clamped);
    const idx1 = Math.min(maxIdx, idx0 + 1);
    const alpha = clamped - idx0;

    const f0 = frames[idx0];
    const f1 = frames[idx1];
    const dtFrame =
      idx1 > idx0
        ? Math.max(1, (f1.time_s ?? f1.step * this.dataset.dt) - (f0.time_s ?? f0.step * this.dataset.dt))
        : this.dataset.dt * this.dataset.step_stride;

    // Frame siguiente o anterior para derivar el vector velocidad instantáneo (vx, vy, vz)
    const velRefA = idx0 < maxIdx ? frames[idx0] : frames[Math.max(0, idx0 - 1)];
    const velRefB = idx0 < maxIdx ? frames[idx0 + 1] : frames[idx0];

    const n = this.dataset.num_bodies;
    const velAttr = this.velocityLines.geometry.getAttribute('position') as THREE.BufferAttribute;
    const velArray = velAttr.array as Float32Array;

    for (let i = 0; i < n; i++) {
      const b0 = f0.bodies[i];
      const b1 = f1.bodies[i] ?? b0;

      const xm = b0.x + (b1.x - b0.x) * alpha;
      const ym = b0.y + (b1.y - b0.y) * alpha;
      const zm = b0.z + (b1.z - b0.z) * alpha;

      this.currentPosMeters[i * 3] = xm;
      this.currentPosMeters[i * 3 + 1] = ym;
      this.currentPosMeters[i * 3 + 2] = zm;

      // Magnitud de velocidad y aceleración desde la telemetría C++
      const v0 = b0.v ?? 29780;
      const v1 = b1.v ?? v0;
      const a0 = b0.a ?? 0.0059;
      const a1 = b1.a ?? a0;
      const speedMS = v0 + (v1 - v0) * alpha;
      this.currentSpeedMS[i] = speedMS;
      this.currentAccMS2[i] = a0 + (a1 - a0) * alpha;

      // Dirección vectorial de la velocidad por diferencias finitas entre fotogramas
      const ra = velRefA.bodies[i];
      const rb = velRefB.bodies[i] ?? ra;
      let dx = rb.x - ra.x;
      let dy = rb.y - ra.y;
      let dz = rb.z - ra.z;
      const dNorm = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (dNorm > 0) {
        dx = (dx / dNorm) * speedMS;
        dy = (dy / dNorm) * speedMS;
        dz = (dz / dNorm) * speedMS;
      } else {
        dx = 0;
        dy = speedMS;
        dz = 0;
      }
      this.currentVelMeters[i * 3] = dx;
      this.currentVelMeters[i * 3 + 1] = dy;
      this.currentVelMeters[i * 3 + 2] = dz;

      // Coordenadas escaladas a la escena Three.js (1 UA = 10 unidades)
      const sx = xm * METERS_TO_SCENE;
      const sy = ym * METERS_TO_SCENE;
      const sz = zm * METERS_TO_SCENE;

      if (i === 0) {
        this.sunMesh.position.set(sx, sy, sz);
        this.dummy.position.set(sx, sy, sz);
        this.dummy.scale.set(0.0001, 0.0001, 0.0001);
        this.dummy.updateMatrix();
        this.neaInstancedMesh.setMatrixAt(0, this.dummy.matrix);
      } else if (i === 1) {
        this.earthMesh.position.set(sx, sy, sz);
        this.dummy.position.set(sx, sy, sz);
        this.dummy.scale.set(0.0001, 0.0001, 0.0001);
        this.dummy.updateMatrix();
        this.neaInstancedMesh.setMatrixAt(1, this.dummy.matrix);
      } else {
        // Escalado según filtro de nodo MPI o resaltado PHA
        const rank = getBodyMpiRank(i, this.mpiPartitions);
        const cat = this.dataset.catalog[i];
        let scale = 1.0;

        if (this.isolatedMpiRank !== null && rank !== this.isolatedMpiRank) {
          scale = 0.22; // Atenuar subdominios de otros nodos MPI para destacar el rango activo
        } else if (this.phaHighlight && cat?.pha) {
          scale = 1.65;
        } else if (i === this.selectedBodyId) {
          scale = 1.8;
        }

        this.dummy.position.set(sx, sy, sz);
        this.dummy.scale.set(scale, scale, scale);
        this.dummy.updateMatrix();
        this.neaInstancedMesh.setMatrixAt(i, this.dummy.matrix);
      }

      // Actualizar segmento de vector de velocidad si está visible
      if (this.velocityVectorsVisible && i > 0) {
        const vScale = 0.000022; // Escala visual para vector tangente
        velArray[i * 6] = sx;
        velArray[i * 6 + 1] = sy;
        velArray[i * 6 + 2] = sz;
        velArray[i * 6 + 3] = sx + dx * vScale;
        velArray[i * 6 + 4] = sy + dy * vScale;
        velArray[i * 6 + 5] = sz + dz * vScale;
      }
    }

    // Evitar warning de variable no usada si dtFrame se usa como respaldo
    void dtFrame;

    this.neaInstancedMesh.instanceMatrix.needsUpdate = true;

    if (this.velocityVectorsVisible) {
      velAttr.needsUpdate = true;
    }

    if (this.colorMode === 'velocity') {
      this.refreshBodyColors();
    }

    this.updateSelectionVisuals(idx0);
    this.updateTrails(idx0);
    if (this.mpiSyncVisible) {
      this.updateMpiSyncTopology();
    }
  }

  /**
   * Actualiza la retícula de selección, la elipse kepleriana osculatriz y el puente Tierra-Asteroide.
   */
  private updateSelectionVisuals(frameIdx: number): void {
    const selId = this.selectedBodyId;
    const sx = this.currentPosMeters[selId * 3] * METERS_TO_SCENE;
    const sy = this.currentPosMeters[selId * 3 + 1] * METERS_TO_SCENE;
    const sz = this.currentPosMeters[selId * 3 + 2] * METERS_TO_SCENE;

    this.selectionReticle.position.set(sx, sy, sz);

    // Puente de distancia Tierra (ID 1) <-> Cuerpo seleccionado (o asteroide más cercano)
    const ex = this.currentPosMeters[3] * METERS_TO_SCENE;
    const ey = this.currentPosMeters[4] * METERS_TO_SCENE;
    const ez = this.currentPosMeters[5] * METERS_TO_SCENE;

    const targetId =
      selId > 1 ? selId : (this.dataset.frames[frameIdx]?.closest_body_id ?? 2);
    const tx = this.currentPosMeters[targetId * 3] * METERS_TO_SCENE;
    const ty = this.currentPosMeters[targetId * 3 + 1] * METERS_TO_SCENE;
    const tz = this.currentPosMeters[targetId * 3 + 2] * METERS_TO_SCENE;

    this.phaBridgeLine.geometry.setFromPoints([
      new THREE.Vector3(ex, ey, ez),
      new THREE.Vector3(tx, ty, tz),
    ]);
    this.phaBridgeLine.computeLineDistances();
    this.phaBridgeLine.visible = this.phaHighlight || selId > 1;

    // Elipse kepleriana osculatriz del cuerpo seleccionado
    this.keplerOrbitLine.visible = this.keplerOrbitVisible && selId > 0;
    this.earthOrbitLine.visible = this.keplerOrbitVisible;

    if (this.keplerOrbitVisible && selId > 0) {
      const orbitPts = this.computeOsculatingOrbitPoints(selId, 160);
      this.keplerOrbitLine.geometry.setFromPoints(orbitPts);
    }
  }

  /**
   * Calcula analíticamente los puntos 3D de la elipse kepleriana osculatriz
   * a partir del vector de estado heliocéntrico (r, v) actual del cuerpo `bodyId`.
   */
  private computeOsculatingOrbitPoints(bodyId: number, segments = 160): THREE.Vector3[] {
    const rx = this.currentPosMeters[bodyId * 3];
    const ry = this.currentPosMeters[bodyId * 3 + 1];
    const rz = this.currentPosMeters[bodyId * 3 + 2];
    const vx = this.currentVelMeters[bodyId * 3];
    const vy = this.currentVelMeters[bodyId * 3 + 1];
    const vz = this.currentVelMeters[bodyId * 3 + 2];

    const rMag = Math.sqrt(rx * rx + ry * ry + rz * rz);
    if (rMag < 1e6) return [];

    // Momento angular específico h = r x v
    const hx = ry * vz - rz * vy;
    const hy = rz * vx - rx * vz;
    const hz = rx * vy - ry * vx;
    const hMag = Math.sqrt(hx * hx + hy * hy + hz * hz);
    if (hMag < 1e6) return [];

    // Vector de excentricidad e_vec = (v x h) / mu - r / |r|
    const ex = (vy * hz - vz * hy) / MU_SUN - rx / rMag;
    const ey = (vz * hx - vx * hz) / MU_SUN - ry / rMag;
    const ez = (vx * hy - vy * hx) / MU_SUN - rz / rMag;
    const ecc = Math.sqrt(ex * ex + ey * ey + ez * ez);

    // Semilatus rectum p = h^2 / mu
    const pMeters = (hMag * hMag) / MU_SUN;

    // Base ortonormal en el plano orbital (P_hat hacia el perihelio, Q_hat transversal)
    let pxHat: number, pyHat: number, pzHat: number;
    if (ecc > 1e-5) {
      pxHat = ex / ecc;
      pyHat = ey / ecc;
      pzHat = ez / ecc;
    } else {
      pxHat = rx / rMag;
      pyHat = ry / rMag;
      pzHat = rz / rMag;
    }

    const hxHat = hx / hMag;
    const hyHat = hy / hMag;
    const hzHat = hz / hMag;

    // Q_hat = h_hat x P_hat
    const qxHat = hyHat * pzHat - hzHat * pyHat;
    const qyHat = hzHat * pxHat - hxHat * pzHat;
    const qzHat = hxHat * pyHat - hyHat * pxHat;

    const points: THREE.Vector3[] = [];
    const safeEcc = Math.min(ecc, 0.92);
    for (let i = 0; i <= segments; i++) {
      const nu = (i / segments) * Math.PI * 2;
      const rNu = pMeters / (1.0 + safeEcc * Math.cos(nu));
      const cosNu = Math.cos(nu);
      const sinNu = Math.sin(nu);

      const xM = rNu * (cosNu * pxHat + sinNu * qxHat);
      const yM = rNu * (cosNu * pyHat + sinNu * qyHat);
      const zM = rNu * (cosNu * pzHat + sinNu * qzHat);

      points.push(
        new THREE.Vector3(xM * METERS_TO_SCENE, yM * METERS_TO_SCENE, zM * METERS_TO_SCENE)
      );
    }
    return points;
  }

  /**
   * Construye estelas orbitales (trails) para la Tierra, el cuerpo seleccionado y una muestra
   * representativa de los subdominios MPI a lo largo de los últimos fotogramas integrados.
   */
  private updateTrails(currentFrameIdx: number): void {
    // Limpiar geometrías previas del grupo de estelas
    while (this.trailsGroup.children.length > 0) {
      const child = this.trailsGroup.children[0] as THREE.Line;
      child.geometry.dispose();
      this.trailsGroup.remove(child);
    }

    if (!this.trailsVisible || currentFrameIdx < 1) return;

    const historyWindow = Math.min(currentFrameIdx, 36);
    const startFrame = Math.max(0, currentFrameIdx - historyWindow);

    // Cuerpos cuyas estelas se trazan: Tierra (1), cuerpo seleccionado, y cada 16º asteroide (~64 trazas limpias)
    const trackedIds = new Set<number>([1, this.selectedBodyId]);
    for (let id = 2; id < this.dataset.num_bodies; id += 16) {
      if (this.isolatedMpiRank !== null) {
        if (getBodyMpiRank(id, this.mpiPartitions) === this.isolatedMpiRank) {
          trackedIds.add(id);
        }
      } else {
        trackedIds.add(id);
      }
    }

    for (const bid of trackedIds) {
      if (bid === 0) continue;
      const pts: THREE.Vector3[] = [];
      for (let f = startFrame; f <= currentFrameIdx; f++) {
        const b = this.dataset.frames[f].bodies[bid];
        if (!b) continue;
        pts.push(new THREE.Vector3(b.x * METERS_TO_SCENE, b.y * METERS_TO_SCENE, b.z * METERS_TO_SCENE));
      }
      // Añadir la posición interpolada exacta del instante actual
      pts.push(
        new THREE.Vector3(
          this.currentPosMeters[bid * 3] * METERS_TO_SCENE,
          this.currentPosMeters[bid * 3 + 1] * METERS_TO_SCENE,
          this.currentPosMeters[bid * 3 + 2] * METERS_TO_SCENE
        )
      );

      if (pts.length < 2) continue;

      const isPrimary = bid === 1 || bid === this.selectedBodyId;
      const color =
        bid === 1
          ? 0x38bdf8
          : bid === this.selectedBodyId
          ? 0x22c55e
          : this.getBodyColorObject(bid).getHex();

      const geom = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: isPrimary ? 0.85 : 0.28,
      });
      this.trailsGroup.add(new THREE.Line(geom, mat));
    }
  }

  /**
   * Visualiza en el espacio 3D la topología de sincronización colectiva `MPI_Allgatherv`:
   * Calcula el centroide geométrico del subdominio de cada nodo MPI y traza los enlaces
   * de difusión (All-to-All / In-Place Gather) hacia el origen heliocéntrico y sus cuerpos.
   */
  private updateMpiSyncTopology(): void {
    while (this.mpiSyncGroup.children.length > 0) {
      const obj = this.mpiSyncGroup.children[0] as THREE.Object3D;
      if ((obj as THREE.Line).geometry) (obj as THREE.Line).geometry.dispose();
      this.mpiSyncGroup.remove(obj);
    }

    if (!this.mpiSyncVisible) return;

    const centroids: THREE.Vector3[] = [];

    for (const part of this.mpiPartitions) {
      let sumX = 0;
      let sumY = 0;
      let sumZ = 0;
      let count = 0;

      const startId = Math.max(2, part.displ);
      for (let i = startId; i <= part.end; i++) {
        sumX += this.currentPosMeters[i * 3] * METERS_TO_SCENE;
        sumY += this.currentPosMeters[i * 3 + 1] * METERS_TO_SCENE;
        sumZ += this.currentPosMeters[i * 3 + 2] * METERS_TO_SCENE;
        count++;
      }

      const cx = count > 0 ? sumX / count : 0;
      const cy = count > 0 ? sumY / count : 0;
      const cz = count > 0 ? sumZ / count : 0;
      const centroid = new THREE.Vector3(cx, cy, cz);
      centroids.push(centroid);

      const rankColor = new THREE.Color(part.colorHex);

      // Enlaces desde el centroide del nodo MPI hacia una muestra de sus asteroides locales
      const fanPositions: number[] = [];
      const stride = Math.max(1, Math.floor(part.count / 28));
      for (let i = startId; i <= part.end; i += stride) {
        const bx = this.currentPosMeters[i * 3] * METERS_TO_SCENE;
        const by = this.currentPosMeters[i * 3 + 1] * METERS_TO_SCENE;
        const bz = this.currentPosMeters[i * 3 + 2] * METERS_TO_SCENE;
        fanPositions.push(cx, cy, cz, bx, by, bz);
      }

      const fanGeom = new THREE.BufferGeometry();
      fanGeom.setAttribute('position', new THREE.Float32BufferAttribute(fanPositions, 3));
      const fanMat = new THREE.LineBasicMaterial({
        color: rankColor,
        transparent: true,
        opacity: this.isolatedMpiRank === null || this.isolatedMpiRank === part.rank ? 0.32 : 0.06,
      });
      this.mpiSyncGroup.add(new THREE.LineSegments(fanGeom, fanMat));

      // Marcador octaédrico del centroide de subdominio MPI
      const markerGeom = new THREE.OctahedronGeometry(0.28, 0);
      const markerMat = new THREE.MeshBasicMaterial({
        color: rankColor,
        wireframe: true,
      });
      const marker = new THREE.Mesh(markerGeom, markerMat);
      marker.position.copy(centroid);
      this.mpiSyncGroup.add(marker);
    }

    // Anillo de paso de mensajes MPI_Allgatherv conectando los centroides de todos los rangos
    if (centroids.length >= 2) {
      const ringPts = [...centroids, centroids[0]];
      const ringGeom = new THREE.BufferGeometry().setFromPoints(ringPts);
      const ringMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.75,
      });
      this.mpiSyncGroup.add(new THREE.Line(ringGeom, ringMat));
    }
  }

  private getBodyColorObject(bodyId: number): THREE.Color {
    const cat = this.dataset.catalog[bodyId];
    if (this.phaHighlight && cat?.pha) {
      return new THREE.Color('#ef4444');
    }

    if (this.colorMode === 'mpi') {
      const rank = getBodyMpiRank(bodyId, this.mpiPartitions);
      const part = this.mpiPartitions[rank];
      const baseColor = new THREE.Color(part ? part.colorHex : '#38bdf8');
      if (this.isolatedMpiRank !== null && rank !== this.isolatedMpiRank) {
        baseColor.multiplyScalar(0.22);
      }
      return baseColor;
    }

    if (this.colorMode === 'cuda') {
      const blockSize = this.dataset.hpc_metadata.cuda_block_size || 256;
      const tileIdx = Math.floor(bodyId / blockSize);
      return new THREE.Color(CUDA_TILE_COLORS[tileIdx % CUDA_TILE_COLORS.length]);
    }

    if (this.colorMode === 'velocity') {
      // Gradiente térmico científico según velocidad heliocéntrica (18 km/s -> 40 km/s)
      const vKmS = (this.currentSpeedMS[bodyId] || 29780) / 1000.0;
      const t = Math.max(0, Math.min(1, (vKmS - 18.0) / 22.0));
      const color = new THREE.Color();
      color.setHSL(0.62 - t * 0.58, 0.92, 0.54);
      return color;
    }

    // Modo 'astronomy': Clasificación orbital Atón / Apolo / Amor
    const orbitClass = cat?.orbit_class ?? 'Apollo';
    return new THREE.Color(ORBIT_CLASS_COLORS[orbitClass] ?? '#22c55e');
  }

  /**
   * Recalcula y aplica el buffer de color de instancias (instanceColor) en la GPU.
   */
  public refreshBodyColors(): void {
    const n = this.dataset.num_bodies;
    for (let i = 0; i < n; i++) {
      const color = this.getBodyColorObject(i);
      this.neaInstancedMesh.setColorAt(i, color);
    }
    if (this.neaInstancedMesh.instanceColor) {
      this.neaInstancedMesh.instanceColor.needsUpdate = true;
    }
  }

  /**
   * Selección interactiva en el lienzo 3D mediante Raycasting sobre el enjambre y planetas.
   */
  public pickBodyFromRaycaster(raycaster: THREE.Raycaster): number | null {
    const earthHit = raycaster.intersectObject(this.earthMesh, false);
    if (earthHit.length > 0) return 1;

    const sunHit = raycaster.intersectObject(this.sunMesh, false);
    if (sunHit.length > 0) return 0;

    const neaHits = raycaster.intersectObject(this.neaInstancedMesh, false);
    if (neaHits.length > 0) {
      for (const hit of neaHits) {
        if (hit.instanceId !== undefined && hit.instanceId >= 2) {
          return hit.instanceId;
        }
      }
    }
    return null;
  }

  /**
   * Devuelve el estado físico, orbital y de memoria HPC completo del cuerpo seleccionado.
   */
  public getBodyTelemetry(bodyId: number): InterpolatedBodyTelemetry {
    const id = Math.max(0, Math.min(this.dataset.num_bodies - 1, bodyId));
    const xm = this.currentPosMeters[id * 3];
    const ym = this.currentPosMeters[id * 3 + 1];
    const zm = this.currentPosMeters[id * 3 + 2];

    const vx = this.currentVelMeters[id * 3];
    const vy = this.currentVelMeters[id * 3 + 1];
    const vz = this.currentVelMeters[id * 3 + 2];

    const rMeters = Math.sqrt(xm * xm + ym * ym + zm * zm);
    const rAu = rMeters / AU_TO_METERS;

    const ex = this.currentPosMeters[3];
    const ey = this.currentPosMeters[4];
    const ez = this.currentPosMeters[5];
    const dEarthMeters =
      id === 1
        ? 0
        : Math.sqrt((xm - ex) * (xm - ex) + (ym - ey) * (ym - ey) + (zm - ez) * (zm - ez));
    const earthDistAu = dEarthMeters / AU_TO_METERS;
    const earthDistLd = dEarthMeters / 3.844e8; // 1 Distancia Lunar = 384,400 km

    const blockSize = this.dataset.hpc_metadata.cuda_block_size || 256;
    const cudaBlock = Math.floor(id / blockSize);
    const cudaThread = id % blockSize;
    const cudaWarp = Math.floor(cudaThread / 32);

    const cat = this.dataset.catalog[id];

    return {
      id,
      name: cat?.name ?? `NEA-${String(id).padStart(4, '0')}`,
      orbitClass: cat?.orbit_class ?? 'Apollo',
      pha: cat?.pha ?? false,
      mass: cat?.mass ?? 1.0e12,
      xMeters: xm,
      yMeters: ym,
      zMeters: zm,
      rAu,
      earthDistAu,
      earthDistLd,
      vx,
      vy,
      vz,
      vMagKmS: this.currentSpeedMS[id] / 1000.0,
      aMagMmS2: this.currentAccMS2[id] * 1000.0,
      mpiRank: getBodyMpiRank(id, this.mpiPartitions),
      cudaBlock,
      cudaThread,
      cudaWarp,
      soaByteOffset: id * 8, // sizeof(double) = 8 bytes
      cacheLineIndex: Math.floor(id / 8), // 64 bytes = 8 doubles por línea L1 / AVX-512
      catalogEntry: cat,
    };
  }

  public getWorldPosition(bodyId: number): THREE.Vector3 {
    const id = Math.max(0, Math.min(this.dataset.num_bodies - 1, bodyId));
    return new THREE.Vector3(
      this.currentPosMeters[id * 3] * METERS_TO_SCENE,
      this.currentPosMeters[id * 3 + 1] * METERS_TO_SCENE,
      this.currentPosMeters[id * 3 + 2] * METERS_TO_SCENE
    );
  }

  // Getters y Setters de estado visual
  public setColorMode(mode: ColorMode): void {
    this.colorMode = mode;
    this.refreshBodyColors();
    this.updateFrame(this.currentFrameFloat);
  }

  public getColorMode(): ColorMode {
    return this.colorMode;
  }

  public setMpiClusterSize(size: number): MpiPartitionEntry[] {
    this.mpiSize = size;
    this.mpiPartitions = computeMpiDomainPartition(this.dataset.num_bodies, size);
    if (this.isolatedMpiRank !== null && this.isolatedMpiRank >= size) {
      this.isolatedMpiRank = null;
    }
    this.refreshBodyColors();
    this.updateFrame(this.currentFrameFloat);
    return this.mpiPartitions;
  }

  public getMpiPartitions(): MpiPartitionEntry[] {
    return this.mpiPartitions;
  }

  public setIsolatedMpiRank(rank: number | null): void {
    this.isolatedMpiRank = rank;
    this.refreshBodyColors();
    this.updateFrame(this.currentFrameFloat);
  }

  public getIsolatedMpiRank(): number | null {
    return this.isolatedMpiRank;
  }

  public setSelectedBodyId(id: number): void {
    this.selectedBodyId = Math.max(0, Math.min(this.dataset.num_bodies - 1, id));
    this.updateFrame(this.currentFrameFloat);
  }

  public getSelectedBodyId(): number {
    return this.selectedBodyId;
  }

  public setTrailsVisible(visible: boolean): void {
    this.trailsVisible = visible;
    this.updateFrame(this.currentFrameFloat);
  }

  public setKeplerOrbitVisible(visible: boolean): void {
    this.keplerOrbitVisible = visible;
    this.updateFrame(this.currentFrameFloat);
  }

  public setVelocityVectorsVisible(visible: boolean): void {
    this.velocityVectorsVisible = visible;
    this.velocityLines.visible = visible;
    this.updateFrame(this.currentFrameFloat);
  }

  public setPhaHighlight(active: boolean): void {
    this.phaHighlight = active;
    this.refreshBodyColors();
    this.updateFrame(this.currentFrameFloat);
  }

  public setMpiSyncVisible(visible: boolean): void {
    this.mpiSyncVisible = visible;
    this.mpiSyncGroup.visible = visible;
    this.updateFrame(this.currentFrameFloat);
  }
}

