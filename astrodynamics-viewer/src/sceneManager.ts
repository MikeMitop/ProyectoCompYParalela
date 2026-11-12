/**
 * sceneManager.ts
 * ---------------
 * Configuración de la escena 3D en Three.js: cámara con eje Z hacia el Polo Norte
 * Eclíptico (fiel al marco heliocéntrico cartesiano del motor C++), controles
 * orbitales con amortiguamiento, iluminación solar, grilla polar eclíptica
 * calibrada en Unidades Astronómicas (UA) y vistas predefinidas.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { SCENE_UNITS_PER_AU } from './dataLoader';

export type CameraPreset = 'perspective' | 'ecliptic-top' | 'ecliptic-side';
export type CameraFollowMode = 'origin' | 'earth' | 'selected';

export class SceneManager {
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly renderer: THREE.WebGLRenderer;
  public readonly controls: OrbitControls;

  private readonly eclipticGridGroup: THREE.Group;
  private readonly starfieldGroup: THREE.Group;
  private followMode: CameraFollowMode = 'origin';
  private lastTrackedPosition = new THREE.Vector3(0, 0, 0);
  private hasLastTracked = false;

  constructor(container: HTMLElement) {
    // 1. Escena con fondo OLED profundo (#020617)
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x020617);

    // 2. Cámara con Z-up (Polo Norte Eclíptico = +Z, plano eclíptico = XY)
    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    this.camera = new THREE.PerspectiveCamera(45, width / height, 0.05, 800);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(16, -24, 15);

    // 3. Renderer WebGL de alta precisión
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.1;

    container.innerHTML = '';
    container.appendChild(this.renderer.domElement);

    // 4. Controles de órbita
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.maxDistance = 180;
    this.controls.minDistance = 0.4;
    this.controls.target.set(0, 0, 0);

    // 5. Iluminación heliocéntrica + luz ambiental técnica
    this.setupLighting();

    // 6. Grilla polar eclíptica en Unidades Astronómicas (UA)
    this.eclipticGridGroup = this.createEclipticGrid();
    this.scene.add(this.eclipticGridGroup);

    // 7. Campo estelar de fondo de baja luminancia
    this.starfieldGroup = this.createBackgroundStarfield();
    this.scene.add(this.starfieldGroup);

    window.addEventListener('resize', () => this.onWindowResize(container));
  }

  private setupLighting(): void {
    const ambientLight = new THREE.AmbientLight(0x94a3b8, 0.75);
    this.scene.add(ambientLight);

    const sunPointLight = new THREE.PointLight(0xfffbeb, 3.2, 160, 0.8);
    sunPointLight.position.set(0, 0, 0);
    this.scene.add(sunPointLight);
  }

  /**
   * Construye una grilla polar heliocéntrica en el plano XY calibrada en UA:
   * - Anillos en 0.5 UA, 0.7 UA (límite interior NEA), 1.0 UA (órbita terrestre),
   *   1.5 UA y 1.8 UA (límite exterior NEA), más 2.2 UA.
   * - Rayos acimutales cada 30 grados y eje del Equinoccio Vernal (+X).
   */
  private createEclipticGrid(): THREE.Group {
    const group = new THREE.Group();
    group.name = 'EclipticGridUA';

    const ringRadiiAu = [
      { au: 0.5, color: 0x1e293b, opacity: 0.55, dashed: false },
      { au: 0.7, color: 0x334155, opacity: 0.5, dashed: true },   // Frontera interna NEA
      { au: 1.0, color: 0x0284c7, opacity: 0.65, dashed: false }, // Referencia 1.00 UA (Tierra)
      { au: 1.5, color: 0x1e293b, opacity: 0.55, dashed: false },
      { au: 1.8, color: 0x334155, opacity: 0.5, dashed: true },   // Frontera externa NEA
      { au: 2.2, color: 0x0f172a, opacity: 0.45, dashed: false },
    ];

    const segments = 128;
    for (const rSpec of ringRadiiAu) {
      const radius = rSpec.au * SCENE_UNITS_PER_AU;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= segments; i++) {
        const theta = (i / segments) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(theta) * radius, Math.sin(theta) * radius, 0));
      }
      const geom = new THREE.BufferGeometry().setFromPoints(pts);

      if (rSpec.dashed) {
        const mat = new THREE.LineDashedMaterial({
          color: rSpec.color,
          transparent: true,
          opacity: rSpec.opacity,
          dashSize: 0.35,
          gapSize: 0.25,
        });
        const line = new THREE.Line(geom, mat);
        line.computeLineDistances();
        group.add(line);
      } else {
        const mat = new THREE.LineBasicMaterial({
          color: rSpec.color,
          transparent: true,
          opacity: rSpec.opacity,
        });
        group.add(new THREE.Line(geom, mat));
      }
    }

    // Rayos acimutales cada 30° desde 0.25 UA hasta 2.2 UA
    const innerR = 0.25 * SCENE_UNITS_PER_AU;
    const outerR = 2.2 * SCENE_UNITS_PER_AU;
    const spokePositions: number[] = [];
    for (let deg = 0; deg < 360; deg += 30) {
      const rad = (deg * Math.PI) / 180;
      const c = Math.cos(rad);
      const s = Math.sin(rad);
      spokePositions.push(c * innerR, s * innerR, 0, c * outerR, s * outerR, 0);
    }
    const spokeGeom = new THREE.BufferGeometry();
    spokeGeom.setAttribute('position', new THREE.Float32BufferAttribute(spokePositions, 3));
    const spokeMat = new THREE.LineBasicMaterial({
      color: 0x1e293b,
      transparent: true,
      opacity: 0.4,
    });
    group.add(new THREE.LineSegments(spokeGeom, spokeMat));

    // Eje Equinoccio Vernal (+X) y Eje Norte Eclíptico (+Z)
    const vernalAxisGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3(2.35 * SCENE_UNITS_PER_AU, 0, 0),
    ]);
    group.add(
      new THREE.Line(
        vernalAxisGeom,
        new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.35 })
      )
    );

    const zAxisGeom = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, 0, -0.6 * SCENE_UNITS_PER_AU),
      new THREE.Vector3(0, 0, 0.6 * SCENE_UNITS_PER_AU),
    ]);
    group.add(
      new THREE.Line(
        zAxisGeom,
        new THREE.LineBasicMaterial({ color: 0x475569, transparent: true, opacity: 0.35 })
      )
    );

    return group;
  }

  /**
   * Crea un campo estelar lejano discreto para dar referencia espacial sin ruido visual.
   */
  private createBackgroundStarfield(): THREE.Group {
    const group = new THREE.Group();
    const starCount = 1200;
    const positions = new Float32Array(starCount * 3);
    const colors = new Float32Array(starCount * 3);

    // Semilla determinista para estrellas de fondo
    let seed = 1337;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };

    for (let i = 0; i < starCount; i++) {
      const u = rand();
      const v = rand();
      const theta = 2 * Math.PI * u;
      const phi = Math.acos(2 * v - 1);
      const r = 180 + rand() * 80;

      positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta);
      positions[i * 3 + 2] = r * Math.cos(phi);

      const tint = 0.55 + rand() * 0.35;
      colors[i * 3] = tint * 0.9;
      colors[i * 3 + 1] = tint * 0.95;
      colors[i * 3 + 2] = tint;
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const mat = new THREE.PointsMaterial({
      size: 1.1,
      sizeAttenuation: false,
      vertexColors: true,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });

    group.add(new THREE.Points(geom, mat));
    return group;
  }

  public setEclipticGridVisible(visible: boolean): void {
    this.eclipticGridGroup.visible = visible;
  }

  public setFollowMode(mode: CameraFollowMode): void {
    this.followMode = mode;
    this.hasLastTracked = false;
    if (mode === 'origin') {
      this.controls.target.set(0, 0, 0);
    }
  }

  public getFollowMode(): CameraFollowMode {
    return this.followMode;
  }

  /**
   * Actualiza suavemente el pivote de cámara cuando el usuario sigue a la Tierra o a un NEA.
   */
  public updateCameraTracking(targetWorldPos: THREE.Vector3): void {
    if (this.followMode === 'origin') return;

    if (!this.hasLastTracked) {
      const delta = new THREE.Vector3().subVectors(targetWorldPos, this.controls.target);
      this.controls.target.copy(targetWorldPos);
      this.camera.position.add(delta);
      this.lastTrackedPosition.copy(targetWorldPos);
      this.hasLastTracked = true;
    } else {
      const stepDelta = new THREE.Vector3().subVectors(targetWorldPos, this.lastTrackedPosition);
      this.controls.target.add(stepDelta);
      this.camera.position.add(stepDelta);
      this.lastTrackedPosition.copy(targetWorldPos);
    }
  }

  /**
   * Posiciona la cámara según una vista astronómica estándar.
   */
  public setCameraPreset(preset: CameraPreset): void {
    const target = this.controls.target.clone();
    if (preset === 'perspective') {
      this.camera.up.set(0, 0, 1);
      this.camera.position.set(target.x + 15, target.y - 23, target.z + 14);
    } else if (preset === 'ecliptic-top') {
      // Vista cenital perpendicular al plano eclíptico XY desde +Z
      this.camera.up.set(0, 1, 0);
      this.camera.position.set(target.x, target.y - 0.01, target.z + 36);
    } else if (preset === 'ecliptic-side') {
      // Vista de canto XZ para analizar la distribución de inclinaciones [-15°, +15°]
      this.camera.up.set(0, 0, 1);
      this.camera.position.set(target.x, target.y - 34, target.z + 1.5);
    }
    this.controls.update();
  }

  private onWindowResize(container: HTMLElement): void {
    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  public render(): void {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

