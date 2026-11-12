/**
 * uiControls.ts
 * -------------
 * Controlador de interfaz de usuario e instrumentación científica para el visor
 * astrodinámico HPC. Gestiona:
 *  - Controles de reproducción temporal (Play, Pause, Step -/+, Reset, Velocidad, Slider)
 *  - Conmutadores de demostración de Computación Paralela y Distribuida (MPI, CUDA Tiles, SoA)
 *  - Capas de visualización astronómica (Grilla UA, Estelas, Elipse Kepleriana, Vectores v, PHAs)
 *  - Inspector de estado físico, orbital y mapeo de hardware del cuerpo seleccionado
 *  - Gráfico en tiempo real de conservación de energía simpléctica (Leapfrog) y distancia MOID
 */

import {
  ColorMode,
  MpiPartitionEntry,
  TelemetryDataset,
} from './dataLoader';
import { ParticleSystem } from './particleSystem';
import { CameraFollowMode, CameraPreset, SceneManager } from './sceneManager';

export class UIControls {
  private readonly dataset: TelemetryDataset;
  private readonly particleSystem: ParticleSystem;
  private readonly sceneManager: SceneManager;

  // Estado de reproducción
  private isPlaying = true;
  private playbackSpeed = 1.0; // Fotogramas por segundo base escalados
  private currentFrameFloat = 0;

  // Estado de capas visuales
  private gridVisible = true;
  private trailsVisible = true;
  private keplerVisible = true;
  private velocityVisible = false;
  private phaActive = false;
  private mpiSyncVisible = false;
  private soaInspectorVisible = true;
  private hudCollapsed = false;

  // Referencias a elementos del DOM
  private playPauseBtn!: HTMLButtonElement;
  private playIconSvg!: SVGElement;
  private pauseIconSvg!: SVGElement;
  private playBtnLabel!: HTMLSpanElement;
  private timeSlider!: HTMLInputElement;
  private stepReadout!: HTMLElement;
  private timeDaysReadout!: HTMLElement;
  private energyDriftReadout!: HTMLElement;
  private closestBodyBtn!: HTMLButtonElement;
  private fpsReadout!: HTMLElement;

  // Contenedores de tablas e inspectores
  private mpiTableBody!: HTMLElement;
  private legendContainer!: HTMLElement;
  private bodyIdInput!: HTMLInputElement;
  private inspectorHeaderName!: HTMLElement;
  private inspectorClassBadge!: HTMLElement;
  private inspectorMetricsGrid!: HTMLElement;
  private soaMemoryStrip!: HTMLElement;
  private sparklineCanvas!: HTMLCanvasElement;

  constructor(
    dataset: TelemetryDataset,
    particleSystem: ParticleSystem,
    sceneManager: SceneManager
  ) {
    this.dataset = dataset;
    this.particleSystem = particleSystem;
    this.sceneManager = sceneManager;

    this.bindDomElements();
    this.setupEventListeners();
    this.renderMpiPartitionTable();
    this.renderColorLegend();
    this.updateUI(0, 60);
  }

  private bindDomElements(): void {
    this.playPauseBtn = document.getElementById('btn-play-pause') as HTMLButtonElement;
    this.playIconSvg = document.getElementById('icon-play') as unknown as SVGElement;
    this.pauseIconSvg = document.getElementById('icon-pause') as unknown as SVGElement;
    this.playBtnLabel = document.getElementById('label-play-pause') as HTMLSpanElement;
    this.timeSlider = document.getElementById('timeline-slider') as HTMLInputElement;

    this.stepReadout = document.getElementById('metric-step')!;
    this.timeDaysReadout = document.getElementById('metric-time-days')!;
    this.energyDriftReadout = document.getElementById('metric-energy-drift')!;
    this.closestBodyBtn = document.getElementById('btn-closest-earth') as HTMLButtonElement;
    this.fpsReadout = document.getElementById('metric-fps')!;

    this.mpiTableBody = document.getElementById('mpi-partition-tbody')!;
    this.legendContainer = document.getElementById('color-mode-legend')!;
    this.bodyIdInput = document.getElementById('input-body-id') as HTMLInputElement;
    this.inspectorHeaderName = document.getElementById('inspector-body-name')!;
    this.inspectorClassBadge = document.getElementById('inspector-body-badge')!;
    this.inspectorMetricsGrid = document.getElementById('inspector-metrics-grid')!;
    this.soaMemoryStrip = document.getElementById('soa-memory-strip')!;
    this.sparklineCanvas = document.getElementById('symplectic-sparkline') as HTMLCanvasElement;

    // Configurar límites del slider según los fotogramas cargados
    this.timeSlider.min = '0';
    this.timeSlider.max = String(Math.max(0, this.dataset.frames.length - 1));
    this.timeSlider.step = '0.05';
    this.timeSlider.value = '0';

    this.bodyIdInput.max = String(this.dataset.num_bodies - 1);
  }

  private setupEventListeners(): void {
    // 1. Controles de transporte temporal
    this.playPauseBtn.addEventListener('click', () => this.togglePlayPause());

    document.getElementById('btn-reset')?.addEventListener('click', () => {
      this.setPlaying(false);
      this.setFrameFloat(0);
    });

    document.getElementById('btn-step-prev')?.addEventListener('click', () => {
      this.setPlaying(false);
      this.setFrameFloat(Math.max(0, Math.floor(this.currentFrameFloat) - 1));
    });

    document.getElementById('btn-step-next')?.addEventListener('click', () => {
      this.setPlaying(false);
      this.setFrameFloat(
        Math.min(this.dataset.frames.length - 1, Math.floor(this.currentFrameFloat) + 1)
      );
    });

    this.timeSlider.addEventListener('input', () => {
      this.setPlaying(false);
      this.setFrameFloat(parseFloat(this.timeSlider.value));
    });

    // Selector de velocidad de reproducción
    document.querySelectorAll<HTMLButtonElement>('[data-speed]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const spd = parseFloat(btn.dataset.speed || '1');
        this.playbackSpeed = spd;
        document.querySelectorAll('[data-speed]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    // 2. Modos de coloración (MPI / Astronomía / CUDA Tiles / Velocidad)
    document.querySelectorAll<HTMLButtonElement>('[data-color-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = (btn.dataset.colorMode || 'mpi') as ColorMode;
        this.particleSystem.setColorMode(mode);
        document
          .querySelectorAll('[data-color-mode]')
          .forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.renderColorLegend();
      });
    });

    // 3. Topología de clúster MPI (2, 4, 8 nodos) y botón de mostrar todos los rangos
    document.querySelectorAll<HTMLButtonElement>('[data-mpi-size]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const size = parseInt(btn.dataset.mpiSize || '2', 10);
        this.particleSystem.setMpiClusterSize(size);
        document.querySelectorAll('[data-mpi-size]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.renderMpiPartitionTable();
        this.renderColorLegend();
        this.updateInspector();
      });
    });

    document.getElementById('btn-mpi-all')?.addEventListener('click', () => {
      this.particleSystem.setIsolatedMpiRank(null);
      this.renderMpiPartitionTable();
    });

    // 4. Botones de primitivas HPC (Red MPI_Allgatherv y Memoria SoA)
    const btnMpiSync = document.getElementById('btn-toggle-mpi-sync');
    btnMpiSync?.addEventListener('click', () => {
      this.mpiSyncVisible = !this.mpiSyncVisible;
      this.particleSystem.setMpiSyncVisible(this.mpiSyncVisible);
      btnMpiSync.classList.toggle('active', this.mpiSyncVisible);
    });

    const btnSoaToggle = document.getElementById('btn-toggle-soa');
    btnSoaToggle?.addEventListener('click', () => {
      this.soaInspectorVisible = !this.soaInspectorVisible;
      this.soaMemoryStrip.style.display = this.soaInspectorVisible ? 'block' : 'none';
      btnSoaToggle.classList.toggle('active', this.soaInspectorVisible);
    });

    // 5. Capas de visualización astronómica
    const bindLayerToggle = (id: string, initial: boolean, callback: (val: boolean) => void) => {
      const el = document.getElementById(id);
      if (!el) return;
      let state = initial;
      el.classList.toggle('active', state);
      el.addEventListener('click', () => {
        state = !state;
        el.classList.toggle('active', state);
        callback(state);
      });
    };

    bindLayerToggle('btn-layer-grid', this.gridVisible, (v) => {
      this.gridVisible = v;
      this.sceneManager.setEclipticGridVisible(v);
    });

    bindLayerToggle('btn-layer-trails', this.trailsVisible, (v) => {
      this.trailsVisible = v;
      this.particleSystem.setTrailsVisible(v);
    });

    bindLayerToggle('btn-layer-kepler', this.keplerVisible, (v) => {
      this.keplerVisible = v;
      this.particleSystem.setKeplerOrbitVisible(v);
    });

    bindLayerToggle('btn-layer-velocity', this.velocityVisible, (v) => {
      this.velocityVisible = v;
      this.particleSystem.setVelocityVectorsVisible(v);
    });

    bindLayerToggle('btn-layer-pha', this.phaActive, (v) => {
      this.phaActive = v;
      this.particleSystem.setPhaHighlight(v);
      this.renderColorLegend();
    });

    // 6. Vistas de cámara y seguimiento de marco de referencia
    document.querySelectorAll<HTMLButtonElement>('[data-cam-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const preset = (btn.dataset.camPreset || 'perspective') as CameraPreset;
        this.sceneManager.setCameraPreset(preset);
        document
          .querySelectorAll('[data-cam-preset]')
          .forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    document.querySelectorAll<HTMLButtonElement>('[data-follow-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = (btn.dataset.followMode || 'origin') as CameraFollowMode;
        this.sceneManager.setFollowMode(mode);
        document
          .querySelectorAll('[data-follow-mode]')
          .forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    // 7. Selección rápida de cuerpos astronómicos
    document.getElementById('btn-select-sun')?.addEventListener('click', () => {
      this.selectBody(0);
    });

    document.getElementById('btn-select-earth')?.addEventListener('click', () => {
      this.selectBody(1);
    });

    const selectClosestHandler = () => {
      const fIdx = Math.floor(this.currentFrameFloat);
      const closestId = this.dataset.frames[fIdx]?.closest_body_id ?? 2;
      this.selectBody(closestId);
    };

    document.getElementById('btn-select-closest')?.addEventListener('click', selectClosestHandler);
    this.closestBodyBtn.addEventListener('click', selectClosestHandler);

    document.getElementById('btn-select-next-pha')?.addEventListener('click', () => {
      const current = this.particleSystem.getSelectedBodyId();
      const cat = this.dataset.catalog;
      for (let offset = 1; offset <= cat.length; offset++) {
        const candidate = (current + offset) % cat.length;
        if (cat[candidate]?.pha) {
          this.selectBody(candidate);
          break;
        }
      }
    });

    this.bodyIdInput.addEventListener('change', () => {
      const parsed = parseInt(this.bodyIdInput.value, 10);
      if (!isNaN(parsed)) {
        this.selectBody(parsed);
      }
    });

    // 8. Botón para ocultar/mostrar paneles laterales (Modo Inmersivo)
    const btnToggleHud = document.getElementById('btn-toggle-hud');
    btnToggleHud?.addEventListener('click', () => {
      this.hudCollapsed = !this.hudCollapsed;
      document.body.classList.toggle('hud-collapsed', this.hudCollapsed);
      btnToggleHud.classList.toggle('active', this.hudCollapsed);
    });

    // 9. Atajos de teclado científicos (Espacio = Play/Pause, Flechas = Paso -/+)
    window.addEventListener('keydown', (e) => {
      if (document.activeElement === this.bodyIdInput) return;
      if (e.code === 'Space') {
        e.preventDefault();
        this.togglePlayPause();
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        this.setPlaying(false);
        this.setFrameFloat(
          Math.min(this.dataset.frames.length - 1, Math.floor(this.currentFrameFloat) + 1)
        );
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        this.setPlaying(false);
        this.setFrameFloat(Math.max(0, Math.floor(this.currentFrameFloat) - 1));
      }
    });
  }

  public selectBody(bodyId: number): void {
    const clamped = Math.max(0, Math.min(this.dataset.num_bodies - 1, bodyId));
    this.particleSystem.setSelectedBodyId(clamped);
    this.bodyIdInput.value = String(clamped);
    this.updateInspector();
  }

  public togglePlayPause(): void {
    this.setPlaying(!this.isPlaying);
  }

  public setPlaying(playing: boolean): void {
    this.isPlaying = playing;
    this.playIconSvg.style.display = playing ? 'none' : 'block';
    this.pauseIconSvg.style.display = playing ? 'block' : 'none';
    this.playBtnLabel.textContent = playing ? 'Pausar' : 'Reproducir';
  }

  public getIsPlaying(): boolean {
    return this.isPlaying;
  }

  public getPlaybackSpeed(): number {
    return this.playbackSpeed;
  }

  public getCurrentFrameFloat(): number {
    return this.currentFrameFloat;
  }

  public setFrameFloat(frameFloat: number): void {
    const maxFrame = Math.max(0, this.dataset.frames.length - 1);
    this.currentFrameFloat = Math.max(0, Math.min(maxFrame, frameFloat));
    this.timeSlider.value = this.currentFrameFloat.toFixed(2);
    this.particleSystem.updateFrame(this.currentFrameFloat);
    this.updateUI(this.currentFrameFloat);
  }

  /**
   * Renderiza la tabla interactiva de descomposición de dominio MPI (`counts` y `displs`).
   */
  private renderMpiPartitionTable(): void {
    const partitions: MpiPartitionEntry[] = this.particleSystem.getMpiPartitions();
    const isolated = this.particleSystem.getIsolatedMpiRank();

    this.mpiTableBody.innerHTML = partitions
      .map((p) => {
        const isSelected = isolated === p.rank;
        const isDimmed = isolated !== null && isolated !== p.rank;
        return `
          <tr class="mpi-row ${isSelected ? 'selected' : ''} ${isDimmed ? 'dimmed' : ''}" data-rank="${p.rank}" title="Clic para aislar en 3D los cuerpos integrados por el Nodo MPI ${p.rank}">
            <td>
              <span class="rank-dot" style="background:${p.colorHex}"></span>
              <span class="mono-cell">Rank ${p.rank}</span>
            </td>
            <td class="role-cell">${p.rank === 0 ? 'GPU sm_89 + OMP' : 'CPU OpenMP SIMD'}</td>
            <td class="mono-cell">[${p.displ}..${p.end}]</td>
            <td class="mono-cell right-align">${p.count}</td>
          </tr>
        `;
      })
      .join('');

    this.mpiTableBody.querySelectorAll<HTMLTableRowElement>('tr[data-rank]').forEach((row) => {
      row.addEventListener('click', () => {
        const r = parseInt(row.dataset.rank || '0', 10);
        const currentIso = this.particleSystem.getIsolatedMpiRank();
        this.particleSystem.setIsolatedMpiRank(currentIso === r ? null : r);
        this.renderMpiPartitionTable();
      });
    });

    // Actualizar métricas de red MPI_Allgatherv según el número de nodos activos
    const mpiBytesPerStep = this.dataset.num_bodies * 8 * 3; // 3 vectores double (pos_x, pos_y, pos_z)
    const pcieH2dEl = document.getElementById('hpc-metric-pcie');
    const mpiNetEl = document.getElementById('hpc-metric-mpinet');
    const rank0Count = partitions[0]?.count ?? this.dataset.num_bodies;
    const d2hBytes = rank0Count * 8 * 3;
    if (pcieH2dEl) {
      pcieH2dEl.textContent = `${((mpiBytesPerStep + d2hBytes) / 1024).toFixed(1)} KB/paso`;
    }
    if (mpiNetEl) {
      mpiNetEl.textContent = `${(mpiBytesPerStep / 1024).toFixed(2)} KB (${partitions.length} nodos)`;
    }
  }

  /**
   * Renderiza la leyenda contextual según el modo de coloración activo.
   */
  private renderColorLegend(): void {
    const mode = this.particleSystem.getColorMode();
    if (mode === 'mpi') {
      const parts = this.particleSystem.getMpiPartitions();
      this.legendContainer.innerHTML = parts
        .map(
          (p) => `
          <span class="legend-item">
            <i class="legend-swatch" style="background:${p.colorHex}"></i>
            <span>R${p.rank}: ${p.displ}–${p.end}</span>
          </span>`
        )
        .join('');
    } else if (mode === 'astronomy') {
      this.legendContainer.innerHTML = `
        <span class="legend-item"><i class="legend-swatch" style="background:#fbbf24"></i><span>Sol</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#38bdf8"></i><span>Tierra (1 UA)</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#f97316"></i><span>Atón (a&lt;1 UA)</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#22c55e"></i><span>Apolo (q≤1.017)</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#818cf8"></i><span>Amor (q&gt;1.017)</span></span>
      `;
    } else if (mode === 'cuda') {
      this.legendContainer.innerHTML = `
        <span class="legend-item"><i class="legend-swatch" style="background:#22d3ee"></i><span>Tile 0 [0..255]</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#818cf8"></i><span>Tile 1 [256..511]</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#34d399"></i><span>Tile 2 [512..767]</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#fb923c"></i><span>Tile 3 [768..1023]</span></span>
      `;
    } else {
      this.legendContainer.innerHTML = `
        <span class="legend-item"><i class="legend-swatch" style="background:#2563eb"></i><span>18 km/s (Afelio)</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#10b981"></i><span>29.8 km/s (1 UA)</span></span>
        <span class="legend-item"><i class="legend-swatch" style="background:#ef4444"></i><span>&gt;38 km/s (Perihelio)</span></span>
      `;
    }
  }

  /**
   * Actualiza todos los indicadores numéricos, el inspector de cuerpo y el gráfico simpléctico.
   */
  public updateUI(frameFloat: number, fps?: number): void {
    const fIdx = Math.floor(frameFloat);
    const nextIdx = Math.min(this.dataset.frames.length - 1, fIdx + 1);
    const alpha = frameFloat - fIdx;

    const frameA = this.dataset.frames[fIdx];
    const frameB = this.dataset.frames[nextIdx] ?? frameA;

    const interpStep = Math.round(frameA.step + (frameB.step - frameA.step) * alpha);
    const interpTimeS = interpStep * this.dataset.dt;
    const days = interpTimeS / 86400.0;

    this.stepReadout.textContent = `${String(interpStep).padStart(4, '0')} / ${this.dataset.total_steps}`;
    this.timeDaysReadout.textContent = `Día ${days.toFixed(1)} (${(interpTimeS / 3600).toFixed(0)} h)`;

    const drift = frameA.energy_drift ?? 0;
    this.energyDriftReadout.textContent = `${drift >= 0 ? '+' : ''}${drift.toExponential(2)}`;

    const minDistAu = frameA.min_earth_dist_au ?? 0;
    const minDistLd = minDistAu * (1.495978707e11 / 3.844e8);
    const closestId = frameA.closest_body_id ?? 2;
    this.closestBodyBtn.textContent = `NEA-${String(closestId).padStart(4, '0')} · ${minDistAu.toFixed(4)} UA (${minDistLd.toFixed(1)} LD)`;

    if (fps !== undefined) {
      this.fpsReadout.textContent = `${Math.round(fps)} FPS`;
    }

    this.updateInspector();
    this.drawSymplecticSparkline(frameFloat);
  }

  private updateInspector(): void {
    const selId = this.particleSystem.getSelectedBodyId();
    const info = this.particleSystem.getBodyTelemetry(selId);

    this.inspectorHeaderName.textContent = info.name;
    this.inspectorClassBadge.textContent = info.pha
      ? `${info.orbitClass} · PHA`
      : info.orbitClass;
    this.inspectorClassBadge.className = `badge-pill ${info.pha ? 'badge-pha' : 'badge-nominal'}`;

    this.inspectorMetricsGrid.innerHTML = `
      <div class="kv-cell">
        <span class="kv-label">Radio Heliocéntrico (r)</span>
        <span class="kv-val">${info.rAu.toFixed(4)} UA</span>
      </div>
      <div class="kv-cell">
        <span class="kv-label">Distancia a Tierra (Δ⊕)</span>
        <span class="kv-val">${info.id === 1 ? '0.0000 UA' : `${info.earthDistAu.toFixed(4)} UA (${info.earthDistLd.toFixed(1)} LD)`}</span>
      </div>
      <div class="kv-cell">
        <span class="kv-label">Velocidad Orbital |v|</span>
        <span class="kv-val">${info.vMagKmS.toFixed(2)} km/s</span>
      </div>
      <div class="kv-cell">
        <span class="kv-label">Aceleración |a|</span>
        <span class="kv-val">${info.aMagMmS2.toFixed(3)} mm/s²</span>
      </div>
      <div class="kv-cell">
        <span class="kv-label">Semieje (a) / Exc. (e)</span>
        <span class="kv-val">${info.catalogEntry.a_au.toFixed(3)} UA / ${info.catalogEntry.ecc.toFixed(3)}</span>
      </div>
      <div class="kv-cell">
        <span class="kv-label">Inclinación (i) / Período</span>
        <span class="kv-val">${info.catalogEntry.inc_deg.toFixed(2)}° / ${info.catalogEntry.period_days.toFixed(0)} d</span>
      </div>
      <div class="kv-cell">
        <span class="kv-label">Vector Posición (x, y, z)</span>
        <span class="kv-val">${(info.xMeters / 1.495978707e11).toFixed(3)}, ${(info.yMeters / 1.495978707e11).toFixed(3)}, ${(info.zMeters / 1.495978707e11).toFixed(3)} UA</span>
      </div>
      <div class="kv-cell">
        <span class="kv-label">Masa Estimada</span>
        <span class="kv-val">${info.mass.toExponential(2)} kg</span>
      </div>
    `;

    // Inspector de Memoria Contigua Structure of Arrays (SoA) y Mapeo CUDA/MPI
    this.soaMemoryStrip.innerHTML = `
      <div class="soa-header">
        <span>MAPEO HARDWARE &amp; MEMORIA SoA (64B ALIGNED)</span>
        <span class="mono-accent">sys.pos_x[${info.id}]</span>
      </div>
      <div class="soa-grid">
        <div class="soa-chip">
          <span class="soa-chip-label">MPI RANK</span>
          <span class="soa-chip-val">Nodo ${info.mpiRank}</span>
        </div>
        <div class="soa-chip">
          <span class="soa-chip-label">CUDA TILE / BLOCK</span>
          <span class="soa-chip-val">B${info.cudaBlock} · T${info.cudaThread} (W${info.cudaWarp})</span>
        </div>
        <div class="soa-chip">
          <span class="soa-chip-label">OFFSET SoA</span>
          <span class="soa-chip-val">+${info.soaByteOffset} B (L1 #${info.cacheLineIndex})</span>
        </div>
      </div>
    `;
  }

  /**
   * Dibuja en un Canvas 2D de alta densidad la curva de deriva energética relativa (ΔE/E₀)
   * y la distancia mínima a la Tierra (Δ⊕) a lo largo de todos los fotogramas.
   */
  private drawSymplecticSparkline(currentFrameFloat: number): void {
    const canvas = this.sparklineCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Fondo de cuadrícula técnica
    ctx.strokeStyle = 'rgba(30, 41, 59, 0.7)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const frames = this.dataset.frames;
    if (frames.length < 2) return;

    // 1. Curva de distancia mínima Tierra-Asteroide (Cyan #38bdf8)
    let minD = Infinity;
    let maxD = -Infinity;
    for (const f of frames) {
      const d = f.min_earth_dist_au ?? 0.05;
      if (d < minD) minD = d;
      if (d > maxD) maxD = d;
    }
    const spanD = Math.max(1e-5, maxD - minD);

    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < frames.length; i++) {
      const x = (i / (frames.length - 1)) * (w - 8) + 4;
      const d = frames[i].min_earth_dist_au ?? minD;
      const norm = (d - minD) / spanD;
      const y = h - 6 - norm * (h - 14);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // 2. Curva de conservación de energía simpléctica ΔE/E₀ (Esmeralda #22c55e)
    let maxAbsDrift = 1e-12;
    for (const f of frames) {
      const dr = Math.abs(f.energy_drift ?? 0);
      if (dr > maxAbsDrift) maxAbsDrift = dr;
    }

    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < frames.length; i++) {
      const x = (i / (frames.length - 1)) * (w - 8) + 4;
      const dr = (frames[i].energy_drift ?? 0) / maxAbsDrift;
      const y = h / 2 - dr * (h * 0.36);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // 3. Línea vertical del cabezal de reproducción actual
    const playheadX = (currentFrameFloat / (frames.length - 1)) * (w - 8) + 4;
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(playheadX, 0);
    ctx.lineTo(playheadX, h);
    ctx.stroke();
  }
}

