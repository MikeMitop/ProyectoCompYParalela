/**
 * main.ts
 * -------
 * Punto de entrada principal del visor científico 3D.
 * Orquesta la descarga asíncrona de `telemetry.json`, inicializa Three.js
 * (SceneManager, ParticleSystem, UIControls), configura la selección 3D por
 * Raycasting y ejecuta el bucle principal de simulación (`requestAnimationFrame`).
 */

import * as THREE from 'three';
import { loadTelemetryData } from './dataLoader';
import { ParticleSystem } from './particleSystem';
import { SceneManager } from './sceneManager';
import { UIControls } from './uiControls';

async function bootstrap(): Promise<void> {
  const viewportContainer = document.getElementById('canvas-container');
  const loadingOverlay = document.getElementById('loading-overlay');
  const loadingStatus = document.getElementById('loading-status-text');

  if (!viewportContainer) {
    throw new Error('No se encontró el contenedor #canvas-container en index.html');
  }

  try {
    if (loadingStatus) {
      loadingStatus.textContent = 'Descargando telemetría SoA (/data/telemetry.json)...';
    }

    const dataset = await loadTelemetryData('/data/telemetry.json');

    if (loadingStatus) {
      loadingStatus.textContent = `Inicializando geometría instanciada (${dataset.num_bodies} cuerpos, ${dataset.num_frames} épocas)...`;
    }

    const sceneManager = new SceneManager(viewportContainer);
    const particleSystem = new ParticleSystem(sceneManager.scene, dataset);
    const uiControls = new UIControls(dataset, particleSystem, sceneManager);

    // Configurar Raycaster para seleccionar asteroides haciendo clic en el espacio 3D
    const raycaster = new THREE.Raycaster();
    const pointerDownPos = new THREE.Vector2();
    const pointerNdc = new THREE.Vector2();

    const domElem = sceneManager.renderer.domElement;
    domElem.addEventListener('pointerdown', (e: PointerEvent) => {
      pointerDownPos.set(e.clientX, e.clientY);
    });

    domElem.addEventListener('pointerup', (e: PointerEvent) => {
      // Distinguir clic limpio de rotación orbital de cámara
      const moveDist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      if (moveDist > 5) return;

      const rect = domElem.getBoundingClientRect();
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(pointerNdc, sceneManager.camera);
      const pickedId = particleSystem.pickBodyFromRaycaster(raycaster);
      if (pickedId !== null) {
        uiControls.selectBody(pickedId);
      }
    });

    // Ocultar pantalla de carga
    if (loadingOverlay) {
      loadingOverlay.classList.add('hidden');
    }

    // Bucle principal de animación e interpolación temporal
    let lastTimeMs = performance.now();
    let smoothedFps = 60;
    const baseFramesPerSecond = 8.0; // Velocidad nominal 1x = 8 fotogramas de telemetría por segundo

    const animate = (nowMs: number) => {
      requestAnimationFrame(animate);

      const dtSec = Math.min(0.1, (nowMs - lastTimeMs) / 1000.0);
      lastTimeMs = nowMs;

      if (dtSec > 0) {
        const instantFps = 1.0 / dtSec;
        smoothedFps = smoothedFps * 0.9 + instantFps * 0.1;
      }

      if (uiControls.getIsPlaying() && dataset.frames.length > 1) {
        const maxFrame = dataset.frames.length - 1;
        let nextFrame =
          uiControls.getCurrentFrameFloat() +
          dtSec * baseFramesPerSecond * uiControls.getPlaybackSpeed();

        if (nextFrame >= maxFrame) {
          nextFrame = nextFrame % maxFrame;
        }
        uiControls.setFrameFloat(nextFrame);
      }

      // Actualizar seguimiento de cámara si está anclado a la Tierra o al cuerpo seleccionado
      const followMode = sceneManager.getFollowMode();
      if (followMode === 'earth') {
        sceneManager.updateCameraTracking(particleSystem.getWorldPosition(1));
      } else if (followMode === 'selected') {
        sceneManager.updateCameraTracking(
          particleSystem.getWorldPosition(particleSystem.getSelectedBodyId())
        );
      }

      uiControls.updateUI(uiControls.getCurrentFrameFloat(), smoothedFps);
      sceneManager.render();
    };

    requestAnimationFrame(animate);
  } catch (err) {
    console.error('[Error Inicialización Visor]:', err);
    if (loadingStatus) {
      loadingStatus.textContent = `Error al cargar telemetría: ${err instanceof Error ? err.message : String(err)}`;
      loadingStatus.style.color = '#ef4444';
    }
  }
}

bootstrap();

