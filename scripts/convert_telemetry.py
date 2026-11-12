#!/usr/bin/env python3
"""
Pipeline de Conversión de Telemetría HPC (C++ CSV -> Three.js JSON)
-------------------------------------------------------------------
Lee la telemetría tabular generada por el clúster híbrido MPI + CUDA + OpenMP
(data/output/telemetry_t0.csv) mediante pandas/numpy y la transforma en un
archivo JSON estructurado por marcas de tiempo para el visor 3D (Three.js),
calculando además elementos orbitales keplerianos y diagnóstico simpléctico.
"""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

# Constantes astrodinámicas (SI) idénticas a include/astrodynamics.h
G_CONST = 6.67430e-11
SOLAR_MASS = 1.98847e30
MU_SUN = G_CONST * SOLAR_MASS
AU_TO_METERS = 1.495978707e11
RAD_TO_DEG = 180.0 / math.pi


def compute_orbital_catalog(df_t0: pd.DataFrame) -> list[dict]:
    """
    Calcula los parámetros orbitales heliocéntricos iniciales (a, e, i, q, Q)
    y clasifica cada asteroide NEA en los grupos dinámicos reales:
      - Atón (Aten):   a < 1.0 UA y Q > 0.983 UA
      - Apolo (Apollo): a >= 1.0 UA y q <= 1.017 UA
      - Amor:          a >= 1.0 UA y 1.017 < q <= 1.300 UA
      - Exterior/Interior: otros asteroides cercanos
    """
    df_sorted = df_t0.sort_values("body_id")
    catalog = []

    for row in df_sorted.itertuples(index=False):
        bid = int(row.body_id)
        mass = float(row.mass)
        rx, ry, rz = float(row.pos_x), float(row.pos_y), float(row.pos_z)
        vx, vy, vz = float(row.vel_x), float(row.vel_y), float(row.vel_z)

        if bid == 0:
            catalog.append({
                "id": 0,
                "name": "Sol (G2V)",
                "orbit_class": "Sun",
                "mass": mass,
                "a_au": 0.0,
                "ecc": 0.0,
                "inc_deg": 0.0,
                "q_au": 0.0,
                "Q_au": 0.0,
                "period_days": 0.0,
                "pha": False,
            })
            continue

        r_mag = math.sqrt(rx * rx + ry * ry + rz * rz)
        v_sq = vx * vx + vy * vy + vz * vz
        r_au = r_mag / AU_TO_METERS

        # Momento angular específico h = r x v
        hx = ry * vz - rz * vy
        hy = rz * vx - rx * vz
        hz = rx * vy - ry * vx
        h_mag = math.sqrt(hx * hx + hy * hy + hz * hz)

        # Inclinación respecto a la eclíptica
        inc_deg = math.acos(max(-1.0, min(1.0, hz / h_mag))) * RAD_TO_DEG if h_mag > 0 else 0.0

        # Energía orbital específica vis-viva: eps = v^2 / 2 - mu / r = -mu / (2a)
        spec_energy = 0.5 * v_sq - (MU_SUN / r_mag)
        if spec_energy < 0:
            a_m = -MU_SUN / (2.0 * spec_energy)
            a_au = a_m / AU_TO_METERS
        else:
            a_au = r_au

        # Vector de excentricidad (Laplace-Runge-Lenz): e_vec = (v x h)/mu - r / |r|
        ex = (vy * hz - vz * hy) / MU_SUN - (rx / r_mag)
        ey = (vz * hx - vx * hz) / MU_SUN - (ry / r_mag)
        ez = (vx * hy - vy * hx) / MU_SUN - (rz / r_mag)
        ecc = math.sqrt(ex * ex + ey * ey + ez * ez)

        q_au = a_au * (1.0 - ecc)
        Q_au = a_au * (1.0 + ecc)
        period_days = 365.25 * (a_au ** 1.5) if a_au > 0 else 365.25

        if bid == 1:
            orbit_class = "Earth"
            name = "Tierra (Terra)"
            pha = False
        else:
            # Clasificación taxonómica dinámica NEA (Criterios JPL CNEOS)
            if a_au < 1.0:
                orbit_class = "Aten"
            elif q_au <= 1.017:
                orbit_class = "Apollo"
            else:
                orbit_class = "Amor"

            # Criterio de aproximación orbital cercana a la órbita terrestre (~MOID proxy <= 0.05 UA)
            pha = (abs(q_au - 1.0) <= 0.05 or (q_au <= 1.0 <= Q_au and abs(inc_deg) < 4.5)) and mass >= 1.0e13
            name = f"NEA-{bid:04d} ({orbit_class})"

        catalog.append({
            "id": bid,
            "name": name,
            "orbit_class": orbit_class,
            "mass": float(f"{mass:.4e}"),
            "a_au": round(a_au, 4),
            "ecc": round(ecc, 4),
            "inc_deg": round(inc_deg, 2),
            "q_au": round(q_au, 4),
            "Q_au": round(Q_au, 4),
            "period_days": round(period_days, 1),
            "pha": bool(pha),
        })

    return catalog


def convert_csv_to_json(csv_path: Path, json_path: Path) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV de entrada: {csv_path}")

    print(f"[Pipeline Python] Leyendo telemetría tabular desde: {csv_path} ...")
    df = pd.read_csv(csv_path)

    required_cols = {"body_id", "step", "time_s", "mass", "pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z", "acc_x", "acc_y", "acc_z"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes en el CSV: {missing}")

    # Ordenar por paso temporal y body_id para coherencia determinista SoA
    df = df.sort_values(["step", "body_id"]).reset_index(drop=True)

    unique_steps = df["step"].unique()
    num_frames = len(unique_steps)
    num_bodies = int(df["body_id"].nunique())
    max_step = int(unique_steps[-1]) if num_frames > 0 else 0

    # Inferir dt unitario del integrador C++ (por defecto 3600 s)
    if num_frames >= 2:
        df_s0 = df[df["step"] == unique_steps[0]].iloc[0]
        df_s1 = df[df["step"] == unique_steps[1]].iloc[0]
        d_step = int(df_s1["step"] - df_s0["step"])
        d_time = float(df_s1["time_s"] - df_s0["time_s"])
        dt = int(round(d_time / d_step)) if d_step > 0 else 3600
        step_stride = d_step
    else:
        dt = 3600
        step_stride = 10

    # Construir catálogo estático de elementos orbitales desde el primer fotograma
    first_step_df = df[df["step"] == unique_steps[0]]
    catalog = compute_orbital_catalog(first_step_df)

    frames = []
    initial_total_energy = None

    for step_val, group in df.groupby("step", sort=False):
        time_s = float(group["time_s"].iloc[0])

        px = group["pos_x"].to_numpy(dtype=np.float64)
        py = group["pos_y"].to_numpy(dtype=np.float64)
        pz = group["pos_z"].to_numpy(dtype=np.float64)
        vx = group["vel_x"].to_numpy(dtype=np.float64)
        vy = group["vel_y"].to_numpy(dtype=np.float64)
        vz = group["vel_z"].to_numpy(dtype=np.float64)
        ax = group["acc_x"].to_numpy(dtype=np.float64)
        ay = group["acc_y"].to_numpy(dtype=np.float64)
        az = group["acc_z"].to_numpy(dtype=np.float64)
        masses = group["mass"].to_numpy(dtype=np.float64)
        ids = group["body_id"].to_numpy(dtype=np.int32)

        v_mag = np.sqrt(vx * vx + vy * vy + vz * vz)
        a_mag = np.sqrt(ax * ax + ay * ay + az * az)

        # Energía cinética total y energía potencial heliocéntrica dominante para diagnóstico simpléctico
        kinetic_e = float(np.sum(0.5 * masses * (vx * vx + vy * vy + vz * vz)))
        # Distancia respecto al Sol (cuerpo 0) para los cuerpos i >= 1
        dx_sun = px[1:] - px[0]
        dy_sun = py[1:] - py[0]
        dz_sun = pz[1:] - pz[0]
        r_sun = np.sqrt(dx_sun * dx_sun + dy_sun * dy_sun + dz_sun * dz_sun + 1.0e12)
        potential_e = float(-np.sum(G_CONST * masses[0] * masses[1:] / r_sun))
        total_e = kinetic_e + potential_e

        if initial_total_energy is None or initial_total_energy == 0.0:
            initial_total_energy = total_e
            energy_drift = 0.0
        else:
            energy_drift = (total_e - initial_total_energy) / abs(initial_total_energy)

        # Distancia mínima de cualquier asteroide (i >= 2) a la Tierra (i == 1)
        if num_bodies > 2:
            dx_e = px[2:] - px[1]
            dy_e = py[2:] - py[1]
            dz_e = pz[2:] - pz[1]
            dist_earth_au = np.sqrt(dx_e * dx_e + dy_e * dy_e + dz_e * dz_e) / AU_TO_METERS
            min_idx = int(np.argmin(dist_earth_au))
            min_earth_dist_au = float(dist_earth_au[min_idx])
            closest_body_id = int(ids[2 + min_idx])
        else:
            min_earth_dist_au = 0.0
            closest_body_id = 0

        bodies_list = [
            {
                "id": int(ids[i]),
                "x": float(f"{px[i]:.5e}"),
                "y": float(f"{py[i]:.5e}"),
                "z": float(f"{pz[i]:.5e}"),
                "v": round(float(v_mag[i]), 1),
                "a": float(f"{a_mag[i]:.4e}"),
            }
            for i in range(len(ids))
        ]

        frames.append({
            "step": int(step_val),
            "time_s": time_s,
            "energy_k": float(f"{kinetic_e:.6e}"),
            "energy_u": float(f"{potential_e:.6e}"),
            "energy_drift": float(f"{energy_drift:.4e}"),
            "min_earth_dist_au": round(min_earth_dist_au, 5),
            "closest_body_id": closest_body_id,
            "bodies": bodies_list,
        })

    payload = {
        "total_steps": max_step,
        "num_frames": num_frames,
        "num_bodies": num_bodies,
        "dt": dt,
        "step_stride": step_stride,
        "hpc_metadata": {
            "architecture": "Hybrid MPI + CUDA (sm_89) + OpenMP SIMD",
            "memory_layout": "Structure of Arrays (SoA, 64-byte AVX-512 / L1 Cache Aligned)",
            "cuda_block_size": 256,
            "cuda_warps_per_block": 8,
            "softening_eps_m": 1000.0,
            "integrator": "Symplectic Leapfrog (Velocity Verlet K-D-K)",
            "mpi_collective": "MPI_Allgatherv (In-Place Zero-Serialization)",
        },
        "catalog": catalog,
        "frames": frames,
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))

    size_mb = json_path.stat().st_size / (1024 * 1024)
    print(f"[Pipeline Python] Exportación completada: {json_path} ({size_mb:.2f} MB)")
    print(f"                  Fotogramas: {num_frames} | Cuerpos: {num_bodies} | Paso máx: {max_step} | dt: {dt}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convierte telemetry_t0.csv (C++ HPC) a telemetry.json (Three.js)")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/output/telemetry_t0.csv"),
        help="Ruta del archivo CSV generado por bin/simulator",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("astrodynamics-viewer/public/data/telemetry.json"),
        help="Ruta de salida del JSON para el frontend Three.js",
    )
    args = parser.parse_args()
    convert_csv_to_json(args.input, args.output)


if __name__ == "__main__":
    main()

