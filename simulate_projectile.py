"""
simulate_projectile.py
======================
Simulador de movimento de projétil 2D com resistência do ar e geração de
conjuntos de observações esparsas/ruidosas para o Projeto Prático 4 (ML, UBI).

Modelo (estado z = [x, y, vx, vy]):
    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = -k * |v| * vx            (arrasto quadrático, k = c/m)
    dvy/dt = -g - k * |v| * vy
Alternativa (arrasto linear):
    dvx/dt = -k * vx
    dvy/dt = -g - k * vy

Regimes de observação:
    dense  : muitas observações ao longo de todo o voo, sem ruído
    sparse : poucas observações ao longo de todo o voo, com ruído
    early  : observações só na janela inicial do voo (ex.: primeiros 35%)
    gap    : observações ao longo do voo, mas com um intervalo em falta

Uso (exemplos):
    python simulate_projectile.py                       # gera todos os regimes por omissão
    python simulate_projectile.py --noise 0.0 0.01 0.05 0.1 --seed 42
    python simulate_projectile.py --drag linear --k 0.1
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Parâmetros físicos
# ---------------------------------------------------------------------------
@dataclass
class ProjectileParams:
    v0: float = 50.0          # velocidade inicial [m/s]
    angle_deg: float = 45.0   # ângulo de lançamento [graus]
    k: float = 0.02           # c/m: coeficiente de arrasto por unidade de massa [1/m] (quadrático) ou [1/s] (linear)
    g: float = 9.81           # gravidade [m/s^2]
    x0: float = 0.0
    y0: float = 0.0
    drag: str = "quadratic"   # "quadratic" | "linear" | "none"

    def initial_state(self) -> np.ndarray:
        th = np.deg2rad(self.angle_deg)
        return np.array([self.x0, self.y0,
                         self.v0 * np.cos(th), self.v0 * np.sin(th)], dtype=float)


# ---------------------------------------------------------------------------
# Dinâmica
# ---------------------------------------------------------------------------
def rhs(t: float, z: np.ndarray, p: ProjectileParams) -> np.ndarray:
    """Lado direito da EDO dz/dt = f(t, z)."""
    x, y, vx, vy = z
    if p.drag == "quadratic":
        speed = np.sqrt(vx ** 2 + vy ** 2)
        ax = -p.k * speed * vx
        ay = -p.g - p.k * speed * vy
    elif p.drag == "linear":
        ax = -p.k * vx
        ay = -p.g - p.k * vy
    elif p.drag == "none":
        ax, ay = 0.0, -p.g
    else:
        raise ValueError(f"Modelo de arrasto desconhecido: {p.drag}")
    return np.array([vx, vy, ax, ay])


def _ground_event(t, z, p):
    return z[1]  # y = 0


_ground_event.terminal = True
_ground_event.direction = -1


def flight_time(p: ProjectileParams, t_max: float = 100.0) -> float:
    """Tempo de voo até y = 0 (impacto), via evento do solve_ivp."""
    sol = solve_ivp(rhs, (0.0, t_max), p.initial_state(), args=(p,),
                    events=_ground_event, rtol=1e-10, atol=1e-10)
    if sol.t_events[0].size == 0:
        raise RuntimeError("O projétil não atingiu o solo dentro de t_max.")
    return float(sol.t_events[0][0])


def simulate(p: ProjectileParams, n_points: int = 1000, t_end: float | None = None) -> dict:
    """
    Simula a trajetória 'verdadeira' (ground truth) numa grelha densa.
    Se t_end for None, simula até ao impacto.
    Devolve dict com t, x, y, vx, vy, ax, ay.
    """
    T = flight_time(p) if t_end is None else t_end
    t = np.linspace(0.0, T, n_points)
    sol = solve_ivp(rhs, (0.0, T), p.initial_state(), args=(p,),
                    t_eval=t, method="DOP853", rtol=1e-10, atol=1e-10)
    z = sol.y
    acc = np.array([rhs(ti, z[:, i], p)[2:] for i, ti in enumerate(t)]).T
    return {"t": t, "x": z[0], "y": z[1], "vx": z[2], "vy": z[3],
            "ax": acc[0], "ay": acc[1]}


def simulate_rk4(p: ProjectileParams, dt: float = 1e-3, t_end: float | None = None) -> dict:
    """Integrador RK4 explícito (implementação própria, para validar o solve_ivp)."""
    T = flight_time(p) if t_end is None else t_end
    n = int(np.ceil(T / dt))
    t = np.linspace(0.0, T, n + 1)
    h = t[1] - t[0]
    z = np.zeros((n + 1, 4))
    z[0] = p.initial_state()
    for i in range(n):
        k1 = rhs(t[i], z[i], p)
        k2 = rhs(t[i] + h / 2, z[i] + h / 2 * k1, p)
        k3 = rhs(t[i] + h / 2, z[i] + h / 2 * k2, p)
        k4 = rhs(t[i] + h, z[i] + h * k3, p)
        z[i + 1] = z[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return {"t": t, "x": z[:, 0], "y": z[:, 1], "vx": z[:, 2], "vy": z[:, 3]}


# ---------------------------------------------------------------------------
# Quantidades físicas de interesse
# ---------------------------------------------------------------------------
def trajectory_summary(traj: dict) -> dict:
    """Alcance, altura máxima e tempo de voo de uma trajetória (até y=0)."""
    t, x, y = traj["t"], traj["x"], traj["y"]
    # primeiro cruzamento descendente de y=0 após o lançamento
    idx = np.where((y[1:] <= 0) & (y[:-1] > 0))[0]
    if idx.size > 0:
        i = idx[0]
        frac = y[i] / (y[i] - y[i + 1])
        t_flight = t[i] + frac * (t[i + 1] - t[i])
        x_range = x[i] + frac * (x[i + 1] - x[i])
    else:
        t_flight, x_range = float(t[-1]), float(x[-1])
    return {"range": float(x_range), "max_height": float(np.max(y)),
            "time_of_flight": float(t_flight)}


# ---------------------------------------------------------------------------
# Geração de observações
# ---------------------------------------------------------------------------
def make_observations(traj: dict, regime: str, noise: float = 0.0,
                      n_obs: int | None = None, early_frac: float = 0.35,
                      gap: tuple[float, float] = (0.35, 0.70),
                      seed: int = 0) -> dict:
    """
    Gera observações (t, x, y) a partir da trajetória densa.

    noise : desvio-padrão do ruído gaussiano, como fração da escala da
            trajetória (max(alcance, altura máx.)). Ex.: 0.01 -> 1%.
    early_frac : fração do tempo de voo observada no regime 'early'.
    gap   : intervalo (em fração do tempo de voo) sem observações no regime 'gap'.
    """
    rng = np.random.default_rng(seed)
    t, x, y = traj["t"], traj["x"], traj["y"]
    T = t[-1]

    defaults = {"dense": 200, "sparse": 15, "early": 15, "gap": 20}
    if regime not in defaults:
        raise ValueError(f"Regime desconhecido: {regime}")
    n = n_obs or defaults[regime]

    if regime == "dense":
        t_obs = np.linspace(0.0, T, n)
    elif regime == "sparse":
        t_obs = np.sort(rng.uniform(0.0, T, n))
    elif regime == "early":
        t_obs = np.sort(rng.uniform(0.0, early_frac * T, n))
    elif regime == "gap":
        a, b = gap[0] * T, gap[1] * T
        len_left, len_right = a, T - b
        n_left = int(round(n * len_left / (len_left + len_right)))
        t_obs = np.sort(np.concatenate([rng.uniform(0.0, a, n_left),
                                        rng.uniform(b, T, n - n_left)]))

    x_true = np.interp(t_obs, t, x)
    y_true = np.interp(t_obs, t, y)
    scale = max(np.max(x), np.max(y))
    sigma = noise * scale
    x_obs = x_true + rng.normal(0.0, sigma, size=n) if sigma > 0 else x_true.copy()
    y_obs = y_true + rng.normal(0.0, sigma, size=n) if sigma > 0 else y_true.copy()

    t_obs_max = float(t_obs.max())
    return {"t": t_obs, "x": x_obs, "y": y_obs,
            "x_true": x_true, "y_true": y_true,
            "regime": regime, "noise": noise, "sigma": sigma,
            "t_obs_min": float(t_obs.min()), "t_obs_max": t_obs_max,
            "gap": gap if regime == "gap" else None,
            "seed": seed}


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def save_dataset(path: str, traj: dict, obs: dict, p: ProjectileParams) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path,
             t_true=traj["t"], x_true=traj["x"], y_true=traj["y"],
             vx_true=traj["vx"], vy_true=traj["vy"],
             t_obs=obs["t"], x_obs=obs["x"], y_obs=obs["y"],
             params=json.dumps(asdict(p)),
             meta=json.dumps({k: v for k, v in obs.items()
                              if k not in ("t", "x", "y", "x_true", "y_true")}))


def load_dataset(path: str) -> tuple[dict, dict, ProjectileParams]:
    d = np.load(path, allow_pickle=False)
    traj = {"t": d["t_true"], "x": d["x_true"], "y": d["y_true"],
            "vx": d["vx_true"], "vy": d["vy_true"]}
    meta = json.loads(str(d["meta"]))
    obs = {"t": d["t_obs"], "x": d["x_obs"], "y": d["y_obs"], **meta}
    p = ProjectileParams(**json.loads(str(d["params"])))
    return traj, obs, p


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Simula projéteis e gera datasets de observações.")
    ap.add_argument("--v0", type=float, default=50.0)
    ap.add_argument("--angle", type=float, default=45.0)
    ap.add_argument("--k", type=float, default=0.02, help="c/m")
    ap.add_argument("--g", type=float, default=9.81)
    ap.add_argument("--drag", choices=["quadratic", "linear", "none"], default="quadratic")
    ap.add_argument("--regimes", nargs="+", default=["dense", "sparse", "early", "gap"])
    ap.add_argument("--noise", nargs="+", type=float, default=[0.0, 0.01, 0.05, 0.10])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    p = ProjectileParams(v0=args.v0, angle_deg=args.angle, k=args.k, g=args.g, drag=args.drag)
    traj = simulate(p)
    summ = trajectory_summary(traj)

    # validação RK4 vs solve_ivp
    rk = simulate_rk4(p, t_end=traj["t"][-1])
    err = np.max(np.abs(np.interp(traj["t"], rk["t"], rk["x"]) - traj["x"]))

    print(f"Parâmetros: {asdict(p)}")
    print(f"Alcance = {summ['range']:.2f} m | h_max = {summ['max_height']:.2f} m | "
          f"t_voo = {summ['time_of_flight']:.3f} s")
    print(f"Erro máx. RK4 vs solve_ivp em x: {err:.2e} m")

    os.makedirs(args.out, exist_ok=True)
    for regime in args.regimes:
        # 'dense' é por definição limpo; os outros regimes variam o ruído
        levels = [0.0] if regime == "dense" else args.noise
        for nz in levels:
            obs = make_observations(traj, regime, noise=nz, seed=args.seed)
            name = f"{regime}_noise{nz:.2f}_seed{args.seed}.npz"
            save_dataset(os.path.join(args.out, name), traj, obs, p)
            print(f"  -> {name}: {len(obs['t'])} obs, t_obs ∈ "
                  f"[{obs['t_obs_min']:.2f}, {obs['t_obs_max']:.2f}] s, sigma = {obs['sigma']:.2f} m")

    with open(os.path.join(args.out, "ground_truth.json"), "w") as f:
        json.dump({"params": asdict(p), "summary": summ, "seed": args.seed}, f, indent=2)


if __name__ == "__main__":
    main()
