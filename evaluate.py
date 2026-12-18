"""
evaluate.py
===========
Métricas e experiências em lote do Projeto Prático 4 (ML, UBI).

Métricas (para qualquer modelo com .predict(t) -> x, y, vx, vy, ax, ay):
    rmse_in / rmse_out     : RMSE da posição dentro/fora do intervalo observado
    range, max_height, tof : previstos (NaN se o modelo nunca volta ao solo)
    err_range, err_hmax, err_tof : erros absolutos face à verdade
    res_in / res_out       : norma RMS dos resíduos da lei de aceleração
                             (ax + k|v|vx, ay + g + k|v|vy, com o k VERDADEIRO),
                             dentro/fora do intervalo observado
    k_est, v0_est, angle_est : só para a PINN (problema inverso)

Experiências (cada uma gera results/<exp>.csv e as previsões em results/preds/):
    main    : 4 regimes (dense, sparse, early, gap) x todos os modelos
    noise   : regimes sparse e early x 4 níveis de ruído x todos os modelos
    lambda  : ablação do peso da física, λ ∈ {0, 0.01, 0.1, 1, 10}, regime early
    ic      : PINN com/sem ponto de lançamento conhecido, regime early x ruído
    misspec : PINN com modelo físico errado (arrasto linear / sem arrasto) sobre
              dados gerados com arrasto quadrático, regimes early e sparse
    all     : todas as anteriores

Os resultados já calculados são reaproveitados (cache em results/preds/);
use --force para recalcular.

Uso:
    python evaluate.py --exp main
    python evaluate.py --exp all --use-ic
    python evaluate.py --exp lambda --force
    python evaluate.py --exp main --quick      # teste rápido (poucas épocas), só para verificar que corre
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from classical_models import (DataOnlyNN, PolynomialBaseline, SplineBaseline,
                              add_launch_point, predicted_summary, rmse_in_out)
from pinn_projectile import PINN
from simulate_projectile import load_dataset, trajectory_summary

RESULTS = "results"
PRED_DIR = os.path.join(RESULTS, "preds")
T_MAX_FACTOR = 1.25          # domínio da física = [0, 1.25 * t_voo verdadeiro]
MODELS = ["poly", "spline", "nn", "pinn"]


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def acceleration_residuals(pred: dict, k: float, g: float, drag: str = "quadratic"):
    """Resíduos da lei de aceleração com os parâmetros VERDADEIROS."""
    vx, vy, ax, ay = pred["vx"], pred["vy"], pred["ax"], pred["ay"]
    speed = np.sqrt(vx ** 2 + vy ** 2) if drag == "quadratic" else 1.0
    if drag == "none":
        return ax, ay + g
    return ax + k * speed * vx, ay + g + k * speed * vy


def evaluate_model(model, traj: dict, obs: dict, p) -> dict:
    """Calcula todas as métricas de um modelo já treinado."""
    T = float(traj["t"][-1])
    t_lo, t_hi = obs["t_obs_min"], obs["t_obs_max"]
    pred = model.predict(traj["t"])

    r_in, r_out = rmse_in_out(pred, traj, t_lo, t_hi)
    s_pred = predicted_summary(model, T)
    s_true = trajectory_summary(traj)

    rx, ry = acceleration_residuals(pred, p.k, p.g, p.drag)
    rn = np.sqrt(rx ** 2 + ry ** 2)
    inside = (traj["t"] >= t_lo) & (traj["t"] <= t_hi)
    res_in = float(np.sqrt(np.mean(rn[inside] ** 2))) if inside.any() else np.nan
    res_out = float(np.sqrt(np.mean(rn[~inside] ** 2))) if (~inside).any() else np.nan

    m = {"rmse_in": r_in, "rmse_out": r_out,
         "range": s_pred["range"], "max_height": s_pred["max_height"],
         "tof": s_pred["time_of_flight"],
         "err_range": abs(s_pred["range"] - s_true["range"]),
         "err_hmax": abs(s_pred["max_height"] - s_true["max_height"]),
         "err_tof": abs(s_pred["time_of_flight"] - s_true["time_of_flight"]),
         "returns_to_ground": bool(np.isfinite(s_pred["range"])),
         "res_in": res_in, "res_out": res_out}

    if isinstance(model, PINN):
        v0, ang = model.initial_velocity()
        k_est = float(model.k.item())
        m.update({"k_est": k_est, "k_true": p.k, "k_rel_err": abs(k_est - p.k) / p.k,
                  "v0_est": v0, "v0_true": p.v0, "v0_rel_err": abs(v0 - p.v0) / p.v0,
                  "angle_est": ang, "angle_true": p.angle_deg,
                  "train_time_s": model.train_time})
    return m


# ---------------------------------------------------------------------------
# Treino de um modelo num dataset (com cache)
# ---------------------------------------------------------------------------
def make_model(key, obs, traj, p, seed, lam=1.0, k_mode="learn", use_ic=False,
               model_drag=None, nn_epochs=5000, pinn_epochs=8000, lbfgs=2000):
    T = float(traj["t"][-1])
    if key == "poly":
        return PolynomialBaseline(degree=3)
    if key == "spline":
        return SplineBaseline(sigma=obs.get("sigma", 0.0), smooth=0.3)
    if key == "nn":
        return DataOnlyNN(t_scale=T_MAX_FACTOR * T, epochs=nn_epochs, seed=seed)
    if key == "pinn":
        # model_drag != None -> a PINN usa um modelo físico diferente do que gerou os dados
        return PINN(t_max=T_MAX_FACTOR * T, g=p.g, drag=model_drag or p.drag,
                    k_mode=k_mode, k_true=p.k,
                    lam=lam, epochs=pinn_epochs, lbfgs_iters=lbfgs, seed=seed,
                    verbose=False, use_ic=use_ic, x0=p.x0, y0=p.y0)
    raise ValueError(key)


def run_one(dataset, key, seed=42, lam=1.0, k_mode="learn", use_ic=False,
            model_drag=None, force=False, quick=False, **kw) -> dict:
    """Treina (ou carrega da cache) um modelo num dataset e devolve as métricas."""
    name = os.path.splitext(os.path.basename(dataset))[0]
    tag = f"{name}__{key}"
    if key == "pinn":
        tag += f"_lam{lam:g}_{k_mode}"
        if model_drag:
            tag += f"_drag-{model_drag}"
    tag += ("_ic" if use_ic else "") + ("_quick" if quick else "")
    json_path = os.path.join(PRED_DIR, tag + ".json")

    if os.path.exists(json_path) and not force:
        with open(json_path) as f:
            return json.load(f)["metrics"]

    traj, obs, p = load_dataset(dataset)
    obs_fit = add_launch_point(obs, p.x0, p.y0) if (use_ic and key != "pinn") else obs
    if quick:
        kw.update(nn_epochs=200, pinn_epochs=200, lbfgs=20)
    model = make_model(key, obs, traj, p, seed, lam, k_mode, use_ic, model_drag, **kw)

    t0 = time.time()
    model.fit(obs_fit["t"], obs_fit["x"], obs_fit["y"])
    elapsed = time.time() - t0
    metrics = evaluate_model(model, traj, obs, p)
    metrics.update({"dataset": name, "regime": obs["regime"], "noise": obs["noise"],
                    "model": key, "lam": lam if key == "pinn" else np.nan,
                    "k_mode": k_mode if key == "pinn" else "", "use_ic": use_ic,
                    "model_drag": (model_drag or p.drag) if key == "pinn" else "",
                    "seed": seed, "fit_time_s": elapsed})

    # previsões numa grelha que vai além do impacto (para os gráficos do notebook)
    T = float(traj["t"][-1])
    t_plot = np.linspace(0.0, T_MAX_FACTOR * T, 600)
    pr = model.predict(t_plot)
    os.makedirs(PRED_DIR, exist_ok=True)
    np.savez(os.path.join(PRED_DIR, tag + ".npz"), t=t_plot, **pr)
    out = {"metrics": metrics}
    if key == "pinn":
        out["history"] = model.history
    with open(json_path, "w") as f:
        json.dump(out, f, indent=1, default=float)

    print(f"  {tag:<55} rmse_out={metrics['rmse_out']:8.2f}  ({elapsed:5.1f} s)")
    return metrics


# ---------------------------------------------------------------------------
# Experiências
# ---------------------------------------------------------------------------
def ds(regime, noise, seed, data_dir):
    return os.path.join(data_dir, f"{regime}_noise{noise:.2f}_seed{seed}.npz")


def exp_main(a):
    rows = []
    for regime, noise in [("dense", 0.0), ("sparse", 0.01), ("early", 0.01), ("gap", 0.01)]:
        for key in MODELS:
            rows.append(run_one(ds(regime, noise, a.seed, a.data), key, a.seed,
                                use_ic=a.use_ic, force=a.force, quick=a.quick))
    return rows


def exp_noise(a):
    rows = []
    for regime in ["sparse", "early"]:
        for noise in [0.0, 0.01, 0.05, 0.10]:
            for key in MODELS:
                rows.append(run_one(ds(regime, noise, a.seed, a.data), key, a.seed,
                                    use_ic=a.use_ic, force=a.force, quick=a.quick))
    return rows


def exp_lambda(a):
    rows = []
    for lam in [0.0, 0.01, 0.1, 1.0, 10.0]:
        # com λ=0 não há física: k não é identificável, por isso fica "known"
        k_mode = "known" if lam == 0 else "learn"
        rows.append(run_one(ds("early", 0.01, a.seed, a.data), "pinn", a.seed, lam=lam,
                            k_mode=k_mode, use_ic=a.use_ic, force=a.force, quick=a.quick))
    return rows


def exp_ic(a):
    rows = []
    for noise in [0.0, 0.01, 0.05, 0.10]:
        for use_ic in [False, True]:
            rows.append(run_one(ds("early", noise, a.seed, a.data), "pinn", a.seed,
                                use_ic=use_ic, force=a.force, quick=a.quick))
    return rows


def exp_misspec(a):
    """
    PINN com o modelo físico certo (quadrático) vs errado (linear, sem arrasto),
    sobre os MESMOS dados gerados com arrasto quadrático.
    """
    rows = []
    for regime in ["early", "sparse"]:
        for drag in ["quadratic", "linear", "none"]:
            # sem arrasto não há k para estimar
            k_mode = "known" if drag == "none" else "learn"
            row = run_one(ds(regime, 0.01, a.seed, a.data), "pinn", a.seed,
                          k_mode=k_mode, use_ic=a.use_ic,
                          model_drag=None if drag == "quadratic" else drag,
                          force=a.force, quick=a.quick)
            # resultados da cache antiga não têm esta coluna -> preencher sempre
            rows.append({**row, "model_drag": drag})
    return rows


EXPERIMENTS = {"main": exp_main, "noise": exp_noise, "lambda": exp_lambda, "ic": exp_ic,
               "misspec": exp_misspec}


def main():
    ap = argparse.ArgumentParser(description="Corre as experiências e guarda os resultados.")
    ap.add_argument("--exp", choices=list(EXPERIMENTS) + ["all"], default="main")
    ap.add_argument("--data", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-ic", action="store_true",
                    help="ponto de lançamento conhecido em todos os modelos (exceto na exp. 'ic')")
    ap.add_argument("--force", action="store_true", help="ignora a cache e recalcula")
    ap.add_argument("--quick", action="store_true", help="poucas épocas, só para testar o pipeline")
    a = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    exps = list(EXPERIMENTS) if a.exp == "all" else [a.exp]
    for e in exps:
        print(f"\n=== Experiência: {e} ===")
        t0 = time.time()
        df = pd.DataFrame(EXPERIMENTS[e](a))
        suffix = ("_ic" if a.use_ic and e != "ic" else "") + ("_quick" if a.quick else "")
        path = os.path.join(RESULTS, f"{e}{suffix}.csv")
        df.to_csv(path, index=False)
        cols = [c for c in ["regime", "noise", "model", "model_drag", "lam", "use_ic", "rmse_in", "rmse_out",
                            "err_range", "res_out", "k_est", "v0_est"] if c in df.columns]
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            print(df[cols].round(4).to_string(index=False))
        print(f"-> {path}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
