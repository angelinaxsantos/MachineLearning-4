"""
classical_models.py
===================
Baselines "data-only" para o Projeto Prático 4 (ML, UBI).
Nenhum destes modelos conhece as equações do movimento: aprendem apenas
t -> (x, y) a partir das observações.

Modelos:
    PolynomialBaseline : regressão polinomial de x(t) e y(t) (grau configurável)
    SplineBaseline     : spline cúbica de suavização (scipy UnivariateSpline)
    DataOnlyNN         : MLP t -> (x, y) treinada só com MSE nos dados (PyTorch)

Interface comum:
    model.fit(t, x, y)
    model.predict(t) -> dict com x, y, vx, vy, ax, ay  (derivadas incluídas,
                       para se poder calcular os resíduos físicos)

Uso:
    python classical_models.py --data data/early_noise0.01_seed42.npz
    python classical_models.py --data data/sparse_noise0.05_seed42.npz --degree 4
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import UnivariateSpline

from simulate_projectile import load_dataset, trajectory_summary


# ---------------------------------------------------------------------------
# 1) Regressão polinomial
# ---------------------------------------------------------------------------
class PolynomialBaseline:
    name = "Polinomial"

    def __init__(self, degree: int = 3):
        self.degree = degree
        self.name = f"Polinomial (grau {degree})"

    def fit(self, t, x, y):
        # t é reescalado para [0, 1] no intervalo observado (melhor condicionamento)
        self.t0, self.ts = float(np.min(t)), float(np.ptp(t)) or 1.0
        u = (t - self.t0) / self.ts
        self.px = np.poly1d(np.polyfit(u, x, self.degree))
        self.py = np.poly1d(np.polyfit(u, y, self.degree))
        return self

    def predict(self, t):
        u = (np.asarray(t) - self.t0) / self.ts
        s = self.ts
        dx, dy = self.px.deriv(1), self.py.deriv(1)
        ddx, ddy = self.px.deriv(2), self.py.deriv(2)
        return {"x": self.px(u), "y": self.py(u),
                "vx": dx(u) / s, "vy": dy(u) / s,
                "ax": ddx(u) / s ** 2, "ay": ddy(u) / s ** 2}


# ---------------------------------------------------------------------------
# 2) Spline cúbica de suavização
# ---------------------------------------------------------------------------
class SplineBaseline:
    name = "Spline cúbica"

    def __init__(self, sigma: float = 0.0, k: int = 3, smooth: float = 1.0):
        """
        sigma  : desvio-padrão do ruído conhecido/estimado; define o fator de
                 suavização s = smooth * n * sigma^2 (s = 0 -> interpolação exata).
        smooth : multiplicador de s. Com smooth=1 e poucos pontos ruidosos, a spline
                 tende a não ter nós interiores e fica igual a um polinómio cúbico.
        """
        self.sigma, self.k, self.smooth = sigma, k, smooth

    def fit(self, t, x, y):
        n = len(t)
        s = self.smooth * n * self.sigma ** 2 if self.sigma > 0 else 0.0
        # ext=0 -> extrapola com o último polinómio da spline
        self.sx = UnivariateSpline(t, x, k=self.k, s=s, ext=0)
        self.sy = UnivariateSpline(t, y, k=self.k, s=s, ext=0)
        return self

    def predict(self, t):
        t = np.asarray(t)
        return {"x": self.sx(t), "y": self.sy(t),
                "vx": self.sx.derivative(1)(t), "vy": self.sy.derivative(1)(t),
                "ax": self.sx.derivative(2)(t), "ay": self.sy.derivative(2)(t)}


# ---------------------------------------------------------------------------
# 3) Rede neuronal só com dados
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """MLP com tanh (suave -> derivadas de 2ª ordem bem definidas). Reutilizada na PINN."""

    def __init__(self, in_dim=1, out_dim=2, hidden=64, layers=4):
        super().__init__()
        mods, d = [], in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        mods.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*mods)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, u):
        return self.net(u)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


class DataOnlyNN:
    name = "NN só-dados"

    def __init__(self, t_scale: float, hidden=64, layers=4, epochs=5000,
                 lr=1e-3, seed=0, verbose=False):
        """
        t_scale : escala temporal usada para normalizar a entrada (u = t / t_scale).
                  Usar o mesmo valor na PINN para a comparação ser justa.
        """
        self.t_scale = t_scale
        self.hidden, self.layers = hidden, layers
        self.epochs, self.lr, self.seed, self.verbose = epochs, lr, seed, verbose

    def fit(self, t, x, y):
        set_seed(self.seed)
        self.L = float(max(np.max(np.abs(x)), np.max(np.abs(y)), 1.0))  # escala espacial
        self.model = MLP(1, 2, self.hidden, self.layers)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        u = torch.tensor(t / self.t_scale, dtype=torch.float32).view(-1, 1)
        target = torch.tensor(np.stack([x, y], 1) / self.L, dtype=torch.float32)

        self.history = []
        for ep in range(self.epochs):
            opt.zero_grad()
            loss = torch.mean((self.model(u) - target) ** 2)
            loss.backward()
            opt.step()
            self.history.append(loss.item())
            if self.verbose and ep % 1000 == 0:
                print(f"  [NN] epoch {ep:5d}  loss = {loss.item():.3e}")
        return self

    def predict(self, t):
        """Posição e derivadas (via autograd) em unidades físicas."""
        tt = torch.tensor(np.asarray(t), dtype=torch.float32).view(-1, 1).requires_grad_(True)
        out = self.model(tt / self.t_scale) * self.L
        res = {}
        for i, c in enumerate(["x", "y"]):
            p = out[:, i:i + 1]
            v = torch.autograd.grad(p, tt, torch.ones_like(p), create_graph=True)[0]
            a = torch.autograd.grad(v, tt, torch.ones_like(v), retain_graph=True)[0]
            res[c] = p.detach().numpy().ravel()
            res["v" + c] = v.detach().numpy().ravel()
            res["a" + c] = a.detach().numpy().ravel()
        return res


# ---------------------------------------------------------------------------
# Utilitários de avaliação rápida (a avaliação completa fica em evaluate.py)
# ---------------------------------------------------------------------------
def rmse_in_out(pred, traj, t_lo, t_hi):
    """RMSE da posição dentro e fora do intervalo observado [t_lo, t_hi]."""
    err = np.sqrt((pred["x"] - traj["x"]) ** 2 + (pred["y"] - traj["y"]) ** 2)
    inside = (traj["t"] >= t_lo) & (traj["t"] <= t_hi)
    r_in = float(np.sqrt(np.mean(err[inside] ** 2))) if inside.any() else np.nan
    r_out = float(np.sqrt(np.mean(err[~inside] ** 2))) if (~inside).any() else np.nan
    return r_in, r_out


def predicted_summary(model, T: float, horizon: float = 2.0, n: int = 4000) -> dict:
    """
    Alcance, altura máxima e tempo de voo PREVISTOS por um modelo.
    Avalia o modelo em [0, horizon*T] (para além do impacto verdadeiro) e procura
    o primeiro cruzamento descendente de y=0 depois do ápice previsto.
    Se o modelo nunca regressa ao solo, devolve NaN no alcance e no tempo de voo.
    """
    t = np.linspace(0.0, horizon * T, n)
    pr = model.predict(t)
    x, y = pr["x"], pr["y"]
    i_top = int(np.argmax(y))
    cross = np.where((y[i_top:-1] > 0) & (y[i_top + 1:] <= 0))[0]
    if cross.size == 0:
        return {"range": np.nan, "max_height": float(y[i_top]), "time_of_flight": np.nan}
    i = i_top + cross[0]
    f = y[i] / (y[i] - y[i + 1])
    return {"range": float(x[i] + f * (x[i + 1] - x[i])),
            "max_height": float(y[i_top]),
            "time_of_flight": float(t[i] + f * (t[i + 1] - t[i]))}


def add_launch_point(obs: dict, x0: float = 0.0, y0: float = 0.0) -> dict:
    """
    Junta o ponto de lançamento conhecido (t=0, x0, y0) às observações.
    Usado com --use-ic para os baselines receberem a mesma informação que a PINN.
    Se já existir uma observação em t=0 (ex.: regime 'dense'), não acrescenta nada
    (a spline exige tempos estritamente crescentes).
    """
    out = dict(obs)
    if np.min(obs["t"]) <= 1e-9:
        return out
    out["t"] = np.concatenate([[0.0], obs["t"]])
    out["x"] = np.concatenate([[x0], obs["x"]])
    out["y"] = np.concatenate([[y0], obs["y"]])
    return out


def build_baselines(obs, traj, degree=3, nn_epochs=5000, seed=0, smooth=0.3):
    return [PolynomialBaseline(degree),
            SplineBaseline(sigma=obs.get("sigma", 0.0), smooth=smooth),
            DataOnlyNN(t_scale=float(traj["t"][-1]), epochs=nn_epochs, seed=seed)]


def main():
    ap = argparse.ArgumentParser(description="Treina os baselines data-only num dataset.")
    ap.add_argument("--data", default="data/early_noise0.01_seed42.npz")
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=5000)
    ap.add_argument("--smooth", type=float, default=0.3, help="multiplicador da suavização da spline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--use-ic", action="store_true",
                    help="junta o ponto de lançamento conhecido (t=0, x0, y0) às observações")
    args = ap.parse_args()

    traj, obs, p = load_dataset(args.data)
    t_lo, t_hi = obs["t_obs_min"], obs["t_obs_max"]   # intervalo observado original
    if args.use_ic:
        obs = add_launch_point(obs, p.x0, p.y0)
    true_s = trajectory_summary(traj)
    print(f"Dataset: {args.data}  ({obs['regime']}, ruído={obs['noise']}, n={len(obs['t'])})")
    print(f"Verdadeiro: alcance={true_s['range']:.2f} m, h_max={true_s['max_height']:.2f} m, "
          f"t_voo={true_s['time_of_flight']:.3f} s\n")

    models = build_baselines(obs, traj, args.degree, args.epochs, args.seed, args.smooth)
    preds = {}
    print(f"{'Modelo':<22}{'RMSE in':>10}{'RMSE out':>11}{'alcance':>10}{'h_max':>12}{'t_voo':>8}")
    for m in models:
        m.fit(obs["t"], obs["x"], obs["y"])
        pr = m.predict(traj["t"])
        preds[m.name] = pr
        r_in, r_out = rmse_in_out(pr, traj, t_lo, t_hi)
        s = predicted_summary(m, float(traj["t"][-1]))
        print(f"{m.name:<22}{r_in:>10.2f}{r_out:>11.2f}{s['range']:>10.2f}"
              f"{s['max_height']:>12.2f}{s['time_of_flight']:>8.3f}")

    if not args.no_plot:
        import matplotlib.pyplot as plt
        os.makedirs(args.out, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(traj["x"], traj["y"], "k-", lw=2, label="Verdadeira")
        ax.scatter(obs["x"], obs["y"], c="k", s=18, zorder=5, label="Observações")
        for name, pr in preds.items():
            ax.plot(pr["x"], pr["y"], "--", lw=1.5, label=name)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_ylim(min(-10, traj["y"].min() - 5), traj["y"].max() * 1.6)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.set_title(f"Baselines data-only — {obs['regime']}, ruído {obs['noise']:.2f}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        name = os.path.splitext(os.path.basename(args.data))[0]
        path = os.path.join(args.out, f"baselines_{name}{'_ic' if args.use_ic else ''}.png")
        fig.savefig(path, dpi=150)
        print(f"\nFigura guardada em {path}")


if __name__ == "__main__":
    main()
