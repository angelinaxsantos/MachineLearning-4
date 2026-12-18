"""
pinn_projectile.py
==================
Physics-Informed Neural Network (PINN) para o movimento de projétil com arrasto.
Projeto Prático 4 (ML, UBI).

Rede: t -> [x, y, vx, vy]
Perda total:
    L = L_data + lambda_phys * L_phys
    L_data : MSE entre (x, y) previstos e as observações
    L_phys : MSE dos resíduos das 4 EDOs em pontos de colocação espalhados por
             TODO o domínio temporal [0, t_max] (inclui a zona não observada):
                 r1 = dx/dt  - vx
                 r2 = dy/dt  - vy
                 r3 = dvx/dt + k |v| vx
                 r4 = dvy/dt + g + k |v| vy
             (arrasto linear: |v| é substituído por 1; sem arrasto: termo k removido)
As derivadas d/dt são calculadas por diferenciação automática (torch.autograd).

Problema inverso (--k-mode learn): k = c/m passa a ser um parâmetro treinável
(k = exp(log_k), para garantir k > 0) e é estimado em conjunto com a rede.
A velocidade inicial (módulo e ângulo) é lida das saídas vx(0), vy(0).

Uso:
    python pinn_projectile.py --data data/early_noise0.01_seed42.npz
    python pinn_projectile.py --data data/early_noise0.01_seed42.npz --k-mode known
    python pinn_projectile.py --data data/sparse_noise0.05_seed42.npz --lam 10
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from classical_models import MLP, predicted_summary, rmse_in_out, set_seed
from simulate_projectile import load_dataset, trajectory_summary


class PINN:
    name = "PINN"

    def __init__(self, t_max: float, g: float = 9.81, drag: str = "quadratic",
                 k_mode: str = "learn", k_true: float | None = None, k_init: float = 0.05,
                 lam: float = 1.0, n_colloc: int = 256, hidden: int = 64, layers: int = 4,
                 epochs: int = 8000, lr: float = 3e-3, lbfgs_iters: int = 2000,
                 seed: int = 0, verbose: bool = True,
                 use_ic: bool = False, x0: float = 0.0, y0: float = 0.0, ic_weight: float = 1.0):
        """
        t_max  : fim do domínio temporal onde a física é imposta (e escala temporal T).
        k_mode : "known" -> usa k_true fixo (problema direto)
                 "learn" -> estima k (problema inverso), começando em k_init
        lam    : peso da perda física (lambda_phys). lam = 0 -> NN só-dados.
        use_ic : se True, junta a perda de condição inicial
                 L_ic = ((x(0)-x0)^2 + (y(0)-y0)^2) / L^2  (ponto de lançamento conhecido),
                 com peso ic_weight. A velocidade inicial continua desconhecida.
        """
        self.use_ic, self.x0, self.y0, self.ic_weight = use_ic, x0, y0, ic_weight
        if k_mode == "known" and k_true is None:
            raise ValueError("k_mode='known' exige k_true.")
        self.T, self.g, self.drag = float(t_max), g, drag
        self.k_mode, self.k_true, self.k_init = k_mode, k_true, k_init
        self.lam, self.n_colloc = lam, n_colloc
        self.hidden, self.layers = hidden, layers
        self.epochs, self.lr, self.lbfgs_iters = epochs, lr, lbfgs_iters
        self.seed, self.verbose = seed, verbose
        self.name = f"PINN (λ={lam:g})"

    # -- parâmetro físico -----------------------------------------------------
    @property
    def k(self) -> torch.Tensor:
        if self.k_mode == "learn":
            return torch.exp(self.log_k)
        return torch.tensor(self.k_true, dtype=torch.float32)

    # -- forward em unidades físicas ------------------------------------------
    def _state(self, t: torch.Tensor):
        """t [N,1] (requires_grad) -> x, y, vx, vy em unidades físicas, cada um [N,1]."""
        out = self.net(t / self.T)
        x = out[:, 0:1] * self.L
        y = out[:, 1:2] * self.L
        vx = out[:, 2:3] * self.V
        vy = out[:, 3:4] * self.V
        return x, y, vx, vy

    @staticmethod
    def _d(f, t):
        return torch.autograd.grad(f, t, torch.ones_like(f), create_graph=True)[0]

    def residuals(self, t: torch.Tensor):
        """Resíduos das 4 EDOs (em unidades físicas) nos instantes t."""
        x, y, vx, vy = self._state(t)
        dx, dy = self._d(x, t), self._d(y, t)
        dvx, dvy = self._d(vx, t), self._d(vy, t)
        if self.drag == "quadratic":
            speed = torch.sqrt(vx ** 2 + vy ** 2 + 1e-12)
        elif self.drag == "linear":
            speed = 1.0
        else:                      # "none": sem arrasto, só gravidade
            speed = 0.0
        k = self.k
        r1 = dx - vx
        r2 = dy - vy
        r3 = dvx + k * speed * vx
        r4 = dvy + self.g + k * speed * vy
        return r1, r2, r3, r4

    def _physics_loss(self, t_c):
        r1, r2, r3, r4 = self.residuals(t_c)
        # adimensionalização: posições/velocidades por V, acelerações por V/T
        A = self.V / self.T
        return (torch.mean((r1 / self.V) ** 2) + torch.mean((r2 / self.V) ** 2)
                + torch.mean((r3 / A) ** 2) + torch.mean((r4 / A) ** 2))

    def _data_loss(self, t_d, xy_d):
        x, y, _, _ = self._state(t_d)
        return torch.mean(((torch.cat([x, y], 1) - xy_d) / self.L) ** 2)

    # -- treino -----------------------------------------------------------------
    def fit(self, t, x, y):
        set_seed(self.seed)
        self.L = float(max(np.max(np.abs(x)), np.max(np.abs(y)), 1.0))
        self.V = self.L / self.T
        self.net = MLP(1, 4, self.hidden, self.layers)
        params = list(self.net.parameters())
        if self.k_mode == "learn":
            self.log_k = torch.nn.Parameter(torch.tensor(np.log(self.k_init), dtype=torch.float32))
            params.append(self.log_k)

        t_d = torch.tensor(t, dtype=torch.float32).view(-1, 1)
        xy_d = torch.tensor(np.stack([x, y], 1), dtype=torch.float32)
        t_c = torch.linspace(0.0, self.T, self.n_colloc).view(-1, 1).requires_grad_(True)

        t_0 = torch.zeros(1, 1)
        xy_0 = torch.tensor([[self.x0, self.y0]], dtype=torch.float32)

        self.history = {"epoch": [], "loss": [], "data": [], "phys": [], "k": []}

        def total_loss():
            ld = self._data_loss(t_d, xy_d)
            lp = self._physics_loss(t_c) if self.lam > 0 else torch.tensor(0.0)
            loss = ld + self.lam * lp
            if self.use_ic:
                loss = loss + self.ic_weight * self._data_loss(t_0, xy_0)
            return loss, ld, lp

        def log(ep, loss, ld, lp):
            self.history["epoch"].append(ep)
            self.history["loss"].append(loss.item())
            self.history["data"].append(ld.item())
            self.history["phys"].append(lp.item())
            self.history["k"].append(float(self.k.item()))

        t0 = time.time()
        opt = torch.optim.Adam(params, lr=self.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(self.epochs // 3, 1), gamma=0.5)
        for ep in range(self.epochs):
            opt.zero_grad()
            loss, ld, lp = total_loss()
            loss.backward()
            opt.step()
            sched.step()
            if ep % 50 == 0:
                log(ep, loss, ld, lp)
            if self.verbose and ep % 2000 == 0:
                print(f"  [Adam] ep {ep:5d}  L={loss.item():.3e}  data={ld.item():.3e}  "
                      f"phys={lp.item():.3e}  k={self.k.item():.4f}")

        # afinação final com L-BFGS (habitual em PINNs; converge melhor no fim)
        if self.lbfgs_iters > 0:
            lbfgs = torch.optim.LBFGS(params, lr=1.0, max_iter=self.lbfgs_iters,
                                      tolerance_grad=1e-9, tolerance_change=1e-12,
                                      history_size=50, line_search_fn="strong_wolfe")

            def closure():
                lbfgs.zero_grad()
                loss, _, _ = total_loss()
                loss.backward()
                return loss

            lbfgs.step(closure)
            loss, ld, lp = total_loss()
            log(self.epochs + self.lbfgs_iters, loss, ld, lp)
            if self.verbose:
                print(f"  [LBFGS] L={loss.item():.3e}  data={ld.item():.3e}  "
                      f"phys={lp.item():.3e}  k={self.k.item():.4f}")

        self.train_time = time.time() - t0
        return self

    # -- previsão -----------------------------------------------------------------
    def predict(self, t):
        """Mesma interface dos baselines: x, y, vx, vy, ax, ay (numpy)."""
        tt = torch.tensor(np.asarray(t), dtype=torch.float32).view(-1, 1).requires_grad_(True)
        x, y, vx, vy = self._state(tt)
        ax, ay = self._d(vx, tt), self._d(vy, tt)
        f = lambda z: z.detach().numpy().ravel()
        return {"x": f(x), "y": f(y), "vx": f(vx), "vy": f(vy), "ax": f(ax), "ay": f(ay)}

    def initial_velocity(self):
        """Velocidade inicial estimada: módulo [m/s] e ângulo [graus]."""
        p = self.predict(np.array([0.0]))
        vx0, vy0 = p["vx"][0], p["vy"][0]
        return float(np.hypot(vx0, vy0)), float(np.degrees(np.arctan2(vy0, vx0)))

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "L": self.L, "V": self.V, "T": self.T,
                    "k": float(self.k.item()), "k_mode": self.k_mode, "lam": self.lam}, path)


# ---------------------------------------------------------------------------
# CLI: treino de uma PINN num dataset
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Treina uma PINN num dataset de observações.")
    ap.add_argument("--data", default="data/early_noise0.01_seed42.npz")
    ap.add_argument("--lam", type=float, default=1.0, help="peso da perda física")
    ap.add_argument("--k-mode", choices=["known", "learn"], default="learn")
    ap.add_argument("--k-init", type=float, default=0.05)
    ap.add_argument("--t-max-factor", type=float, default=1.25,
                    help="domínio da física = [0, fator * t_voo verdadeiro]")
    ap.add_argument("--epochs", type=int, default=8000)
    ap.add_argument("--lbfgs", type=int, default=2000)
    ap.add_argument("--n-colloc", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--use-ic", action="store_true",
                    help="impõe o ponto de lançamento conhecido x(0)=x0, y(0)=y0")
    args = ap.parse_args()

    traj, obs, p = load_dataset(args.data)
    T_true = float(traj["t"][-1])
    t_max = args.t_max_factor * T_true

    pinn = PINN(t_max=t_max, g=p.g, drag=p.drag, k_mode=args.k_mode, k_true=p.k,
                k_init=args.k_init, lam=args.lam, n_colloc=args.n_colloc,
                epochs=args.epochs, lbfgs_iters=args.lbfgs, seed=args.seed,
                use_ic=args.use_ic, x0=p.x0, y0=p.y0)
    print(f"Dataset: {args.data} ({obs['regime']}, ruído={obs['noise']}, n={len(obs['t'])})")
    print(f"PINN: λ={args.lam}, k_mode={args.k_mode}, use_ic={args.use_ic}, "
          f"domínio físico [0, {t_max:.2f}] s")
    pinn.fit(obs["t"], obs["x"], obs["y"])

    pr = pinn.predict(traj["t"])
    r_in, r_out = rmse_in_out(pr, traj, obs["t_obs_min"], obs["t_obs_max"])
    s_pred = predicted_summary(pinn, T_true)
    s_true = trajectory_summary(traj)
    v0_est, ang_est = pinn.initial_velocity()
    k_est = float(pinn.k.item())

    print(f"\nTempo de treino: {pinn.train_time:.1f} s")
    print(f"RMSE dentro = {r_in:.2f} m | RMSE fora = {r_out:.2f} m")
    for key in ("range", "max_height", "time_of_flight"):
        print(f"  {key:<15} previsto = {s_pred[key]:8.3f}   verdadeiro = {s_true[key]:8.3f}")
    print(f"  k (c/m)         estimado = {k_est:8.4f}   verdadeiro = {p.k:8.4f}"
          + ("" if args.k_mode == "learn" else "   (fixo)"))
    print(f"  v0              estimado = {v0_est:8.3f}   verdadeiro = {p.v0:8.3f}")
    print(f"  ângulo          estimado = {ang_est:8.3f}   verdadeiro = {p.angle_deg:8.3f}")

    os.makedirs(args.out, exist_ok=True)
    tag = (f"pinn_{os.path.splitext(os.path.basename(args.data))[0]}"
           f"_lam{args.lam:g}_{args.k_mode}{'_ic' if args.use_ic else ''}")
    result = {"data": args.data, "regime": obs["regime"], "noise": obs["noise"],
              "lam": args.lam, "k_mode": args.k_mode, "use_ic": args.use_ic, "seed": args.seed,
              "rmse_in": r_in, "rmse_out": r_out, "pred": s_pred, "true": s_true,
              "k_est": k_est, "k_true": p.k, "v0_est": v0_est, "v0_true": p.v0,
              "angle_est": ang_est, "angle_true": p.angle_deg,
              "train_time_s": pinn.train_time, "history": pinn.history}
    with open(os.path.join(args.out, tag + ".json"), "w") as f:
        json.dump(result, f, indent=1)
    pinn.save(os.path.join(args.out, tag + ".pt"))

    if not args.no_plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(traj["x"], traj["y"], "k-", lw=2, label="Verdadeira")
        ax[0].scatter(obs["x"], obs["y"], c="k", s=18, zorder=5, label="Observações")
        ax[0].plot(pr["x"], pr["y"], "r--", lw=1.8, label=pinn.name)
        ax[0].axhline(0, color="gray", lw=0.8)
        ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
        ax[0].set_title(f"{obs['regime']}, ruído {obs['noise']:.2f}")
        ax[0].legend(fontsize=8)
        h = pinn.history
        ax[1].semilogy(h["epoch"], h["data"], label="L_data")
        ax[1].semilogy(h["epoch"], h["phys"], label="L_phys")
        if args.k_mode == "learn":
            a2 = ax[1].twinx()
            a2.plot(h["epoch"], h["k"], "g-", lw=1, label="k estimado")
            a2.axhline(p.k, color="g", ls=":", lw=1)
            a2.set_ylabel("k", color="g")
        ax[1].set_xlabel("época"); ax[1].set_title("Curvas de treino")
        ax[1].legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, tag + ".png"), dpi=150)
        print(f"\nResultados em {args.out}/{tag}.json/.pt/.png")


if __name__ == "__main__":
    main()
