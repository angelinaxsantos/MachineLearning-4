# Physics-Inspired Machine Learning — Movimento de projétil com arrasto

Comparação entre modelos clássicos só-dados e uma **PINN** (Physics-Informed Neural Network) na previsão de trajetórias de projéteis 2D com resistência do ar quadrática, quando as observações são escassas, ruidosas ou cobrem apenas parte do voo.

Machine Learning — Projeto Prático 4, UBI, 2026/27.

## Estrutura

```
├── simulate_projectile.py   # simulador e geração dos datasets de observações
├── classical_models.py      # baselines só-dados: polinómio, spline, NN
├── pinn_projectile.py       # PINN t -> [x, y, vx, vy] + problema inverso
├── evaluate.py              # métricas e experiências em lote
├── analise_resultados.ipynb # análise dos resultados (relatório)
├── requirements.txt
├── data/                    # gerado por simulate_projectile.py
├── results/                 # gerado por evaluate.py
└── outputs/                 # gerado pelos scripts individuais
```

## Instalação

Python ≥ 3.10. Não é necessária GPU (todo o projeto corre em CPU).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

## Reproduzir os resultados

```bash
# 1. Gerar os datasets (segundos)
python simulate_projectile.py --seed 42

# 2. Treinar e avaliar todos os modelos em todas as experiências (~15-20 min)
python evaluate.py --exp all --use-ic

# 3. Abrir o notebook e correr todas as células (segundos; não treina nada)
jupyter notebook analise_resultados.ipynb
```

O passo 2 pode ser corrido por partes:

```bash
python evaluate.py --exp main   --use-ic   # ~3.5 min
python evaluate.py --exp noise  --use-ic   # ~5 min
python evaluate.py --exp lambda --use-ic   # ~2.5 min
python evaluate.py --exp ic                # ~2.5 min
python evaluate.py --exp misspec --use-ic  # ~3 min (PINN com modelo físico errado)
```

Os treinos já feitos ficam em cache em `results/preds/`; voltar a correr um comando reaproveita-os. Para recalcular: `--force`. Para testar o pipeline em poucos segundos (resultados sem valor): `--quick`.

### Scripts individuais

```bash
python simulate_projectile.py --drag linear --k 0.2            # outro modelo de arrasto
python classical_models.py --data data/early_noise0.01_seed42.npz [--use-ic]
python pinn_projectile.py  --data data/early_noise0.01_seed42.npz --lam 1 --k-mode learn [--use-ic]
python pinn_projectile.py  --data data/early_noise0.01_seed42.npz --k-mode known   # k fixo (problema direto)
```

Todos os scripts aceitam `--help`.

## Parâmetros

### Física (ground truth)

| Parâmetro | Valor |
|---|---|
| Modelo | arrasto quadrático: $\dot v = -g\,\hat y - k\,\lVert v\rVert\,v$ |
| $v_0$ | 50 m/s |
| Ângulo | 45° |
| $k = c/m$ | 0.02 m⁻¹ |
| $g$ | 9.81 m/s² |
| Ponto de lançamento | (0, 0) |
| Resultado | alcance 64.43 m, $h_{max}$ 25.61 m, tempo de voo 4.507 s |

Integração: `scipy.integrate.solve_ivp` (DOP853, rtol = atol = 1e-10) com evento em $y = 0$; validado contra RK4 próprio (erro máximo ~4e-6 m).

### Datasets

| Regime | Nº de pontos | Cobertura temporal |
|---|---|---|
| `dense` | 200 | todo o voo, sem ruído |
| `sparse` | 15 | aleatória em todo o voo |
| `early` | 15 | aleatória nos primeiros 35% do voo |
| `gap` | 20 | todo o voo exceto 35%–70% |

Ruído gaussiano com σ = nível × max(alcance, h_max): níveis 0, 0.01, 0.05, 0.10 (σ = 0, 0.64, 3.22, 6.44 m).

### Modelos

| Modelo | Configuração |
|---|---|
| Polinómio | grau 3 em x(t) e y(t) |
| Spline | cúbica de suavização, s = 0.3·n·σ² |
| NN só-dados | MLP 4×64, tanh, Adam lr 1e-3, 5000 épocas |
| PINN | MLP 4×64, tanh, saída [x, y, vx, vy]; Adam lr 3e-3 (8000 épocas, StepLR γ=0.5) + L-BFGS (≤ 2000 iterações); 256 pontos de colocação em [0, 1.25·t_voo]; λ = 1; k inicial = 0.05 |

Na experiência `misspec`, a PINN é treinada com arrasto linear ou sem arrasto sobre os mesmos dados (gerados com arrasto quadrático), para mostrar o efeito de um modelo físico errado.

Limitações assumidas: o domínio dos pontos de colocação usa o tempo de voo verdadeiro (×1.25); λ = 1 foi fixado antes da ablação (λ ∈ [0.01, 0.1] é ligeiramente melhor).

Com `--use-ic`, a PINN recebe a perda de condição inicial $x(0) = y(0) = 0$ e os baselines recebem o ponto (t=0, 0, 0) como observação extra.

### Seeds

Seed única **42** para a geração dos dados (`numpy.random.default_rng`) e para a inicialização das redes (`torch.manual_seed`, `np.random.seed`). Com a mesma seed, os resultados podem diferir ligeiramente entre máquinas (ordem das operações de vírgula flutuante no PyTorch); as conclusões não mudam.

## Ficheiros gerados

| Comando | Ficheiros |
|---|---|
| `simulate_projectile.py` | `data/{regime}_noise{nível}_seed42.npz` (13 ficheiros), `data/ground_truth.json` |
| `classical_models.py` | `outputs/baselines_{dataset}[_ic].png` |
| `pinn_projectile.py` | `outputs/pinn_{dataset}_lam{λ}_{k_mode}[_ic].json / .pt / .png` |
| `evaluate.py` | `results/main_ic.csv`, `results/noise_ic.csv`, `results/lambda_ic.csv`, `results/ic.csv`, `results/misspec_ic.csv`; `results/preds/*.npz` (previsões) e `*.json` (métricas e histórico de treino) |

Colunas principais dos CSV: `rmse_in`, `rmse_out` (RMSE da posição dentro/fora do intervalo observado), `range`, `max_height`, `tof` e respetivos erros, `returns_to_ground`, `res_in`, `res_out` (norma RMS do resíduo da lei de aceleração), e na PINN `k_est`, `v0_est`, `angle_est` e erros relativos.

## Resultados principais (seed 42, `--use-ic`)

| Regime early, ruído 1% | RMSE fora | Prevê o impacto |
|---|---|---|
| Polinómio | 55.1 m | não |
| Spline | 1265.7 m | não |
| NN só-dados | 12.3 m | não |
| **PINN** | **0.60 m** | sim (erro no alcance 0.98 m) |

Problema inverso (PINN, early): k estimado = 0.0197 sem ruído, 0.0193 com 1%, 0.0140 com 10% (verdadeiro 0.02).

Modelo físico errado (early, ruído 1%): a PINN com arrasto linear tem RMSE fora de 19.0 m e sem arrasto 23.7 m, piores do que a NN só-dados (12.3 m). Impor a física errada é pior do que não impor nenhuma.

A análise completa está em `analise_resultados.ipynb`.

## Referência

M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", *Journal of Computational Physics*, 378, 686–707, 2019.
