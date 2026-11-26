"""Treinamento e avaliacao da PINN. Nao depende do Streamlit.

O progresso e reportado por um callback `progresso(fracao, texto)`, de modo que
qualquer interface (Streamlit, terminal, notebook) possa acompanhar o treino.
"""

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error

from modelos import (
    dispositivo,
    PINNBase,
    PINNMelhorada,
    perda_base,
    perda_melhorada,
)


def _sem_progresso(fracao, texto):
    pass


# =============================================================================
# FISICA / PREVISAO
# =============================================================================

def solucao_analitica(T0, Ta, k, t):
    """Solucao exata da Lei de Resfriamento de Newton."""
    return Ta + (T0 - Ta) * np.exp(-k * np.asarray(t))


def prever_ponto(modelo, t):
    """Temperatura prevista pela rede em um unico instante t."""
    modelo.eval()
    entrada = torch.tensor([[float(t)]], device=dispositivo)
    with torch.no_grad():
        return float(modelo(entrada).item())


def avaliar(modelo, t_teste, T_exata):
    """Metricas de erro da rede contra a solucao analitica."""
    modelo.eval()
    with torch.no_grad():
        T_prev = modelo(t_teste).cpu().numpy()

    mse = mean_squared_error(T_exata, T_prev)
    metricas = {
        "MSE": mse,
        "MAE": mean_absolute_error(T_exata, T_prev),
        "RMSE": float(np.sqrt(mse)),
        "Erro máximo (°C)": float(np.max(np.abs(T_exata - T_prev))),
    }
    return T_prev, metricas


# =============================================================================
# TREINAMENTO
# =============================================================================

def _treinar_original(cfg, t_fixo, progresso, base_feita, total):
    T0, Ta, k = cfg["T0"], cfg["Ta"], cfg["k"]

    torch.manual_seed(cfg["seed"])
    modelo = PINNBase(cfg["neuronios"], cfg["camadas"]).to(dispositivo)
    opt = torch.optim.Adam(modelo.parameters(), lr=cfg["lr"])
    hist = []

    for ep in range(cfg["epocas_base"]):
        opt.zero_grad()
        perda, fisica, _ = perda_base(modelo, t_fixo, T0, Ta, k)
        perda.backward()
        opt.step()
        hist.append(fisica.item())

        if ep % 50 == 0:
            progresso((base_feita + ep + 1) / total,
                      f"Original (Adam): época {ep + 1}/{cfg['epocas_base']}")
    return modelo, hist


def _treinar_melhorada(cfg, t_fixo, progresso, base_feita, total):
    T0, Ta, k, TF = cfg["T0"], cfg["Ta"], cfg["k"], cfg["T_FINAL"]
    fator = (k * (T0 - Ta)) ** 2     # perda adimensional -> unidades originais

    torch.manual_seed(cfg["seed"])
    modelo = PINNMelhorada(cfg["neuronios"], cfg["camadas"], T0, Ta, TF).to(dispositivo)
    opt = torch.optim.Adam(modelo.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=cfg["gamma"])
    hist = []

    # Fase 1: Adam
    for ep in range(cfg["epocas_adam"]):
        if cfg["reamostrar"]:
            t_ep = torch.rand(cfg["pontos"], 1, device=dispositivo) * TF
            t_ep[0, 0] = 0.0
        else:
            t_ep = t_fixo

        opt.zero_grad()
        perda = perda_melhorada(modelo, t_ep, T0, Ta, k)
        perda.backward()
        opt.step()
        sched.step()
        hist.append(perda.item() * fator)

        if ep % 50 == 0:
            progresso((base_feita + ep + 1) / total,
                      f"Melhorada (Adam): época {ep + 1}/{cfg['epocas_adam']}")

    inicio_lbfgs = len(hist)

    # Fase 2: L-BFGS (refinamento em malha fixa)
    if cfg["iter_lbfgs"] > 0:
        progresso(1.0, "Refinando com L-BFGS...")
        t_lbfgs = torch.linspace(0, TF, 2 * cfg["pontos"]).reshape(-1, 1).to(dispositivo)
        opt_l = torch.optim.LBFGS(
            modelo.parameters(),
            lr=1.0,
            max_iter=cfg["iter_lbfgs"],
            tolerance_grad=1e-14,
            tolerance_change=1e-16,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt_l.zero_grad()
            perda = perda_melhorada(modelo, t_lbfgs, T0, Ta, k)
            perda.backward()
            hist.append(perda.item() * fator)
            return perda

        opt_l.step(closure)

    return modelo, hist, inicio_lbfgs


def treinar(cfg, progresso=None):
    """Treina a PINN melhorada (e, opcionalmente, a original) e avalia ambas.

    cfg: dicionario com T0, Ta, k, T_FINAL, neuronios, camadas, epocas_adam,
         iter_lbfgs, lr, gamma, pontos, reamostrar, seed, comparar, epocas_base.
    progresso: funcao opcional progresso(fracao, texto).
    """
    progresso = progresso or _sem_progresso

    T0, Ta, k, TF = cfg["T0"], cfg["Ta"], cfg["k"], cfg["T_FINAL"]
    total = cfg["epocas_adam"] + (cfg["epocas_base"] if cfg["comparar"] else 0)
    t_fixo = torch.linspace(0, TF, cfg["pontos"]).reshape(-1, 1).to(dispositivo)

    # Versao original (opcional)
    modelo_base, hist_base = None, []
    if cfg["comparar"]:
        modelo_base, hist_base = _treinar_original(cfg, t_fixo, progresso, 0, total)

    # Versao melhorada
    base_feita = cfg["epocas_base"] if cfg["comparar"] else 0
    modelo_mel, hist_mel, inicio_lbfgs = _treinar_melhorada(
        cfg, t_fixo, progresso, base_feita, total
    )

    progresso(1.0, "Treinamento concluído")

    # Avaliacao
    t_teste = torch.linspace(0, TF, 200).reshape(-1, 1).to(dispositivo)
    t_np = t_teste.cpu().numpy()
    T_exata = solucao_analitica(T0, Ta, k, t_np)

    T_mel, met_mel = avaliar(modelo_mel, t_teste, T_exata)
    met_mel["Perda física final"] = hist_mel[-1]

    T_base, met_base = None, None
    if modelo_base is not None:
        T_base, met_base = avaliar(modelo_base, t_teste, T_exata)
        met_base["Perda física final"] = hist_base[-1]

    return {
        "cfg": cfg,
        "t": t_np.flatten(),
        "T_exata": T_exata.flatten(),
        "T_mel": T_mel.flatten(),
        "T_base": None if T_base is None else T_base.flatten(),
        "met_mel": met_mel,
        "met_base": met_base,
        "hist_mel": hist_mel,
        "hist_base": hist_base,
        "inicio_lbfgs": inicio_lbfgs,
        "modelo_mel": modelo_mel,
        "modelo_base": modelo_base,
    }
