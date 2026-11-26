"""Graficos dos resultados da PINN. Nao depende do Streamlit nem do PyTorch.

Cada funcao recebe o dicionario `r` devolvido por treino.treinar e devolve uma
figura do matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt


def fig_temperatura(r):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(r["t"], r["T_exata"], label="Solução analítica", linewidth=2)
    if r["T_base"] is not None:
        ax.plot(r["t"], r["T_base"], ":", label="PINN original", linewidth=2)
    ax.plot(r["t"], r["T_mel"], "--", label="PINN melhorada", linewidth=2)
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Temperatura (°C)")
    ax.set_title("Lei de Resfriamento de Newton - PINN")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig


def fig_convergencia(r):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if r["hist_base"]:
        ax.plot(r["hist_base"], label="Original (Adam)", alpha=0.8)
    ax.plot(r["hist_mel"], label="Melhorada (Adam + L-BFGS)", alpha=0.8)
    if r["cfg"]["iter_lbfgs"] > 0:
        ax.axvline(r["inicio_lbfgs"], color="gray", linestyle="--",
                   label="Início do L-BFGS (eixo = avaliações)")
    ax.set_yscale("log")
    ax.set_xlabel("Épocas / avaliações da função")
    ax.set_ylabel("Perda física  (dT/dt + k(T - Ta))²")
    ax.set_title("Convergência da perda física")
    ax.legend()
    ax.grid(True, which="both", alpha=0.4)
    fig.tight_layout()
    return fig


def fig_erro(r):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if r["T_base"] is not None:
        ax.plot(r["t"], np.abs(r["T_exata"] - r["T_base"]), label="Original", linewidth=2)
    ax.plot(r["t"], np.abs(r["T_exata"] - r["T_mel"]), label="Melhorada", linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("Tempo")
    ax.set_ylabel("Erro absoluto (°C)")
    ax.set_title("Erro entre a PINN e a solução analítica")
    ax.legend()
    ax.grid(True, which="both", alpha=0.4)
    fig.tight_layout()
    return fig
