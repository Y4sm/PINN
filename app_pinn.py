"""Interface Streamlit da PINN. Contem apenas a parte visual."""

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from modelos import dispositivo
from treino import treinar, solucao_analitica, prever_ponto
from graficos import fig_temperatura, fig_convergencia, fig_erro


st.set_page_config(
    page_title="PINN - Lei de Resfriamento de Newton",
    page_icon="🌡️",
    layout="wide",
)


def mostrar(fig):
    st.pyplot(fig)
    plt.close(fig)


# =============================================================================
# BARRA LATERAL (parametros)
# =============================================================================

# Hiperparametros fixos (editar aqui se quiser experimentar)
HIPERPARAMETROS = {
    "neuronios": 32,        # neuronios por camada oculta
    "camadas": 3,           # camadas ocultas
    "epocas_adam": 5000,    # versao melhorada: fase Adam
    "iter_lbfgs": 500,      # versao melhorada: fase L-BFGS (0 = desligado)
    "lr": 0.001,            # taxa de aprendizado inicial
    "gamma": 0.999,         # decaimento exponencial da taxa de aprendizado
    "pontos": 200,          # pontos de colocacao
    "reamostrar": True,     # reamostrar pontos a cada epoca (fase Adam)
    "seed": 42,             # semente aleatoria
    "epocas_base": 10000,   # versao original: epocas de Adam
}


def barra_lateral():
    """Desenha os controles e devolve (cfg, treinar_clicado)."""
    st.sidebar.title("Parâmetros")

    with st.sidebar.expander("Física do problema", expanded=True):
        T0 = st.number_input("Temperatura inicial T₀ (°C)", value=90.0, step=1.0)
        Ta = st.number_input("Temperatura ambiente Tₐ (°C)", value=25.0, step=1.0)
        k = st.number_input("Constante de resfriamento k", value=0.05,
                            min_value=0.001, max_value=1.0, step=0.005, format="%.3f")
        T_FINAL = st.number_input("Tempo final", value=100.0, min_value=1.0, step=10.0)

    comparar = st.sidebar.checkbox("Comparar com a versão original", value=True)

    clicou = st.sidebar.button("Treinar", type="primary", use_container_width=True)

    cfg = {
        "T0": float(T0), "Ta": float(Ta), "k": float(k), "T_FINAL": float(T_FINAL),
        "comparar": bool(comparar),
        **HIPERPARAMETROS,
    }
    return cfg, clicou


# =============================================================================
# ABAS
# =============================================================================

def aba_resultados(r):
    if r is None:
        st.info("Ajuste os parâmetros na barra lateral e clique em **Treinar**.")
        return

    st.success(f"Treinamento concluído em {st.session_state['tempo']:.1f} s "
               f"(dispositivo: {dispositivo}).")

    mm, mb = r["met_mel"], r["met_base"]
    colunas = st.columns(4)
    for col, nome in zip(colunas, ("Perda física final", "Erro máximo (°C)", "RMSE", "MAE")):
        delta = f"original: {mb[nome]:.2e}" if mb else None
        col.metric(nome, f"{mm[nome]:.2e}", delta=delta, delta_color="off")

    if mb:
        tabela = pd.DataFrame({"Original": mb, "Melhorada": mm}).T
        st.dataframe(tabela.style.format("{:.3e}"), use_container_width=True)

    g1, g2, g3 = st.tabs(["Temperatura", "Convergência", "Erro absoluto"])
    with g1:
        mostrar(fig_temperatura(r))
    with g2:
        mostrar(fig_convergencia(r))
    with g3:
        mostrar(fig_erro(r))

    df = pd.DataFrame({
        "tempo": r["t"],
        "analitica": r["T_exata"],
        "pinn_melhorada": r["T_mel"],
        "erro_melhorada": np.abs(r["T_exata"] - r["T_mel"]),
    })
    if r["T_base"] is not None:
        df["pinn_original"] = r["T_base"]
        df["erro_original"] = np.abs(r["T_exata"] - r["T_base"])
    st.download_button("⬇️ Baixar previsões (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="previsoes_pinn.csv", mime="text/csv")


def aba_previsao(r):
    if r is None:
        st.info("Treine a rede primeiro para fazer previsões.")
        return

    cfg = r["cfg"]
    t_in = st.slider("Instante de tempo", 0.0, cfg["T_FINAL"],
                     value=cfg["T_FINAL"] / 2, step=cfg["T_FINAL"] / 200)

    exata = float(solucao_analitica(cfg["T0"], cfg["Ta"], cfg["k"], t_in))
    p_mel = prever_ponto(r["modelo_mel"], t_in)

    cols = st.columns(3 if r["modelo_base"] is not None else 2)
    cols[0].metric("Solução analítica", f"{exata:.4f} °C")
    cols[1].metric("PINN melhorada", f"{p_mel:.4f} °C",
                   delta=f"erro: {abs(p_mel - exata):.2e} °C", delta_color="off")
    if r["modelo_base"] is not None:
        p_base = prever_ponto(r["modelo_base"], t_in)
        cols[2].metric("PINN original", f"{p_base:.4f} °C",
                       delta=f"erro: {abs(p_base - exata):.2e} °C", delta_color="off")


def aba_sobre():
    st.markdown(r"""
### O problema
A Lei de Resfriamento de Newton diz que a temperatura de um corpo muda a uma taxa
proporcional à diferença para o ambiente:

$$\frac{dT}{dt} = -k\,(T - T_a), \qquad T(0) = T_0$$

A solução analítica é $T(t) = T_a + (T_0 - T_a)\,e^{-kt}$, usada aqui como referência.

### Como a PINN aprende
A rede recebe o tempo e devolve a temperatura. Usando diferenciação automática, calculamos
$dT/dt$ e penalizamos o **resíduo** da equação em vários pontos de colocação:

$$\mathcal{L}_{fis} = \frac{1}{N}\sum_i \left(\frac{dT}{dt} + k\,(T - T_a)\right)^2$$

### Melhorias da versão "melhorada"
- **Tempo normalizado** ($\tau = t/t_{final}$): evita saturar a $\tanh$.
- **Saída normalizada**: a rede aprende $u \approx O(1)$ em vez de valores entre 25 e 90.
- **Condição inicial rígida**: $T(0) = T_0$ por construção, sem termo extra na perda.
- **Resíduo adimensional**: perda com escala bem comportada.
- **Decaimento da taxa de aprendizado** e **reamostragem** dos pontos de colocação.
- **L-BFGS** no final para refinar o resultado do Adam.

Para comparar as duas versões de forma justa, a perda física da versão melhorada é
convertida de volta para as unidades originais.
""")


# =============================================================================
# PAGINA PRINCIPAL
# =============================================================================

def main():
    cfg, treinar_clicado = barra_lateral()

    st.title("PINN - Lei de Resfriamento de Newton")
    st.caption(r"Rede neural informada pela física que resolve  dT/dt = −k (T − Tₐ),  T(0) = T₀")

    if treinar_clicado:
        if cfg["T0"] == cfg["Ta"]:
            st.error("T₀ e Tₐ não podem ser iguais (a solução seria constante).")
        else:
            barra = st.progress(0.0, text="Iniciando...")

            def progresso(fracao, texto):
                barra.progress(min(max(fracao, 0.0), 1.0), text=texto)

            inicio = time.time()
            st.session_state["resultado"] = treinar(cfg, progresso)
            st.session_state["tempo"] = time.time() - inicio
            barra.empty()

    r = st.session_state.get("resultado")

    tab_res, tab_prev, tab_sobre = st.tabs(
        ["Resultados", "Previsão pontual", "Sobre o método"]
    )
    with tab_res:
        aba_resultados(r)
    with tab_prev:
        aba_previsao(r)
    with tab_sobre:
        aba_sobre()


main()