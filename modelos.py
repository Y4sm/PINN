"""Modelos (redes neurais) e funcoes de perda da PINN. Nao depende do Streamlit."""

import torch
import torch.nn as nn

# float64: a perda fisica consegue descer alem de ~1e-7
torch.set_default_dtype(torch.float64)

dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# REDES
# =============================================================================

def montar_rede(neuronios, camadas):
    blocos = [nn.Linear(1, neuronios), nn.Tanh()]
    for _ in range(camadas - 1):
        blocos += [nn.Linear(neuronios, neuronios), nn.Tanh()]
    blocos.append(nn.Linear(neuronios, 1))
    return nn.Sequential(*blocos)


class PINNBase(nn.Module):
    """Versao original: entrada t crua, saida T direta."""

    def __init__(self, neuronios, camadas):
        super().__init__()
        self.rede = montar_rede(neuronios, camadas)

    def forward(self, t):
        return self.rede(t)


class PINNMelhorada(nn.Module):
    """Entrada/saida normalizadas, condicao inicial rigida e init Xavier."""

    def __init__(self, neuronios, camadas, T0, Ta, t_final):
        super().__init__()
        self.rede = montar_rede(neuronios, camadas)
        self.T0, self.Ta, self.t_final = T0, Ta, t_final
        for m in self.rede:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain("tanh"))
                nn.init.zeros_(m.bias)

    def forward(self, t):
        tau = t / self.t_final
        u = 1.0 + tau * self.rede(tau)          # u(0) = 1  ->  T(0) = T0
        return self.Ta + (self.T0 - self.Ta) * u


# =============================================================================
# PERDAS
# =============================================================================

def derivada(modelo, t):
    """Devolve T(t) e dT/dt via diferenciacao automatica."""
    t = t.clone().detach().requires_grad_(True)
    T = modelo(t)
    dT_dt = torch.autograd.grad(
        outputs=T, inputs=t,
        grad_outputs=torch.ones_like(T),
        create_graph=True,
    )[0]
    return T, dT_dt


def perda_base(modelo, t, T0, Ta, k):
    """Perda original: fisica + condicao inicial (sem normalizacao)."""
    T, dT_dt = derivada(modelo, t)
    residuo = dT_dt + k * (T - Ta)
    perda_fisica = torch.mean(residuo ** 2)

    t0 = torch.zeros((1, 1), device=t.device)
    perda_inicial = torch.mean((modelo(t0) - T0) ** 2)
    return perda_fisica + perda_inicial, perda_fisica, perda_inicial


def perda_melhorada(modelo, t, T0, Ta, k):
    """Perda fisica com residuo adimensional (condicao inicial ja e rigida)."""
    T, dT_dt = derivada(modelo, t)
    residuo = dT_dt / (k * (T0 - Ta)) + (T - Ta) / (T0 - Ta)
    return torch.mean(residuo ** 2)
