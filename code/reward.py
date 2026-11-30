"""Funciones de contribucion C(S_t, x_t, W_{t+1}) para el entorno semi-Markov.

Ambas se pagan en la transicion que cierra la operacion (una sola recompensa por decision), pero miden cosas
distintas:
  * "terminal": log(1 + retorno neto de la operacion) - lambda_mae * MAE. Se paga al cierre.
  * "paso": suma descontada, barra por barra, del cambio en el log del capital marcado a mercado mientras la posicion
    esta abierta (costo de entrada en la primera barra y de salida en la ultima), menos la misma penalizacion.
En las dos, los costos de 0.125% por lado estan dentro del retorno neto.
MAE (maxima excursion adversa) = peor perdida no realizada durante la operacion, con base en los cierres de cada
barra. Penaliza las operaciones que pasan por perdidas grandes aunque terminen bien (el log retorno solo no las ve).
"""
from __future__ import annotations

import numpy as np

COSTO = 0.00125


def mae(op: dict) -> float:
    """Maxima excursion adversa como fraccion del nocional (>= 0)."""
    return float(max(0.0, -np.min(op["trayectoria"]))) if len(op["trayectoria"]) else 0.0


def terminal(op: dict) -> float:
    """Log del retorno neto de la operacion."""
    return float(np.log1p(op["ret_neto"]))


def por_paso(op: dict, gamma_barra: float, costo: float = COSTO) -> float:
    """Suma descontada de los cambios en log del capital marcado a mercado, barra por barra."""
    tray = np.asarray(op["trayectoria"], dtype=float)
    valores = 1.0 + tray[:-1] - costo                       # capital marcado a mercado al cierre de cada barra
    valores = np.append(valores, 1.0 + op["ret_neto"])      # la ultima barra cierra al precio de salida y paga salida
    log_v = np.log(np.maximum(valores, 1e-9))
    incrementos = np.diff(np.concatenate([[0.0], log_v]))
    descuentos = gamma_barra ** np.arange(len(incrementos))
    return float(np.sum(descuentos * incrementos))


def contribucion(op: dict, cfg) -> float:
    """Contribucion de la operacion: terminal o por paso, menos lambda por MAE."""
    base = terminal(op) if cfg.recompensa == "terminal" else por_paso(op, cfg.gamma_barra, getattr(cfg, "costo", COSTO))
    return base - getattr(cfg, "lambda_mae", 0.0) * mae(op)
