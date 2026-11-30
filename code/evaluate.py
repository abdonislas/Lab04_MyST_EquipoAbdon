"""Metricas, benchmarks, bitacoras y evaluacion de politicas sobre un tramo completo."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

import data as D
from env import COSTO, ConfigEntorno, EntornoBTC

DIAS_CRIPTO, DIAS_BOLSA = 365, 252


# ------------------------------------------------------------------------------------------- entornos por fold
def preparar_fold(df: pd.DataFrame, X: pd.DataFrame, fold: int, quitar: tuple[str, ...] = ()) -> dict:
    """Normalizador del fold (ajustado solo con entrenamiento) y observaciones normalizadas de todo el fold.
    `quitar`: familias que se excluyen del estado (ablacion)."""
    columnas = [v for f, vs in D.FAMILIAS.items() if f not in quitar for v in vs]
    idx_train = D.tramo(df, fold, "train").index
    norm = D.Normalizador.ajustar(X.loc[idx_train, columnas].dropna())
    return {"fold": fold, "columnas": columnas, "normalizador": norm, "obs": norm.aplicar(X[columnas]),
            "sigma": X["sigma_ewma"]}


def crear_entorno(df: pd.DataFrame, prep: dict, parte: str, cfg: ConfigEntorno, semilla: int | None = None) -> EntornoBTC:
    """Entorno del fold y parte con observaciones normalizadas del fold."""
    t = D.tramo(df, prep["fold"], parte)
    return EntornoBTC(t, prep["obs"].loc[t.index], prep["sigma"].loc[t.index], cfg, semilla=semilla)


def correr_politica(entorno: EntornoBTC, politica: Callable[[np.ndarray], int]) -> EntornoBTC:
    """Recorre el tramo completo de principio a fin (entorno con aleatorio=False) y regresa el entorno ya corrido."""
    obs, _ = entorno.reset()
    fin = False
    while not fin:
        obs, _, term, trunc, _ = entorno.step(politica(obs))
        fin = term or trunc
    return entorno


def politica_modelo(modelo) -> Callable[[np.ndarray], int]:
    """Politica deterministica de un modelo de SB3."""
    return lambda obs: int(modelo.predict(obs, deterministic=True)[0])


def politicas_base(semilla: int = 0, permitir_corto: bool = True) -> dict[str, Callable]:
    """Politicas de referencia: aleatoria, siempre largo y siempre plano."""
    rng = np.random.default_rng(semilla)
    n = 3 if permitir_corto else 2
    return {"aleatorio": lambda obs: int(rng.integers(n)), "siempre_largo": lambda obs: 1,
            "siempre_plano": lambda obs: 0}


# ------------------------------------------------------------------------------------------- resultados
def capital_horario(entorno: EntornoBTC) -> pd.Series:
    """Capital marcado a mercado por barra, sin fechas repetidas."""
    s = pd.Series([v for _, v in entorno.capital_por_barra], index=[f for f, _ in entorno.capital_por_barra])
    return s[~s.index.duplicated(keep="last")].sort_index()


def a_diario(s: pd.Series, inicial: float | None = None) -> pd.Series:
    """Capital al cierre de cada dia (UTC). Con `inicial` se agrega el capital de partida el dia anterior, para que el
    primer dia tambien cuente en los retornos diarios."""
    d = s.resample("D").last().dropna()
    if inicial is not None:
        d = pd.concat([pd.Series([inicial], index=[d.index[0] - pd.Timedelta(days=1)]), d])
    return d


def bitacora(entorno: EntornoBTC) -> pd.DataFrame:
    """Bitacora de operaciones del entorno como DataFrame."""
    cols = ["fecha_entrada", "fecha_salida", "lado", "razon_salida", "precio_entrada", "precio_salida", "tamano_usd",
            "pnl_bruto", "costos", "pnl_neto", "duracion_h", "ambigua_intrabarra", "capital_despues", "idx_decision",
            "fecha_decision"]
    return pd.DataFrame(entorno.bitacora, columns=cols)


def benchmark_btc(df_tramo: pd.DataFrame, capital: float = 10_000.0) -> pd.Series:
    """Comprar en el open de la primera barra y vender en el cierre de la ultima, con 0.125% en cada lado."""
    entrada = df_tramo["open"].iloc[0]
    s = capital * (1 - COSTO) * df_tramo["close"] / entrada
    s.iloc[-1] *= 1 - COSTO
    return s


def benchmark_spy(spy: pd.Series, inicio, fin, capital: float = 10_000.0) -> pd.Series:
    """Indexar al S&P 500 (SPY ajustado por dividendos), diario: se compra al ultimo cierre anterior al tramo (con
    costo) y se vende al ultimo cierre del tramo (con costo). El primer valor es el capital antes de comprar."""
    previo = spy.loc[: pd.Timestamp(inicio) - pd.Timedelta(seconds=1)].iloc[-1:]
    s = pd.concat([previo, spy.loc[pd.Timestamp(inicio): pd.Timestamp(fin)]])
    v = capital * (1 - COSTO) * s / s.iloc[0]
    v.iloc[0] = capital
    v.iloc[-1] *= 1 - COSTO
    return v


def metricas(capital_diario: pd.Series, dias_anio: int = DIAS_CRIPTO, ops: pd.DataFrame | None = None) -> dict:
    """Metricas sobre el capital diario. Sharpe y Sortino con tasa libre de riesgo cero."""
    r = capital_diario.pct_change().dropna()
    anios = len(r) / dias_anio
    total = capital_diario.iloc[-1] / capital_diario.iloc[0] - 1
    anual = (1 + total) ** (1 / anios) - 1 if anios > 0 and total > -1 else np.nan
    vol = r.std(ddof=1) * np.sqrt(dias_anio)
    abajo = np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(dias_anio)
    dd = (capital_diario / capital_diario.cummax() - 1).min()
    m = {"retorno_total": total, "retorno_anual": anual, "vol_anual": vol,
         "sharpe": r.mean() / r.std(ddof=1) * np.sqrt(dias_anio) if r.std() > 0 else 0.0,
         "sortino": r.mean() * dias_anio / abajo if abajo > 0 else 0.0,
         "max_drawdown": dd, "calmar": anual / abs(dd) if dd < 0 else np.nan}
    if ops is not None:
        cap_medio = capital_diario.mean()
        m.update({"operaciones": len(ops), "hit_rate": float((ops["pnl_neto"] > 0).mean()) if len(ops) else np.nan,
                  "duracion_media_h": float(ops["duracion_h"].mean()) if len(ops) else np.nan,
                  "rotacion_anual": float(2 * ops["tamano_usd"].sum() / cap_medio / anios) if anios > 0 else np.nan,
                  "costos_sobre_capital": float(ops["costos"].sum() / capital_diario.iloc[0])})
    return m


def evaluar(entorno: EntornoBTC) -> dict:
    """Capital, bitacora y metricas diarias de una corrida."""
    cap = capital_horario(entorno)
    ops = bitacora(entorno)
    return {"capital": cap, "bitacora": ops,
            "metricas": metricas(a_diario(cap, entorno.cfg.capital_inicial), DIAS_CRIPTO, ops)}


def alfa_beta(agente_diario: pd.Series, bench_diario: pd.Series, dias_anio: int) -> dict:
    """Alfa de Jensen anualizado, beta y correlacion de los retornos diarios del agente contra un benchmark.
    El capital del agente se toma en las fechas del benchmark (para SPY, solo dias habiles)."""
    a = agente_diario.reindex(bench_diario.index, method="ffill")
    ra, rb = a.pct_change().dropna(), bench_diario.pct_change().dropna()
    ra, rb = ra.align(rb, join="inner")
    beta = float(np.cov(ra, rb, ddof=1)[0, 1] / rb.var(ddof=1)) if rb.var() > 0 else np.nan
    alfa = float((ra.mean() - beta * rb.mean()) * dias_anio)
    corr = float(ra.corr(rb)) if ra.std() > 0 else 0.0
    return {"alfa": alfa, "beta": beta, "correlacion": corr}


def seccion_drawdown(capital: pd.Series, margen: pd.Timedelta = pd.Timedelta(days=3)) -> tuple:
    """Inicio (maximo previo) y fin (minimo) del peor drawdown del capital horario, con un margen a cada lado."""
    dd = capital / capital.cummax() - 1
    fondo = dd.idxmin()
    pico = capital.loc[:fondo].idxmax()
    return pico - margen, fondo + margen, float(dd.min())


def comparar_barreras(df: pd.DataFrame, X: pd.DataFrame, fold: int = 1, n: int = 4_000, semilla: int = 0,
                      anchos=((0.25, 0.375), (0.5, 0.75), (1.0, 1.0), (1.0, 1.5), (1.0, 2.0), (1.5, 1.5), (2.0, 2.0))) -> pd.DataFrame:
    """Mismas n entradas al azar (fecha y lado) en el entrenamiento del fold con distintos anchos de stop y
    take-profit: frecuencia de cada razon de salida, ambiguedad intrabarra, duracion y retorno neto."""
    prep = preparar_fold(df, X, fold)
    env = crear_entorno(df, prep, "train", ConfigEntorno(aleatorio=False))
    rng = np.random.default_rng(semilla)
    ts, lados = rng.integers(0, env.n - 30, n), rng.choice([1, -1], n)
    filas = []
    for k_sl, k_tp in anchos:
        env.cfg = ConfigEntorno(k_stop=k_sl, k_take=k_tp, aleatorio=False)
        ops = pd.DataFrame([env.simular_operacion(int(t), int(l)) for t, l in zip(ts, lados)])
        razon = ops["razon"].value_counts(normalize=True)
        filas.append({"k_stop": k_sl, "k_take": k_tp, **{f"salida_{r}": razon.get(r, 0.0) for r in
                                                          ("horizonte", "stop", "take_profit")},
                      "ambiguas": ops["ambigua"].mean(), "duracion_media": ops["duracion"].mean(),
                      "neto_medio": ops["ret_neto"].mean(), "neto_mediano": ops["ret_neto"].median(),
                      "neto_p5": ops["ret_neto"].quantile(0.05)})
    return pd.DataFrame(filas)
