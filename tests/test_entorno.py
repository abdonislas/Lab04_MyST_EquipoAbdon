"""Pruebas minimas del laboratorio: check_env, causalidad, operacion de referencia e identidad contable."""
import warnings

import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.env_checker import check_env

import data as D
import evaluate as E
from env import COSTO, ConfigEntorno, EntornoBTC


@pytest.fixture(scope="module")
def datos():
    df = D.cargar_btc()
    return df, D.calcular_variables(df)


def test_check_env_sin_advertencias(datos):
    df, X = datos
    prep = E.preparar_fold(df, X, 1)
    env = E.crear_entorno(df, prep, "train", ConfigEntorno(), semilla=0)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        check_env(env, warn=True)
    assert [str(a.message) for a in avisos] == []


def test_causalidad_variables(datos):
    """La observacion en i calculada solo con datos hasta i es igual a la calculada con toda la serie."""
    df, X = datos
    for i in [800, 5_000, 20_000, 41_000, len(df) - 30]:
        parcial = D.calcular_variables(df.iloc[: i + 1]).iloc[-1]
        completo = X.iloc[i]
        np.testing.assert_allclose(parcial[D.VARIABLES].to_numpy(float), completo[D.VARIABLES].to_numpy(float),
                                   rtol=1e-9, atol=1e-12)


def test_causalidad_entorno(datos):
    """Cambiar los precios posteriores a t no cambia la observacion del agente en t (con y sin retraso de datos)."""
    df, X = datos
    prep = E.preparar_fold(df, X, 1)
    val = D.tramo(df, 1, "val").index
    k = 2_000                                             # epoca de decision dentro de validacion
    alterado = df.copy()
    alterado.loc[val[k + 1]:, ["open", "high", "low", "close"]] *= 3.0     # el futuro se triplica
    Xa = D.calcular_variables(alterado)
    for retraso in (0, 1):
        cfg = ConfigEntorno(aleatorio=False, retraso_datos=retraso)
        a = EntornoBTC(df.loc[val], prep["obs"].loc[val], prep["sigma"].loc[val], cfg)
        b = EntornoBTC(alterado.loc[val], prep["normalizador"].aplicar(Xa.loc[val, prep["columnas"]]),
                       Xa.loc[val, "sigma_ewma"], cfg)
        for env in (a, b):
            env.reset()
            env.t = k
        assert a.fechas[k] == b.fechas[k] == val[k]
        np.testing.assert_array_equal(a._observacion(), b._observacion())
        env_b_futuro = b.x[k + 1]                         # y el futuro si cambia (la prueba no es trivial)
        assert not np.allclose(a.x[k + 1], env_b_futuro)


def _mercado_sintetico():
    """30 barras con precio 100 y volatilidad fija 1% (sigma * sqrt(24) = 0.04899)."""
    idx = pd.date_range("2024-01-01", periods=30, freq="h")
    df = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0}, index=idx)
    obs = pd.DataFrame({"x": 0.0}, index=idx)
    sigma = pd.Series(0.01, index=idx)
    return df, obs, sigma


def test_operacion_de_referencia_take_profit():
    """Largo decidido en t = 0, entra a 100 en el open de la barra 1.
    Take-profit = 100 * exp(1.5 * 0.01 * sqrt(24)) = 107.6252; la barra 4 tiene high 108 y low 101 (no toca el stop
    de 95.2191), asi que sale por take-profit a 107.6252 con duracion 4 barras (de t = 0 a t = 4).
    P&L sobre 10,000: bruto = 10,000 * 0.076252 = 762.52; costos = 10,000 * 0.00125 * (1 + 1.076252) = 25.95;
    neto = 736.57."""
    df, obs, sigma = _mercado_sintetico()
    df.loc[df.index[4], ["open", "high", "low", "close"]] = [102.0, 108.0, 101.0, 107.0]
    env = EntornoBTC(df, obs, sigma, ConfigEntorno(aleatorio=False))
    env.reset()
    _, _, _, _, info = env.step(1)
    op = env.bitacora[0]
    assert op["razon_salida"] == "take_profit" and info["duracion"] == 4 and env.t == 4
    assert op["precio_salida"] == pytest.approx(107.6252, abs=1e-4)
    assert op["pnl_bruto"] == pytest.approx(762.52, abs=0.01)
    assert op["costos"] == pytest.approx(25.95, abs=0.01)
    assert op["pnl_neto"] == pytest.approx(736.57, abs=0.01)
    assert env.capital == pytest.approx(10_736.57, abs=0.01)


def test_retraso_datos_usa_sigma_retrasado():
    """Con retraso_datos = 1 el stop usa sigma[t - 1]: 100 * exp(-0.02 * sqrt(24)) = 90.6667, no sigma[t] = 1% (95.2191)."""
    df, obs, sigma = _mercado_sintetico()
    sigma.iloc[4] = 0.02                                  # sigma solo cambia en la barra anterior a la decision
    for retraso, esperado in ((0, 100 * np.exp(-0.01 * 24 ** 0.5)), (1, 100 * np.exp(-0.02 * 24 ** 0.5))):
        env = EntornoBTC(df, obs, sigma, ConfigEntorno(aleatorio=False, retraso_datos=retraso))
        assert env.simular_operacion(5, 1)["nivel_stop"] == pytest.approx(esperado, rel=1e-12)
    assert 100 * np.exp(-0.02 * 24 ** 0.5) == pytest.approx(90.6667, abs=1e-4)


def test_operacion_de_referencia_stop_con_hueco_y_ambiguedad():
    """Corto en t = 0 (entra a 100). Stop = 100 * exp(0.04899) = 105.0210.
    a) La barra 3 abre en 106 (hueco por encima del stop): sale al open 106, duracion 3, neto = -6% - 0.2575%.
    b) Si en cambio la barra 3 abre en 100 y su rango toca stop (high 106) y take-profit (low 92), es ambigua:
       con stop_primero sale en el stop; con el supuesto contrario sale en el take-profit 100 * exp(-1.5 * 0.04899) = 92.9150."""
    df, obs, sigma = _mercado_sintetico()
    df.loc[df.index[3], ["open", "high", "low", "close"]] = [106.0, 106.5, 105.5, 106.0]
    env = EntornoBTC(df, obs, sigma, ConfigEntorno(aleatorio=False))
    env.reset()
    _, _, _, _, info = env.step(2)
    op = env.bitacora[0]
    assert op["razon_salida"] == "stop" and op["precio_salida"] == 106.0 and info["duracion"] == 3
    assert op["pnl_neto"] == pytest.approx(10_000 * (-0.06 - COSTO * 2.06), abs=1e-6)

    df.loc[df.index[3], ["open", "high", "low", "close"]] = [100.0, 106.0, 92.0, 100.0]
    for stop_primero, razon, precio in [(True, "stop", 105.0210), (False, "take_profit", 92.9150)]:
        env = EntornoBTC(df, obs, sigma, ConfigEntorno(aleatorio=False, stop_primero=stop_primero))
        env.reset()
        env.step(2)
        op = env.bitacora[0]
        assert op["razon_salida"] == razon and op["ambigua_intrabarra"]
        assert op["precio_salida"] == pytest.approx(precio, abs=1e-4)


def test_operacion_de_referencia_horizonte():
    """Sin tocar barreras, el largo sale al cierre de t + 24 (barra 24), con duracion 24."""
    df, obs, sigma = _mercado_sintetico()
    df.loc[df.index[24], "close"] = 101.0
    env = EntornoBTC(df, obs, sigma, ConfigEntorno(aleatorio=False))
    env.reset()
    _, _, _, _, info = env.step(1)
    op = env.bitacora[0]
    assert op["razon_salida"] == "horizonte" and info["duracion"] == 24 and op["precio_salida"] == 101.0
    assert op["pnl_neto"] == pytest.approx(10_000 * (0.01 - COSTO * 2.01), abs=1e-6)


def test_identidad_contable(datos):
    """Capital final = capital inicial + suma del P&L neto de la bitacora; y neto = bruto - costos en cada operacion."""
    df, X = datos
    prep = E.preparar_fold(df, X, 2)
    for nombre, politica in E.politicas_base(semilla=3).items():
        env = E.correr_politica(E.crear_entorno(df, prep, "val", ConfigEntorno(aleatorio=False)), politica)
        ops = E.bitacora(env)
        assert env.capital == pytest.approx(env.cfg.capital_inicial + ops["pnl_neto"].sum(), rel=1e-10), nombre
        if len(ops):
            np.testing.assert_allclose(ops["pnl_neto"], ops["pnl_bruto"] - ops["costos"], rtol=1e-10, atol=1e-8)
            assert E.capital_horario(env).iloc[-1] == pytest.approx(env.capital, rel=1e-12)
