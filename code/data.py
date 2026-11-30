"""Carga de BTCUSDT, variables causales por familia, folds walk-forward y normalizacion por fold.

Regla de causalidad: toda variable en la fila t usa solo barras con indice <= t (la barra t ya cerro).
La decision que se toma con la fila t se ejecuta en la apertura de la barra t + 1 (ver env.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RUTA_BTC = RAIZ / "data" / "Binance_BTCUSDT_1h.csv"
RUTA_SPY = RAIZ / "data" / "spy_diario.csv"

# Protocolo walk-forward del enunciado (ventana expansiva). Fechas inclusivas.
FOLDS = {
    1: {"train": ("2017-08-01", "2021-12-31"), "val": ("2022-01-01", "2022-12-31"), "test": ("2023-01-01", "2023-12-31")},
    2: {"train": ("2017-08-01", "2022-12-31"), "val": ("2023-01-01", "2023-12-31"), "test": ("2024-01-01", "2024-12-31")},
    3: {"train": ("2017-08-01", "2023-12-31"), "val": ("2024-01-01", "2024-12-31"), "test": ("2025-01-01", "2025-12-31")},
    4: {"train": ("2017-08-01", "2024-12-31"), "val": ("2025-01-01", "2025-12-31"), "test": ("2026-01-01", "2026-04-30")},
}

# Familias de variables del estado de informacion (y de creencia). La ablacion quita una familia a la vez.
FAMILIAS = {
    "momentum": ["r_1", "r_6", "r_24", "r_168"],
    "volatilidad": ["vol_24", "vol_168", "ratio_vol", "parkinson_24", "rango_1"],
    "tendencia": ["dist_sma_168", "dist_sma_720", "dd_720"],
    "volumen": ["z_volumen_168"],
    "calendario": ["hora_sin", "hora_cos", "dia_sin", "dia_cos"],
    "creencia": ["t_mu_168", "sigma_ewma"],
}
VARIABLES = [v for vs in FAMILIAS.values() for v in vs]
HORIZONTE_ANALISIS = 24     # horizonte del objetivo usado SOLO para el analisis de variables (no entra al estado)


def cargar_btc(ruta: Path | str = RUTA_BTC) -> pd.DataFrame:
    """Lee el CSV de CryptoDataDownload y regresa OHLCV horario ordenado, sin duplicados.

    Limpieza (documentada en el reporte):
      * La columna Unix viene en milisegundos y, en un tramo, en microsegundos: se normaliza a milisegundos.
      * Hay marcas repetidas (filas identicas): se conserva la primera.
      * Una marca no cae en hora exacta (2018-02-09 09:28): se lleva al inicio de su hora.
      * Los huecos (horas sin registro) NO se rellenan: no hay precio observado y no se permite usar fuentes externas.
        La columna `horas_desde_anterior` los deja explicitos.
    """
    crudo = pd.read_csv(ruta, skiprows=1)
    unix = crudo["Unix"].where(crudo["Unix"] < 10**14, crudo["Unix"] // 1000)
    columnas = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volumen_usdt": "Volume USDT"}
    df = pd.DataFrame({k: crudo[v].to_numpy(dtype=float) for k, v in columnas.items()},
                      index=pd.DatetimeIndex(pd.to_datetime(unix.to_numpy(), unit="ms")).floor("h"))
    df.index.name = "fecha"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df["horas_desde_anterior"] = df.index.to_series().diff().dt.total_seconds().div(3600).fillna(1.0)
    return df


def resumen_limpieza(ruta: Path | str = RUTA_BTC) -> dict:
    """Cifras de la limpieza para el reporte."""
    crudo = pd.read_csv(ruta, skiprows=1)
    df = cargar_btc(ruta)
    esperadas = pd.date_range(df.index[0], df.index[-1], freq="h")
    huecos = df["horas_desde_anterior"]
    return {"filas_archivo": len(crudo), "filas_limpias": len(df), "duplicadas_eliminadas": len(crudo) - len(df),
            "horas_esperadas": len(esperadas), "horas_faltantes": len(esperadas) - len(df),
            "huecos_mayores_a_1h": int((huecos > 1).sum()), "hueco_maximo_h": float(huecos.max()),
            "inicio": str(df.index[0]), "fin": str(df.index[-1])}


def _rsum(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).sum()


def calcular_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Variables causales: cada una en la fila t usa solo filas <= t. Las ventanas cuentan barras, no horas de reloj."""
    c, h, l = np.log(df["close"]), np.log(df["high"]), np.log(df["low"])
    r1 = c.diff()
    x = pd.DataFrame(index=df.index)
    # momentum: retornos logaritmicos acumulados
    x["r_1"] = r1
    x["r_6"] = _rsum(r1, 6)
    x["r_24"] = _rsum(r1, 24)
    x["r_168"] = _rsum(r1, 168)
    # volatilidad realizada y de rango
    x["vol_24"] = r1.rolling(24, min_periods=24).std()
    x["vol_168"] = r1.rolling(168, min_periods=168).std()
    x["ratio_vol"] = np.log(x["vol_24"] / x["vol_168"])
    x["parkinson_24"] = np.sqrt(((h - l) ** 2).rolling(24, min_periods=24).mean() / (4 * np.log(2)))
    x["rango_1"] = h - l
    # tendencia: distancia a medias moviles y caida desde el maximo de 30 dias
    x["dist_sma_168"] = c - np.log(df["close"].rolling(168, min_periods=168).mean())
    x["dist_sma_720"] = c - np.log(df["close"].rolling(720, min_periods=720).mean())
    x["dd_720"] = c - np.log(df["close"].rolling(720, min_periods=720).max())
    # volumen: z de log volumen contra su ultima semana
    lv = np.log(df["volumen_usdt"].clip(lower=1.0))
    x["z_volumen_168"] = (lv - lv.rolling(168, min_periods=168).mean()) / lv.rolling(168, min_periods=168).std()
    # calendario (hora UTC y dia de la semana)
    hora, dia = df.index.hour.to_numpy(), df.index.dayofweek.to_numpy()
    x["hora_sin"], x["hora_cos"] = np.sin(2 * np.pi * hora / 24), np.cos(2 * np.pi * hora / 24)
    x["dia_sin"], x["dia_cos"] = np.sin(2 * np.pi * dia / 7), np.cos(2 * np.pi * dia / 7)
    # creencia: deriva estimada con su incertidumbre (t de la media de 168 h) y volatilidad EWMA (lambda = 0.97)
    mu = r1.rolling(168, min_periods=168).mean()
    se = r1.rolling(168, min_periods=168).std() / np.sqrt(168)
    x["t_mu_168"] = mu / se
    x["sigma_ewma"] = np.sqrt((r1 ** 2).ewm(alpha=0.03, adjust=False, min_periods=168).mean())
    return x[VARIABLES]


def objetivo_analisis(df: pd.DataFrame, horizonte: int = HORIZONTE_ANALISIS) -> pd.Series:
    """Retorno log de t a t + horizonte. Mira al futuro: solo se usa para el analisis de variables en entrenamiento."""
    c = np.log(df["close"])
    return (c.shift(-horizonte) - c).rename(f"r_fut_{horizonte}")


def tramo(df: pd.DataFrame, fold: int, parte: str) -> pd.DataFrame:
    """Filas del fold y parte (train, val o test)."""
    a, b = FOLDS[fold][parte]
    return df.loc[a: f"{b} 23:59:59"]


@dataclass
class Normalizador:
    """Robusto: (x - mediana) / (IQR / 1.349), recortado a [-5, 5]. Se ajusta SOLO con entrenamiento del fold."""
    mediana: pd.Series
    escala: pd.Series
    recorte: float = 5.0

    @classmethod
    def ajustar(cls, x_train: pd.DataFrame) -> "Normalizador":
        """Mediana y escala robusta (IQR / 1.349) con datos de entrenamiento."""
        q1, q2, q3 = x_train.quantile(0.25), x_train.quantile(0.5), x_train.quantile(0.75)
        escala = ((q3 - q1) / 1.349).replace(0, 1.0)
        return cls(mediana=q2, escala=escala)

    def aplicar(self, x: pd.DataFrame) -> pd.DataFrame:
        """Normaliza y recorta en mas o menos el recorte."""
        z = (x[self.mediana.index] - self.mediana) / self.escala
        return z.clip(-self.recorte, self.recorte)

    def a_dict(self) -> dict:
        """Mediana y escala como diccionario serializable."""
        return {"mediana": self.mediana.to_dict(), "escala": self.escala.to_dict(), "recorte": self.recorte}


def cargar_spy(ruta: Path | str = RUTA_SPY) -> pd.Series:
    """Cierres diarios ajustados de SPY (benchmark del S&P 500)."""
    s = pd.read_csv(ruta, index_col=0, parse_dates=True).iloc[:, 0]
    s.index = pd.to_datetime(s.index)
    return s.astype(float)


# ---------------------------------------------------------------------------------------------------------------
# Analisis exploratorio (solo con datos de entrenamiento)
# ---------------------------------------------------------------------------------------------------------------
def regimenes(close: pd.Series, umbral: float = 0.35) -> pd.DataFrame:
    """Divide la serie diaria en tramos alcistas y bajistas con un zigzag: un tramo termina cuando el precio se aleja
    `umbral` (en log) del extremo del tramo en sentido contrario. Regresa cada tramo con su caracterizacion."""
    d = np.log(close.resample("D").last().dropna())
    v = d.to_numpy()
    puntos, tendencia, i_max, i_min = [0], 0, 0, 0
    for i in range(1, len(v)):
        if tendencia >= 0 and v[i] >= v[i_max]:
            i_max = i
        if tendencia <= 0 and v[i] <= v[i_min]:
            i_min = i
        if tendencia >= 0 and v[i_max] - v[i] > umbral:          # cae umbral desde el maximo: termina un alza
            if i_max > 0:
                puntos.append(i_max)
            tendencia, i_min = -1, i
        elif tendencia <= 0 and v[i] - v[i_min] > umbral:        # sube umbral desde el minimo: termina una baja
            if i_min > 0:
                puntos.append(i_min)
            tendencia, i_max = 1, i
    puntos = [d.index[k] for k in sorted(set(puntos + [len(v) - 1]))]
    filas = []
    r = d.diff()
    for a, b in zip(puntos[:-1], puntos[1:]):
        tramo_d = d.loc[a:b]
        cap = np.exp(tramo_d - tramo_d.iloc[0])
        filas.append({"inicio": a.date(), "fin": b.date(), "dias": (b - a).days,
                      "tipo": "alcista" if tramo_d.iloc[-1] > tramo_d.iloc[0] else "bajista",
                      "retorno_total": float(np.exp(tramo_d.iloc[-1] - tramo_d.iloc[0]) - 1),
                      "vol_anual": float(r.loc[a:b].iloc[1:].std() * np.sqrt(365)),
                      "max_drawdown": float((cap / cap.cummax() - 1).min())})
    return pd.DataFrame(filas)


def pruebas_estacionariedad(s: pd.Series, max_n: int = 20000) -> dict:
    """ADF (H0: raiz unitaria) y KPSS (H0: estacionaria). Para series largas se usan las ultimas max_n observaciones."""
    import warnings
    from statsmodels.tsa.stattools import adfuller, kpss
    v = s.dropna().to_numpy()[-max_n:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_adf = adfuller(v, autolag="AIC")[1]
        p_kpss = kpss(v, regression="c", nlags="auto")[1]
    return {"p_adf": float(p_adf), "p_kpss": float(p_kpss)}


def analisis_variables(df: pd.DataFrame, X: pd.DataFrame, idx: pd.Index, horizonte: int = HORIZONTE_ANALISIS,
                       semilla: int = 0) -> pd.DataFrame:
    """Relacion de cada variable con el objetivo (retorno futuro a `horizonte` barras) y con su magnitud, mas
    estacionariedad y autocorrelacion. Todo con las filas `idx` (entrenamiento del fold)."""
    from scipy.stats import spearmanr
    from sklearn.feature_selection import mutual_info_regression
    from statsmodels.tsa.stattools import acf
    # el objetivo se calcula solo con precios del entrenamiento: las ultimas `horizonte` filas no tienen objetivo
    # (si se calculara con toda la serie, usarian precios de validacion)
    y = objetivo_analisis(df.loc[idx], horizonte)
    d = pd.concat([X.loc[idx], y], axis=1).dropna()
    muestra = d.sample(min(len(d), 10000), random_state=semilla)
    mi = mutual_info_regression(muestra[X.columns], muestra[y.name], random_state=semilla, n_neighbors=5)
    mi_abs = mutual_info_regression(muestra[X.columns], muestra[y.name].abs(), random_state=semilla, n_neighbors=5)
    familia = {v: f for f, vs in FAMILIAS.items() for v in vs}
    filas = []
    for k, v in enumerate(X.columns):
        est = pruebas_estacionariedad(d[v])
        filas.append({"variable": v, "familia": familia[v],
                      "pearson": d[v].corr(d[y.name]), "spearman": spearmanr(d[v], d[y.name]).statistic,
                      "spearman_abs_ret": spearmanr(d[v], d[y.name].abs()).statistic,
                      "info_mutua": mi[k], "info_mutua_abs_ret": mi_abs[k],
                      "acf_1": acf(d[v], nlags=1, fft=True)[1], "acf_24": acf(d[v], nlags=24, fft=True)[24],
                      **est, "n": len(d)})
    return pd.DataFrame(filas).sort_values("info_mutua", ascending=False).reset_index(drop=True)
