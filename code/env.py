"""Entorno Gymnasium semi-Markov para operar BTCUSDT horario.

Epocas de decision: el agente decide SOLO cuando esta fuera del mercado, al cierre de la barra t.
  accion 0 = esperar una barra; 1 = abrir largo; 2 = abrir corto (solo si permitir_corto).
Una posicion abre en la apertura de la barra t + 1 y el gestor la cierra con el primero de estos eventos:
  1. stop-loss tocado por la trayectoria de la barra (precio high / low),
  2. take-profit tocado por la trayectoria de la barra,
  3. horizonte: cierre de la barra t + H,
  4. cierre forzado: se acaban los datos del tramo (fin del episodio de evaluacion).
Por eso un paso del agente dura un numero variable de barras (tau): esperar dura 1; operar dura de 1 a H. El tiempo
real de cada transicion se entrega en info["duracion"] para descontar con gamma ** tau (ver train.py).

Supuestos de ejecucion (los mismos para todos los folds):
  * Llenado de entrada en el open de t + 1, sin deslizamiento ni impacto; costo 0.125% del nocional por lado.
  * Stop y take-profit se llenan exactamente en su nivel; si la barra abre mas alla del nivel (hueco), al open.
  * Si en una misma barra el rango toca stop y take-profit, no se sabe cual fue primero: con stop_primero=True
    (conservador, por defecto) gana el stop.
  * Tamano: todo el capital, sin apalancamiento.
"""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from reward import contribucion

COSTO = 0.00125
ESPERAR, LARGO, CORTO = 0, 1, 2


@dataclass
class ConfigEntorno:
    horizonte: int = 24             # H, barras maximas en posicion
    k_stop: float = 1.0             # stop a k_stop * sigma * sqrt(H) del precio de entrada (en log)
    k_take: float = 1.5             # take-profit a k_take * sigma * sqrt(H)
    permitir_corto: bool = True
    stop_primero: bool = True       # resolucion de la ambiguedad dentro de la barra
    retraso_datos: int = 0          # barras de retraso de la fuente de datos (prueba de sensibilidad)
    largo_episodio: int = 720       # barras por episodio de entrenamiento (30 dias)
    aleatorio: bool = True          # True: episodios con inicio al azar (entrenamiento); False: todo el tramo de corrido
    recompensa: str = "terminal"    # "terminal" o "paso" (ver reward.py)
    lambda_mae: float = 0.0         # penalizacion por la maxima excursion adversa (reward.py)
    escala_recompensa: float = 100.0
    gamma_barra: float = 0.999      # solo para la recompensa por paso (descuento dentro de la posicion)
    capital_inicial: float = 10_000.0
    costo: float = COSTO            # por lado; solo se cambia en la prueba de sensibilidad a deslizamiento


class EntornoBTC(gym.Env):
    """Estado S_t = (R_t, I_t, B_t).
    R_t (fisico): posicion (siempre 0 en una epoca de decision), capital, caida del capital desde su maximo, resultado
        de la ultima operacion y barras desde la ultima operacion. Precio de entrada y tiempo en posicion existen
        mientras la posicion esta abierta, pero el agente no decide en esos instantes.
    I_t (informacion): variables de mercado normalizadas de la barra t - retraso.
    B_t (creencia): deriva estimada con su incertidumbre (t_mu_168) y volatilidad EWMA, dentro de las variables.
    """

    metadata = {"render_modes": []}

    def __init__(self, df: pd.DataFrame, obs: pd.DataFrame, sigma: pd.Series, cfg: ConfigEntorno | None = None,
                 semilla: int | None = None):
        super().__init__()
        self.cfg = cfg or ConfigEntorno()
        validos = obs.notna().all(axis=1) & sigma.notna()
        primera = int(np.argmax(validos.to_numpy()))
        self.fechas = df.index[primera:]
        self.o, self.h, self.l, self.c = (df[k].to_numpy(dtype=float)[primera:] for k in ("open", "high", "low", "close"))
        self.x = obs.to_numpy(dtype=np.float32)[primera:]
        self.sigma = sigma.to_numpy(dtype=float)[primera:]
        self.n = len(self.c)
        self.nombres_obs = list(obs.columns) + ["dd_capital", "ultimo_resultado", "log_barras_sin_operar"]
        n_obs = self.x.shape[1] + 3
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(3 if self.cfg.permitir_corto else 2)
        self._rng = np.random.default_rng(semilla)
        self.bitacora: list[dict] = []
        self.capital_por_barra: list[tuple] = []

    # ------------------------------------------------------------------ estado
    def _observacion(self) -> np.ndarray:
        fila = max(self.t - self.cfg.retraso_datos, 0)
        dd = np.log(self.capital / self.capital_max)
        fisico = np.array([np.clip(dd * 10, -10, 0), np.clip(self.ultimo * 50, -10, 10),
                           np.log1p(self.sin_operar) / 3.0], dtype=np.float32)
        return np.concatenate([self.x[fila], fisico]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        inicio_min = self.cfg.retraso_datos
        if self.cfg.aleatorio:
            ultimo_inicio = self.n - self.cfg.largo_episodio - self.cfg.horizonte - 2
            self.t = int(self._rng.integers(inicio_min, max(ultimo_inicio, inicio_min + 1)))
            self.fin = min(self.t + self.cfg.largo_episodio, self.n - 2)
        else:
            self.t, self.fin = inicio_min, self.n - 2
        self.capital = self.capital_max = self.cfg.capital_inicial
        self.ultimo, self.sin_operar = 0.0, 0
        self.bitacora, self.capital_por_barra = [], [(self.fechas[self.t], self.capital)]
        return self._observacion(), {}

    # ------------------------------------------------------------------ transicion
    def simular_operacion(self, t: int, lado: int) -> dict:
        """Abre en el open de t + 1 y avanza barra por barra hasta el primer evento de cierre.
        Funcion pura de los datos (no cambia el estado): la usan step() y las pruebas."""
        cfg, e = self.cfg, t + 1
        entrada = self.o[e]
        d = cfg.horizonte ** 0.5 * self.sigma[max(t - cfg.retraso_datos, 0)]   # sigma conocida al decidir
        sl = entrada * np.exp(-lado * cfg.k_stop * d)
        tp = entrada * np.exp(lado * cfg.k_take * d)
        ultima = min(t + cfg.horizonte, self.n - 1)
        ambigua = False
        salida, razon, j = None, None, e
        for j in range(e, ultima + 1):
            o, hi, lo = self.o[j], self.h[j], self.l[j]
            if j > e:                                   # hueco en la apertura: se llena al open
                if (lado > 0 and o <= sl) or (lado < 0 and o >= sl):
                    salida, razon = o, "stop"
                    break
                if (lado > 0 and o >= tp) or (lado < 0 and o <= tp):
                    salida, razon = o, "take_profit"
                    break
            toca_sl = lo <= sl if lado > 0 else hi >= sl
            toca_tp = hi >= tp if lado > 0 else lo <= tp
            if toca_sl and toca_tp:
                ambigua = True
                salida, razon = (sl, "stop") if cfg.stop_primero else (tp, "take_profit")
                break
            if toca_sl:
                salida, razon = sl, "stop"
                break
            if toca_tp:
                salida, razon = tp, "take_profit"
                break
        if salida is None:
            j = ultima
            salida = self.c[j]
            razon = "horizonte" if ultima == t + cfg.horizonte else "cierre"
        cociente = salida / entrada
        bruto = lado * (cociente - 1.0)
        costos = cfg.costo * (1.0 + cociente)
        trayectoria = self.c[e: j + 1] / entrada
        return {"t": t, "entrada_idx": e, "salida_idx": j, "lado": lado, "precio_entrada": entrada,
                "precio_salida": salida, "razon": razon, "ambigua": ambigua, "duracion": j - t,
                "ret_bruto": bruto, "ret_costos": costos, "ret_neto": bruto - costos,
                "trayectoria": lado * (trayectoria - 1.0), "nivel_stop": sl, "nivel_take": tp}

    def step(self, accion):
        accion = int(accion)
        if accion == ESPERAR:
            self.t += 1
            self.sin_operar += 1
            recompensa, duracion = 0.0, 1
            self.capital_por_barra.append((self.fechas[self.t], self.capital))
        else:
            lado = 1 if accion == LARGO else -1
            op = self.simular_operacion(self.t, lado)
            antes = self.capital
            self.capital *= 1.0 + op["ret_neto"]
            self.capital_max = max(self.capital_max, self.capital)
            self.ultimo, self.sin_operar = op["ret_neto"], 0
            self._registrar(op, antes)
            for k in range(op["entrada_idx"], op["salida_idx"] + 1):   # capital marcado a mercado (para graficas)
                if k < op["salida_idx"]:
                    marca = antes * (1 + lado * (self.c[k] / op["precio_entrada"] - 1) - self.cfg.costo)
                else:
                    marca = self.capital
                self.capital_por_barra.append((self.fechas[k], marca))
            recompensa = contribucion(op, self.cfg) * self.cfg.escala_recompensa
            duracion = op["duracion"]
            self.t = op["salida_idx"]
        terminado = self.capital <= 0                 # quiebra: estado terminal
        truncado = self.t >= self.fin and not terminado  # fin de la ventana: limite de tiempo, no estado terminal
        info = {"duracion": duracion, "capital": self.capital}
        return self._observacion(), float(recompensa), bool(terminado), bool(truncado), info

    def _registrar(self, op: dict, antes: float) -> None:
        ent, sal = op["entrada_idx"], op["salida_idx"]
        self.bitacora.append({
            "fecha_entrada": self.fechas[ent], "fecha_salida": self.fechas[sal],
            "lado": "largo" if op["lado"] > 0 else "corto", "razon_salida": op["razon"],
            "precio_entrada": op["precio_entrada"], "precio_salida": op["precio_salida"],
            "tamano_usd": antes, "pnl_bruto": antes * op["ret_bruto"], "costos": antes * op["ret_costos"],
            "pnl_neto": antes * op["ret_neto"], "duracion_h": op["duracion"], "ambigua_intrabarra": op["ambigua"],
            "capital_despues": self.capital, "idx_decision": op["t"], "fecha_decision": self.fechas[op["t"]],
        })
