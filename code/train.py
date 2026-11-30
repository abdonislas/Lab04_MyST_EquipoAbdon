"""Entrenamiento con Stable-Baselines3 por fold, configuracion y semilla, con descuento semi-Markov.

En un proceso semi-Markov cada transicion dura tau barras (1 al esperar, de 1 a H al operar). La ecuacion de Bellman
correcta descuenta el siguiente estado con gamma ** tau:
    Q(s, a) = E[ C + gamma ** tau * max_a' Q(s', a') ]
SB3 descuenta siempre con gamma fijo. Aqui se corrige en los dos algoritmos:
  * DQN: BufferSemiMarkov guarda tau de cada transicion (info["duracion"]) y entrega discounts = gamma ** tau, que el
    DQN de SB3 ya usa en su objetivo (es el mismo campo que usa el replay de n pasos).
  * PPO: RolloutSemiMarkov guarda tau (lo escribe un callback antes de cada add) y calcula GAE con gamma ** tau.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium
import numpy as np
import pandas as pd
import stable_baselines3 as sb3
import torch as th
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.buffers import ReplayBuffer, RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.type_aliases import ReplayBufferSamples

import evaluate as E
from env import ConfigEntorno

GAMMA = 0.999          # por barra: una operacion de 24 h se descuenta 0.976; un ano de esperas, a casi cero
PASOS = 100_000        # decisiones de entrenamiento por modelo
APRENDIZAJE_DQN = 2_000          # learning_starts: DQN solo llena el buffer antes de este paso
FIN_EXPLORACION_DQN = 30_000     # exploration_fraction 0.3 x PASOS: epsilon llega a 0.05 aqui
ROLLOUT_PPO = 2_048              # n_steps: primera actualizacion de PPO
CAMBIOS_ENTRENAMIENTO = [(APRENDIZAJE_DQN, "empieza el aprendizaje\n(DQN 2,000; PPO 2,048)"),
                         (FIN_EXPLORACION_DQN, "DQN: fin de la exploracion\n(epsilon = 0.05)")]


class BufferSemiMarkov(ReplayBuffer):
    """Replay buffer que guarda la duracion real de cada transicion y descuenta con gamma ** tau."""

    def __init__(self, *args, gamma: float = GAMMA, **kwargs):
        super().__init__(*args, **kwargs)
        self.gamma = gamma
        self.duraciones = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        """Guarda la duracion tau de cada transicion junto con la transicion."""
        self.duraciones[self.pos] = np.array([info.get("duracion", 1) for info in infos], dtype=np.float32)
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        m = super()._get_samples(batch_inds, env)
        # super() elige un entorno al azar por muestra; con n_envs = 1 siempre es el 0
        tau = self.duraciones[batch_inds, 0].reshape(-1, 1)
        return ReplayBufferSamples(m.observations, m.actions, m.next_observations, m.dones, m.rewards,
                                   self.to_torch(self.gamma ** tau))


class RolloutSemiMarkov(RolloutBuffer):
    """Rollout buffer con GAE descontado por gamma ** tau en cada paso."""

    def reset(self):
        """Reinicia el buffer y sus duraciones."""
        super().reset()
        self.duraciones = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def compute_returns_and_advantage(self, last_values, dones):
        """GAE con descuento gamma ** tau por transicion."""
        last_values = last_values.clone().cpu().numpy().flatten()
        ultimo = 0.0
        for paso in reversed(range(self.buffer_size)):
            if paso == self.buffer_size - 1:
                no_terminal, siguiente = 1.0 - dones.astype(np.float32), last_values
            else:
                no_terminal, siguiente = 1.0 - self.episode_starts[paso + 1], self.values[paso + 1]
            g = self.gamma ** self.duraciones[paso]
            delta = self.rewards[paso] + g * siguiente * no_terminal - self.values[paso]
            ultimo = delta + g * self.gae_lambda * no_terminal * ultimo
            self.advantages[paso] = ultimo
        self.returns = self.advantages + self.values


class Registro(BaseCallback):
    """Guarda la recompensa de cada episodio; en PPO escribe la duracion de cada transicion en el rollout buffer; y
    cada `cada` pasos evalua la politica en validacion y conserva el mejor punto (parada temprana por validacion)."""

    def __init__(self, evaluar_val=None, cada: int = 10_000, carpeta: Path | None = None):
        super().__init__()
        self.historial: list[dict] = []
        self.validacion: list[dict] = []
        self.evaluar_val, self.cada, self.carpeta = evaluar_val, cada, carpeta
        self.mejor = -np.inf

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        rb = getattr(self.model, "rollout_buffer", None)
        if isinstance(rb, RolloutSemiMarkov):       # on_step corre justo antes de rollout_buffer.add
            tau = [info.get("duracion", 1) for info in infos]
            rb.duraciones[rb.pos] = tau
            # Si el episodio se trunca, SB3 suma gamma * V(s') a la recompensa despues de este callback y antes de
            # add(); con un solo entorno, fijar aqui gamma = GAMMA ** tau hace que ese bootstrap tambien sea
            # semi-Markov. PPO no usa self.gamma en ningun otro lado (el buffer guarda su propia copia).
            self.model.gamma = GAMMA ** tau[0]
        for info in infos:
            if "episode" in info:
                self.historial.append({"pasos": self.num_timesteps, "recompensa_episodio": info["episode"]["r"],
                                       "decisiones_episodio": info["episode"]["l"]})
        if self.evaluar_val is not None and self.num_timesteps % self.cada == 0:
            m = self.evaluar_val(self.model)
            self.validacion.append({"pasos": self.num_timesteps, "sharpe_val": m["sharpe"],
                                    "retorno_val": m["retorno_total"], "operaciones_val": m["operaciones"]})
            if m["sharpe"] > self.mejor:
                self.mejor = m["sharpe"]
                gamma_paso, self.model.gamma = self.model.gamma, GAMMA   # no serializar el gamma ** tau transitorio
                self.model.save(self.carpeta / "modelo.zip")
                self.model.gamma = gamma_paso
        return True


def versiones() -> dict:
    """Versiones de las librerias usadas."""
    return {"python": platform.python_version(), "stable_baselines3": sb3.__version__,
            "gymnasium": gymnasium.__version__, "torch": th.__version__, "numpy": np.__version__,
            "pandas": pd.__version__}


def crear_modelo(algoritmo: str, entorno, hp: dict, semilla: int):
    """DQN o PPO con la red, el descuento y los hiperparametros del proyecto."""
    red = dict(net_arch=[64, 64])
    if algoritmo == "DQN":
        return DQN("MlpPolicy", entorno, learning_rate=hp["lr"], gamma=GAMMA, buffer_size=50_000,
                   learning_starts=APRENDIZAJE_DQN, batch_size=128, train_freq=4, target_update_interval=2_000,
                   exploration_fraction=FIN_EXPLORACION_DQN / PASOS, exploration_final_eps=0.05, policy_kwargs=red,
                   replay_buffer_class=BufferSemiMarkov, replay_buffer_kwargs={"gamma": GAMMA},
                   seed=semilla, verbose=0, device="cpu")
    if algoritmo == "PPO":
        return PPO("MlpPolicy", entorno, learning_rate=hp["lr"], gamma=GAMMA, n_steps=ROLLOUT_PPO, batch_size=256,
                   n_epochs=10, gae_lambda=0.95, ent_coef=0.01, policy_kwargs=red,
                   rollout_buffer_class=RolloutSemiMarkov, seed=semilla, verbose=0, device="cpu")
    raise ValueError(algoritmo)


def entrenar(df, X, fold: int, algoritmo: str, hp: dict, semilla: int, carpeta: Path, pasos: int = PASOS,
             quitar: tuple[str, ...] = (), cfg_extra: dict | None = None) -> dict:
    """Entrena un modelo, lo evalua en validacion (nunca en prueba) y guarda modelo, historial y metadatos."""
    th.set_num_threads(1)
    carpeta.mkdir(parents=True, exist_ok=True)
    cfg = ConfigEntorno(lambda_mae=hp.get("lambda_mae", 0.0), **(cfg_extra or {}))
    prep = E.preparar_fold(df, X, fold, quitar)
    entorno = Monitor(E.crear_entorno(df, prep, "train", cfg, semilla=semilla))
    modelo = crear_modelo(algoritmo, entorno, hp, semilla)
    cfg_eval = ConfigEntorno(**{**asdict(cfg), "aleatorio": False})

    def evaluar_val(m):
        """Metricas del modelo en el año de validacion."""
        return E.evaluar(E.correr_politica(E.crear_entorno(df, prep, "val", cfg_eval), E.politica_modelo(m)))["metricas"]

    reg = Registro(evaluar_val, cada=pasos // 10, carpeta=carpeta)
    t0 = time.time()
    modelo.learn(total_timesteps=pasos, callback=reg)
    modelo.gamma = GAMMA
    segundos = time.time() - t0
    curva_val = pd.DataFrame(reg.validacion)
    curva_val.to_csv(carpeta / "validacion.csv", index=False)
    mejor_pasos = int(curva_val.loc[curva_val["sharpe_val"].idxmax(), "pasos"])
    modelo = type(modelo).load(carpeta / "modelo.zip", device="cpu")      # el mejor punto en validacion
    val = E.evaluar(E.correr_politica(E.crear_entorno(df, prep, "val", cfg_eval), E.politica_modelo(modelo)))
    hist = pd.DataFrame(reg.historial).assign(algoritmo=algoritmo, semilla=semilla)
    hist.to_csv(carpeta / "historial.csv", index=False)
    meta = {"fold": fold, "algoritmo": algoritmo, "hp": hp, "semilla": semilla, "pasos": pasos, "quitar": list(quitar),
            "cfg_extra_id": "-".join(f"{k}={v}" for k, v in sorted((cfg_extra or {}).items())),
            "cfg_entorno": asdict(cfg), "gamma": GAMMA, "segundos": round(segundos, 1), "mejor_pasos": mejor_pasos, "versiones": versiones(),
            "columnas_estado": prep["columnas"], "normalizador": prep["normalizador"].a_dict(),
            "validacion": {k: (None if pd.isna(v) else float(v)) for k, v in val["metricas"].items()}}
    (carpeta / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return meta


# ------------------------------------------------------------------------------------------- busqueda y corridas
GRID = {
    "DQN": {"a": {"lr": 1e-4, "lambda_mae": 0.0}, "b": {"lr": 1e-4, "lambda_mae": 0.5},
            "c": {"lr": 5e-4, "lambda_mae": 0.0}, "d": {"lr": 5e-4, "lambda_mae": 0.5}},
    "PPO": {"a": {"lr": 1e-4, "lambda_mae": 0.0}, "b": {"lr": 1e-4, "lambda_mae": 0.5},
            "c": {"lr": 3e-4, "lambda_mae": 0.0}, "d": {"lr": 3e-4, "lambda_mae": 0.5}},
}
SEMILLAS = (0, 1, 2)
CARPETA_MODELOS = Path(__file__).resolve().parents[1] / "artifacts" / "modelos"
_DATOS: dict = {}


def _datos():
    if not _DATOS:
        import data as D
        df = D.cargar_btc()
        _DATOS.update(df=df, X=D.calcular_variables(df))
    return _DATOS["df"], _DATOS["X"]


def carpeta_corrida(fold: int, algoritmo: str, cfg_id: str, semilla: int, etiqueta: str = "") -> Path:
    """Carpeta de una corrida dentro de artifacts/modelos."""
    return CARPETA_MODELOS / f"fold{fold}" / f"{algoritmo}_{cfg_id}{etiqueta}_s{semilla}"


def _trabajo(t: dict) -> dict:
    """Una corrida; si ya existe su meta.json, solo lo lee (las corridas se pueden reanudar)."""
    meta = t["carpeta"] / "meta.json"
    if meta.exists():
        return json.loads(meta.read_text())
    df, X = _datos()
    return entrenar(df, X, t["fold"], t["algoritmo"], t["hp"], t["semilla"], t["carpeta"], t.get("pasos", PASOS),
                    tuple(t.get("quitar", ())), t.get("cfg_extra"))


def ejecutar(trabajos: list[dict], procesos: int = 2) -> list[dict]:
    """Corre los entrenamientos pendientes, en paralelo si se pide, y regresa todos los meta.json."""
    pendientes = [t for t in trabajos if not (t["carpeta"] / "meta.json").exists()]
    if pendientes:
        print(f"  {len(pendientes)} entrenamientos pendientes de {len(trabajos)}")
    if procesos > 1 and len(pendientes) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(procesos) as pool:
            pool.map(_trabajo, pendientes, chunksize=1)
    else:
        for t in pendientes:
            _trabajo(t)
    return [_trabajo(t) for t in trabajos]


def trabajos_busqueda(folds=(1, 2, 3, 4)) -> list[dict]:
    """Paso 1: todas las configuraciones con la semilla 0."""
    return [{"fold": f, "algoritmo": a, "cfg_id": c, "hp": hp, "semilla": 0, "carpeta": carpeta_corrida(f, a, c, 0)}
            for f in folds for a, cfgs in GRID.items() for c, hp in cfgs.items()]


def seleccion(fold: int, metas: list[dict]) -> dict[str, str]:
    """Criterio: por algoritmo, la configuracion con mayor Sharpe en validacion (semilla 0); empate: mayor retorno."""
    elegidas = {}
    for a in GRID:
        filas = [(m["validacion"]["sharpe"], m["validacion"]["retorno_total"], c)
                 for c in GRID[a] for m in metas
                 if m["fold"] == fold and m["algoritmo"] == a and m["hp"] == GRID[a][c] and m["semilla"] == 0
                 and not m["quitar"] and not m["cfg_extra_id"]]
        elegidas[a] = max(filas)[2]
    return elegidas


def trabajos_semillas(elegidas: dict[int, dict[str, str]]) -> list[dict]:
    """Paso 2: la configuracion elegida de cada algoritmo con las tres semillas."""
    return [{"fold": f, "algoritmo": a, "cfg_id": c, "hp": GRID[a][c], "semilla": s, "carpeta": carpeta_corrida(f, a, c, s)}
            for f, por_algo in elegidas.items() for a, c in por_algo.items() for s in SEMILLAS]


def elegidas_por_fold(folds=(1, 2, 3, 4)) -> dict[int, dict[str, str]]:
    """Configuracion elegida por algoritmo y fold con la busqueda ya entrenada."""
    metas = ejecutar(trabajos_busqueda(folds), procesos=1)       # ya existen: solo se leen
    return {f: seleccion(f, metas) for f in folds}


def trabajos_ablacion(elegidas: dict[int, dict[str, str]], algoritmo: str = "DQN") -> list[dict]:
    """Quitar una familia de variables a la vez (algoritmo principal, configuracion elegida, tres semillas)."""
    import data as D
    return [{"fold": f, "algoritmo": algoritmo, "cfg_id": c, "hp": GRID[algoritmo][c], "semilla": s,
             "quitar": (fam,), "carpeta": carpeta_corrida(f, algoritmo, c, s, f"_sin_{fam}")}
            for f, por_algo in elegidas.items() for c in [por_algo[algoritmo]] for fam in D.FAMILIAS for s in SEMILLAS]


def trabajos_recompensa_paso(elegidas: dict[int, dict[str, str]], algoritmo: str = "DQN") -> list[dict]:
    """Misma configuracion con contribucion por paso (mark-to-market) en lugar de terminal."""
    return [{"fold": f, "algoritmo": algoritmo, "cfg_id": c, "hp": GRID[algoritmo][c], "semilla": s,
             "cfg_extra": {"recompensa": "paso"}, "carpeta": carpeta_corrida(f, algoritmo, c, s, "_paso")}
            for f, por_algo in elegidas.items() for c in [por_algo[algoritmo]] for s in SEMILLAS]
