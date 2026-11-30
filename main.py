"""Punto de entrada unico del Laboratorio 04: agente de RL semi-Markov para BTCUSDT horario.

    python main.py                      # todo: datos, entrenamiento, validacion y prueba (unos 90 min con 2 nucleos)
    python main.py --etapas prueba      # solo una etapa (las anteriores deben existir en artifacts/)

Etapas
  datos         EDA (btcusdt_eda.pdf), analisis de variables por fold (feature_analysis_fold_k.csv), check_env.
  entrenamiento Busqueda de hiperparametros (semilla 0), tres semillas de la configuracion elegida, recompensa por
                paso y ablacion por familia de variables. Cada corrida se guarda y no se repite si ya existe.
  validacion    validation_results_fold_k.csv, training_curves_fold_k.png y la seleccion congelada.
  prueba        Se toca prueba UNA vez con la seleccion congelada: metricas, benchmarks, bitacoras, curvas de capital,
                peores operaciones, drawdown, sensibilidad, ablacion y comparacion de algoritmos.
Todas las semillas estan fijas (entrenamiento 0, 1, 2; politica aleatoria 0 a 4; muestreo de informacion mutua 0).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "code"))
warnings.filterwarnings("ignore", category=FutureWarning)

import pandas as pd                     # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402
from stable_baselines3.common.env_checker import check_env  # noqa: E402

import data as D                        # noqa: E402
import evaluate as E                    # noqa: E402
import plots as P                       # noqa: E402
import train as T                       # noqa: E402
from env import ConfigEntorno           # noqa: E402

ART = RAIZ / "artifacts"
FOLDS = (1, 2, 3, 4)
SEMILLAS_ALEATORIO = range(5)
PRINCIPAL, SEGUNDO = "DQN", "PPO"
ALGOS = {"DQN": DQN, "PPO": PPO}


def log(msg: str) -> None:
    """Imprime un mensaje con la hora."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =============================================================================================== etapa datos
def etapa_datos(df, X) -> None:
    """EDA, analisis de variables, anchos de barreras, check_env y lineas base con costos."""
    log("EDA")
    P.eda_pdf(df, ART / "btcusdt_eda.pdf")
    for f in FOLDS:
        idx = D.tramo(df, f, "train").index
        tabla = D.analisis_variables(df, X, idx, horizonte=D.HORIZONTE_ANALISIS, semilla=0)
        tabla.to_csv(ART / f"feature_analysis_fold_{f}.csv", float_format="%.6g")
        log(f"feature_analysis_fold_{f}.csv ({len(tabla)} variables)")
    E.comparar_barreras(df, X).to_csv(ART / "barreras_fold_1_train.csv", index=False, float_format="%.6g")
    log("barreras_fold_1_train.csv (anchos de stop y take-profit con entradas al azar)")
    prep = E.preparar_fold(df, X, 1)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        check_env(E.crear_entorno(df, prep, "train", ConfigEntorno(), semilla=0), warn=True)
    if avisos:
        raise SystemExit("check_env emitio advertencias: " + "; ".join(str(a.message) for a in avisos))
    log("check_env sin advertencias")
    # lineas base triviales con costos, antes de entrenar: si la aleatoria gana dinero, el simulador tiene un error
    filas = []
    for f in FOLDS:
        bases = correr_bases(df, E.preparar_fold(df, X, f), "val")
        filas += [{"fold": f, "politica": n, **r["metricas"]} for n, r in bases.items()]
    lineas = pd.DataFrame(filas)
    lineas.to_csv(ART / "lineas_base_validacion.csv", index=False, float_format="%.6g")
    aleatorias = lineas[lineas["politica"].str.startswith("aleatorio")]
    if (aleatorias["retorno_total"] > 0).any():
        raise SystemExit("La politica aleatoria gana dinero en validacion: revisar el simulador antes de entrenar.")
    log(f"lineas base: la aleatoria pierde en las {len(aleatorias)} corridas "
        f"(retorno de {aleatorias['retorno_total'].max():.1%} a {aleatorias['retorno_total'].min():.1%})")


# =============================================================================================== etapa entrenamiento
def etapa_entrenamiento(procesos: int) -> None:
    """Busqueda de hiperparametros, semillas 1 y 2, recompensa por paso y ablacion."""
    log("busqueda de hiperparametros (semilla 0)")
    T.ejecutar(T.trabajos_busqueda(FOLDS), procesos)
    elegidas = T.elegidas_por_fold(FOLDS)
    log(f"configuraciones elegidas por validacion: {elegidas}")
    for nombre, trabajos in [("semillas", T.trabajos_semillas(elegidas)),
                             ("recompensa por paso", T.trabajos_recompensa_paso(elegidas)),
                             ("ablacion por familia", T.trabajos_ablacion(elegidas))]:
        log(nombre)
        T.ejecutar(trabajos, procesos)


# =============================================================================================== utilidades de corridas
def metas_fold(fold: int) -> list[dict]:
    """Lee meta.json de todas las corridas del fold y anota configuracion y variante."""
    salida = []
    for p in sorted((T.CARPETA_MODELOS / f"fold{fold}").glob("*/meta.json")):
        m = json.loads(p.read_text())
        m["carpeta"] = p.parent
        m["cfg_id"] = next(c for c, hp in T.GRID[m["algoritmo"]].items() if hp == m["hp"])
        m["variante"] = ("sin_" + m["quitar"][0]) if m["quitar"] else ("recompensa_paso" if m["cfg_extra_id"] else "base")
        salida.append(m)
    return salida


def cargar(meta: dict):
    """Carga el modelo guardado de una corrida."""
    return ALGOS[meta["algoritmo"]].load(meta["carpeta"] / "modelo.zip", device="cpu")


def cfg_eval(meta: dict, **cambios) -> ConfigEntorno:
    """Configuracion del entorno de la corrida para evaluar el año completo (sin ventanas al azar)."""
    return ConfigEntorno(**{**meta["cfg_entorno"], "aleatorio": False, **cambios})


def correr_bases(df, prep, parte: str) -> dict[str, dict]:
    """Politicas de referencia con costos: aleatoria (5 semillas), siempre largo y siempre plano."""
    res = {}
    for s in SEMILLAS_ALEATORIO:
        pol = E.politicas_base(semilla=s)["aleatorio"]
        res[f"aleatorio_s{s}"] = E.evaluar(E.correr_politica(E.crear_entorno(df, prep, parte, ConfigEntorno(aleatorio=False)), pol))
    for nombre in ("siempre_largo", "siempre_plano"):
        pol = E.politicas_base()[nombre]
        res[nombre] = E.evaluar(E.correr_politica(E.crear_entorno(df, prep, parte, ConfigEntorno(aleatorio=False)), pol))
    return res


# =============================================================================================== etapa validacion
def etapa_validacion(df, X) -> dict:
    """Recalcula validacion, escribe tablas y curvas y congela la seleccion."""
    elegidas = T.elegidas_por_fold(FOLDS)
    seleccion = {"criterio": "Sharpe diario anualizado en validacion; configuracion con semilla 0, agente final = "
                             "semilla con mayor Sharpe en validacion del algoritmo principal",
                 "algoritmo_principal": PRINCIPAL, "folds": {}}
    for f in FOLDS:
        metas = metas_fold(f)
        filas, preps = [], {}
        for m in metas:
            # se recalcula la validacion de cada modelo guardado con el mismo codigo de metricas para todos
            q = tuple(m["quitar"])
            preps.setdefault(q, E.preparar_fold(df, X, f, q))
            val = E.evaluar(E.correr_politica(E.crear_entorno(df, preps[q], "val", cfg_eval(m)),
                                              E.politica_modelo(cargar(m))))["metricas"]
            filas.append({"variante": m["variante"], "algoritmo": m["algoritmo"], "config": m["cfg_id"],
                          "lr": m["hp"]["lr"], "lambda_mae": m["hp"]["lambda_mae"], "semilla": m["semilla"],
                          "pasos_totales": m["pasos"], "mejor_punto_pasos": m["mejor_pasos"],
                          "segundos": m["segundos"], **val,
                          "config_elegida": m["cfg_id"] == elegidas[f][m["algoritmo"]] and m["variante"] == "base"})
        tabla = pd.DataFrame(filas)
        base_elegida = tabla[(tabla["variante"] == "base") & tabla["config_elegida"] & (tabla["algoritmo"] == PRINCIPAL)]
        ganador = base_elegida.sort_values(["sharpe", "retorno_total"], ascending=False).iloc[0]
        tabla["agente_final"] = ((tabla["variante"] == "base") & tabla["config_elegida"] &
                                 (tabla["algoritmo"] == PRINCIPAL) & (tabla["semilla"] == ganador["semilla"]))
        prep = E.preparar_fold(df, X, f)
        bases = correr_bases(df, prep, "val")
        filas_b = [{"variante": "referencia", "algoritmo": n, **r["metricas"]} for n, r in bases.items()]
        tabla = pd.concat([tabla, pd.DataFrame(filas_b)], ignore_index=True)
        tabla.sort_values(["variante", "algoritmo", "config", "semilla"], key=lambda c: c.astype(str)).to_csv(
            ART / f"validation_results_fold_{f}.csv", index=False, float_format="%.6g")
        # curvas de entrenamiento de las configuraciones elegidas (los dos algoritmos, tres semillas)
        hist, val = [], []
        for m in metas:
            if m["variante"] == "base" and m["cfg_id"] == elegidas[f][m["algoritmo"]]:
                hist.append(pd.read_csv(m["carpeta"] / "historial.csv"))
                val.append(pd.read_csv(m["carpeta"] / "validacion.csv").assign(algoritmo=m["algoritmo"], semilla=m["semilla"]))
        titulo = ", ".join(f"{a} config {c}: lr {T.GRID[a][c]['lr']:g}, lambda_mae {T.GRID[a][c]['lambda_mae']:g}"
                           for a, c in elegidas[f].items())
        P.curva_entrenamiento(pd.concat(hist), pd.concat(val), ART / f"training_curves_fold_{f}.png", f, f"({titulo})",
                              anotaciones=T.CAMBIOS_ENTRENAMIENTO)
        seleccion["folds"][f] = {"configuraciones": {a: {"id": c, **T.GRID[a][c]} for a, c in elegidas[f].items()},
                                 "agente_final": {"algoritmo": PRINCIPAL, "config": elegidas[f][PRINCIPAL],
                                                  "semilla": int(ganador["semilla"]),
                                                  "sharpe_validacion": float(ganador["sharpe"])}}
        log(f"fold {f}: validation_results y training_curves; agente final {PRINCIPAL} semilla {int(ganador['semilla'])}")
    (ART / "seleccion_congelada.json").write_text(json.dumps(seleccion, indent=1))
    return seleccion


# =============================================================================================== etapa prueba
def resumen_estrategia(nombre: str, fold: int, metr: list[dict], rel_btc: list[dict], rel_spy: list[dict]) -> dict:
    """Media de varias corridas (semillas) y su desviacion estandar en Sharpe y retorno."""
    m = pd.DataFrame(metr).mean(numeric_only=True).to_dict()
    fila = {"fold": fold, "estrategia": nombre, "corridas": len(metr), **m}
    for pref, rel in (("btc", rel_btc), ("spy", rel_spy)):
        if rel:
            r = pd.DataFrame(rel).mean().to_dict()
            fila.update({f"alfa_{pref}": r["alfa"], f"beta_{pref}": r["beta"], f"correlacion_{pref}": r["correlacion"]})
    if len(metr) > 1:
        fila["sharpe_desv_semillas"] = float(pd.DataFrame(metr)["sharpe"].std(ddof=1))
        fila["retorno_total_desv_semillas"] = float(pd.DataFrame(metr)["retorno_total"].std(ddof=1))
    return fila


def etapa_prueba(df, X, spy) -> None:
    """Evalua la seleccion congelada en prueba: metricas, benchmarks, analisis y sensibilidad."""
    sel = json.loads((ART / "seleccion_congelada.json").read_text())
    filas, sens, peores, ablacion, comparacion, drawdowns = [], [], [], [], [], {}
    for f in FOLDS:
        s_f = sel["folds"][str(f)]
        prep = E.preparar_fold(df, X, f)
        t_test = D.tramo(df, f, "test")
        btc_d = E.a_diario(E.benchmark_btc(t_test), 10_000.0)
        spy_d = E.benchmark_spy(spy, t_test.index[0], t_test.index[-1])
        m_btc = E.metricas(btc_d, E.DIAS_CRIPTO)
        m_spy = E.metricas(spy_d, E.DIAS_BOLSA)

        def rel(cap_d):
            """Alfa y beta del capital diario contra BTC y contra SPY."""
            return E.alfa_beta(cap_d, btc_d, E.DIAS_CRIPTO), E.alfa_beta(cap_d, spy_d, E.DIAS_BOLSA)

        metas = [m for m in metas_fold(f) if m["variante"] == "base"]
        corridas = {}
        for algo in (PRINCIPAL, SEGUNDO):
            for m in [m for m in metas if m["algoritmo"] == algo and m["cfg_id"] == s_f["configuraciones"][algo]["id"]]:
                env = E.correr_politica(E.crear_entorno(df, prep, "test", cfg_eval(m)), E.politica_modelo(cargar(m)))
                corridas[(algo, m["semilla"])] = (m, E.evaluar(env), env)
        curvas = {}
        for algo in (PRINCIPAL, SEGUNDO):
            rs = [v for (a, _), v in corridas.items() if a == algo]
            rb, rs_ = zip(*[rel(E.a_diario(r["capital"], 10_000.0)) for _, r, _ in rs])
            filas.append(resumen_estrategia(f"{algo} (media de {len(rs)} semillas)", f, [r["metricas"] for _, r, _ in rs],
                                            list(rb), list(rs_)))
            comparacion += [{"fold": f, "algoritmo": algo, "semilla": m["semilla"], "sharpe_val": m["validacion"]["sharpe"],
                             "sharpe_test": r["metricas"]["sharpe"], "retorno_test": r["metricas"]["retorno_total"],
                             "operaciones_test": r["metricas"]["operaciones"]} for m, r, _ in rs]
            for m, r, _ in rs:
                curvas[f"{algo} semilla {m['semilla']}"] = E.a_diario(r["capital"], 10_000.0)
        # agente final: el algoritmo principal con la semilla elegida en validacion
        sem = s_f["agente_final"]["semilla"]
        m_ag, r_ag, env_ag = corridas[(PRINCIPAL, sem)]
        cap_d = E.a_diario(r_ag["capital"], 10_000.0)
        rb, rs_ = rel(cap_d)
        filas.append(resumen_estrategia(f"agente final ({PRINCIPAL} semilla {sem})", f, [r_ag["metricas"]], [rb], [rs_]))
        filas.append({"fold": f, "estrategia": "buy & hold BTC", "corridas": 1, **m_btc, "alfa_btc": 0.0, "beta_btc": 1.0,
                      "correlacion_btc": 1.0,
                      **{f"{k}_spy": v for k, v in E.alfa_beta(btc_d, spy_d, E.DIAS_BOLSA).items()}})
        filas.append({"fold": f, "estrategia": "buy & hold S&P 500 (SPY)", "corridas": 1, **m_spy, "alfa_spy": 0.0,
                      "beta_spy": 1.0, "correlacion_spy": 1.0})
        bases = correr_bases(df, prep, "test")
        aleat = [v for k, v in bases.items() if k.startswith("aleatorio")]
        ra = [rel(E.a_diario(r["capital"], 10_000.0)) for r in aleat]
        filas.append(resumen_estrategia(f"aleatorio (media de {len(aleat)} semillas)", f, [r["metricas"] for r in aleat],
                                        [a for a, _ in ra], [b for _, b in ra]))
        for nombre in ("siempre_largo", "siempre_plano"):
            r = bases[nombre]
            a, b = rel(E.a_diario(r["capital"], 10_000.0))
            filas.append(resumen_estrategia(nombre.replace("_", " "), f, [r["metricas"]], [a], [b]))
        # artefactos del agente final
        r_ag["bitacora"].drop(columns=["idx_decision"]).to_csv(ART / f"trade_log_fold_{f}.csv", index=False,
                                                                float_format="%.6f")
        curvas_plot = {f"agente final ({PRINCIPAL} s{sem})": cap_d,
                       **{k: v for k, v in curvas.items() if k != f"{PRINCIPAL} semilla {sem}"},
                       "buy & hold BTC": btc_d, "buy & hold S&P 500": spy_d}
        pd.DataFrame(curvas_plot).to_csv(ART / f"capital_diario_test_fold_{f}.csv", float_format="%.4f")
        r_ag["capital"].rename("capital_agente").to_frame().assign(close_btc=t_test["close"]).to_csv(
            ART / f"capital_horario_agente_fold_{f}.csv", float_format="%.4f")
        P.curvas_capital(curvas_plot, ART / f"equity_curves_test_fold_{f}.png",
                         f"Fold {f}: capital en prueba ({t_test.index[0]:%Y-%m-%d} a {t_test.index[-1]:%Y-%m-%d}), con costos")
        ini, fin, dd = E.seccion_drawdown(r_ag["capital"])
        cap_h = r_ag["capital"]
        fondo = (cap_h / cap_h.cummax() - 1).idxmin()
        drawdowns[f] = {"max_drawdown": dd, "pico": str(cap_h.loc[:fondo].idxmax()), "fondo": str(fondo),
                        "btc_en_pico": float(t_test["close"].asof(cap_h.loc[:fondo].idxmax())),
                        "btc_en_fondo": float(t_test["close"].asof(fondo))}
        ops = r_ag["bitacora"]
        ops_dd = ops[(ops["fecha_salida"] >= ini) & (ops["fecha_entrada"] <= fin)]
        P.periodo_drawdown(t_test["close"].loc[ini:fin], r_ag["capital"].loc[ini:fin], ops_dd,
                           ART / f"drawdown_test_fold_{f}.png",
                           f"Fold {f}: periodo del maximo drawdown del agente ({dd:.1%}), precio y operaciones")
        # peores operaciones (estado al decidir)
        if len(ops):
            ops = ops.assign(fold=f, ret_neto=ops["pnl_neto"] / ops["tamano_usd"])
            for _, op in ops.nsmallest(3, "ret_neto").iterrows():
                crudo = X.loc[op["fecha_decision"], prep["columnas"]]
                z = prep["obs"].loc[op["fecha_decision"]]
                peores.append({**op.drop(["idx_decision"]).to_dict(),
                               **{v: crudo[v] for v in prep["columnas"]}, **{f"{v}_z": z[v] for v in prep["columnas"]}})
        # sensibilidad del algoritmo principal (tres semillas): intrabarra, retraso de datos y deslizamiento
        for (algo, s), (m, r, env) in corridas.items():
            if algo != PRINCIPAL:
                continue
            modelo = cargar(m)
            variantes = {"base": r,
                         "take_profit_primero": E.evaluar(E.correr_politica(E.crear_entorno(df, prep, "test", cfg_eval(m, stop_primero=False)), E.politica_modelo(modelo))),
                         "retraso_1_barra": E.evaluar(E.correr_politica(E.crear_entorno(df, prep, "test", cfg_eval(m, retraso_datos=1)), E.politica_modelo(modelo))),
                         "costo_0.175%_por_lado": E.evaluar(E.correr_politica(E.crear_entorno(df, prep, "test", cfg_eval(m, costo=0.00175)), E.politica_modelo(modelo)))}
            for nombre, rv in variantes.items():
                b = rv["bitacora"]
                sens.append({"fold": f, "semilla": f"DQN_s{s}", "agente_final": s == sem, "escenario": nombre,
                             **{k: rv["metricas"][k] for k in ("retorno_total", "sharpe", "max_drawdown", "operaciones", "hit_rate")},
                             "operaciones_ambiguas": int(b["ambigua_intrabarra"].sum()) if len(b) else 0})
        # supuesto intrabarra con muchas operaciones: politicas aleatorias y siempre largo
        for nombre in [f"aleatorio_s{k}" for k in SEMILLAS_ALEATORIO] + ["siempre_largo"]:
            for stop_primero in (True, False):
                # politica nueva en cada corrida: la aleatoria debe repetir exactamente las mismas acciones
                pol = (E.politicas_base(semilla=int(nombre[-1]))["aleatorio"] if nombre.startswith("aleatorio")
                       else E.politicas_base()["siempre_largo"])
                rv = E.evaluar(E.correr_politica(E.crear_entorno(df, prep, "test", ConfigEntorno(
                    aleatorio=False, stop_primero=stop_primero)), pol))
                b = rv["bitacora"]
                sens.append({"fold": f, "semilla": nombre, "agente_final": False,
                             "escenario": "base" if stop_primero else "take_profit_primero",
                             **{k: rv["metricas"][k] for k in ("retorno_total", "sharpe", "max_drawdown", "operaciones", "hit_rate")},
                             "operaciones_ambiguas": int(b["ambigua_intrabarra"].sum()) if len(b) else 0})
        # ablacion y recompensa por paso: en validacion (prueba no se usa para comparar disenos)
        vr = pd.read_csv(ART / f"validation_results_fold_{f}.csv")
        vr = vr[(vr["algoritmo"] == PRINCIPAL) & (vr["config"] == s_f["configuraciones"][PRINCIPAL]["id"])]
        ablacion += [{"fold": f, **r} for r in vr[["variante", "semilla", "sharpe", "retorno_total", "operaciones",
                                                     "max_drawdown"]].to_dict("records")]
        log(f"fold {f}: prueba evaluada")
    resumen = pd.DataFrame(filas)
    # retorno en exceso (anualizado) contra cada benchmark del mismo fold, ademas del alfa de Jensen
    for pref, nombre in (("btc", "buy & hold BTC"), ("spy", "buy & hold S&P 500 (SPY)")):
        bench = resumen[resumen["estrategia"] == nombre].set_index("fold")["retorno_anual"]
        resumen[f"exceso_anual_{pref}"] = resumen["retorno_anual"] - resumen["fold"].map(bench)
    (ART / "drawdown_agente_final.json").write_text(json.dumps(drawdowns, indent=1))
    agregados = []
    for nombre, g in resumen.assign(base=resumen["estrategia"].str.replace(r" \(DQN semilla \d\)", "", regex=True)).groupby("base", sort=False):
        num = g.drop(columns=["fold", "estrategia", "base"]).select_dtypes("number")
        agregados.append({"fold": "media", "estrategia": nombre, **num.mean().to_dict()})
        agregados.append({"fold": "desv_est_folds", "estrategia": nombre, **num.std(ddof=1).to_dict()})
    pd.concat([resumen, pd.DataFrame(agregados)], ignore_index=True).to_csv(ART / "metrics_summary.csv", index=False,
                                                                            float_format="%.6g")
    pd.DataFrame(sens).to_csv(ART / "sensibilidad_test.csv", index=False, float_format="%.6g")
    pd.DataFrame(peores).sort_values("ret_neto").head(3).to_csv(ART / "peores_operaciones_test.csv", index=False,
                                                                 float_format="%.6g")
    ab = pd.DataFrame(ablacion)
    ab.to_csv(ART / "ablacion_validacion.csv", index=False, float_format="%.6g")
    tabla_ab = ab.groupby(["variante", "fold"])["sharpe"].mean().unstack("fold")
    tabla_ab["media"] = tabla_ab.mean(axis=1)
    P.barras(tabla_ab.reset_index().rename(columns={1: "fold 1", 2: "fold 2", 3: "fold 3", 4: "fold 4"}), "variante",
             ["fold 1", "fold 2", "fold 3", "fold 4", "media"], ART / "ablacion_validacion.png",
             f"Ablacion ({PRINCIPAL}): Sharpe en validacion, media de 3 semillas, quitando una familia a la vez",
             "Sharpe en validacion")
    pd.DataFrame(comparacion).to_csv(ART / "comparacion_algoritmos.csv", index=False, float_format="%.6g")
    P.validacion_vs_prueba(pd.DataFrame(comparacion), ART / "validacion_vs_prueba.png")
    clave = {"agente final": "agente final", "DQN (media de 3 semillas)": "DQN 3 semillas",
             "PPO (media de 3 semillas)": "PPO 3 semillas", "buy & hold BTC": "buy & hold BTC",
             "buy & hold S&P 500 (SPY)": "S&P 500", "aleatorio (media de 5 semillas)": "aleatorio"}
    r = resumen.assign(e=resumen["estrategia"].str.replace(r" \(DQN semilla \d\)", "", regex=True).map(clave)).dropna(subset=["e"])
    tabla = r.pivot_table(index="fold", columns="e", values="retorno_total").reset_index()
    tabla["fold"] = tabla["fold"].map(lambda k: f"fold {k} ({D.FOLDS[k]['test'][0][:4]})")
    P.barras(tabla, "fold", [c for c in clave.values() if c in tabla], ART / "resumen_folds_test.png",
             "Retorno total en prueba por fold, con costos de 0.125% por lado", "retorno total",
             {"agente final": "#1f4e79", "DQN 3 semillas": "#7fa7cf", "PPO 3 semillas": "#d08a8a",
              "buy & hold BTC": "#e08a00", "S&P 500": "#6b8e23", "aleatorio": "#9a9a9a"})
    log("metrics_summary.csv, sensibilidad, peores operaciones, ablacion y comparacion de algoritmos")


def metadatos(inicio: float, etapas: list[str]) -> None:
    """Agrega la ejecucion a metadatos_corrida.json con versiones, semillas y configuracion."""
    ruta = ART / "metadatos_corrida.json"
    previo = json.loads(ruta.read_text()) if ruta.exists() else {}
    ahora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    previo.setdefault("ejecuciones", []).append({"fin_utc": ahora, "etapas": etapas,
                                                 "segundos": round(time.time() - inicio)})
    for viejo in ("ultima_ejecucion_utc", "etapas", "segundos"):
        previo.pop(viejo, None)
    previo.update({"versiones": T.versiones(),
                   "semillas_entrenamiento": list(T.SEMILLAS), "semillas_aleatorio": list(SEMILLAS_ALEATORIO),
                   "pasos_por_modelo": T.PASOS, "gamma_por_barra": T.GAMMA, "grid": T.GRID,
                   "entorno_por_defecto": asdict(ConfigEntorno()), "folds": D.FOLDS,
                   "comando": "python main.py"})
    ruta.write_text(json.dumps(previo, indent=1, default=str))


def main() -> None:
    """Corre las etapas pedidas en orden."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapas", default="datos,entrenamiento,validacion,prueba")
    ap.add_argument("--procesos", type=int, default=2, help="entrenamientos en paralelo")
    a = ap.parse_args()
    etapas = a.etapas.split(",")
    inicio = time.time()
    ART.mkdir(exist_ok=True)
    df = D.cargar_btc()
    X = D.calcular_variables(df)
    if "datos" in etapas:
        etapa_datos(df, X)
    if "entrenamiento" in etapas:
        etapa_entrenamiento(a.procesos)
    if "validacion" in etapas:
        etapa_validacion(df, X)
    if "prueba" in etapas:
        etapa_prueba(df, X, D.cargar_spy())
    metadatos(inicio, etapas)
    log(f"listo en {time.time() - inicio:.0f} s")


if __name__ == "__main__":
    main()
