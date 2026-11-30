"""Versiones de las figuras para diapositivas: mas pequenas en pulgadas y con letra grande, para que se lean desde
el fondo del salon. Todas se calculan con archivos de artifacts/ (no se entrena ni se evalua nada aqui)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
ART = RAIZ / "artifacts"
SALIDA = Path(__file__).resolve().parent / "figuras"
AZUL, AZUL_CLARO, ROJO, ROJO_CLARO, NARANJA, VERDE, GRIS = ("#1f4e79", "#7fa7cf", "#8b1a1a", "#d08a8a", "#e08a00",
                                                            "#6b8e23", "#9a9a9a")
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13,
                     "ytick.labelsize": 13, "legend.fontsize": 12, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def guardar(fig, nombre: str) -> None:
    fig.tight_layout()
    fig.savefig(SALIDA / nombre, bbox_inches="tight")
    plt.close(fig)


def resumen_folds() -> None:
    m = pd.read_csv(ART / "metrics_summary.csv")
    m = m[~m["fold"].isin(["media", "desv_est_folds"])].copy()
    m["e"] = m["estrategia"].str.replace(r" \(DQN semilla \d\)", "", regex=True)
    series = [("agente final", "Agente final", AZUL), ("DQN (media de 3 semillas)", "DQN 3 semillas", AZUL_CLARO),
              ("PPO (media de 3 semillas)", "PPO 3 semillas", ROJO_CLARO), ("buy & hold BTC", "BTC", NARANJA),
              ("buy & hold S&P 500 (SPY)", "S&P 500", VERDE), ("aleatorio (media de 5 semillas)", "Aleatorio", GRIS)]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(4)
    ancho = 0.8 / len(series)
    for k, (clave, etiqueta, color) in enumerate(series):
        v = m[m["e"] == clave].sort_values("fold")["retorno_total"].to_numpy() * 100
        ax.bar(x + k * ancho, v, ancho, label=etiqueta, color=color)
    ax.set_xticks(x + ancho * (len(series) - 1) / 2)
    ax.set_xticklabels(["2023", "2024", "2025", "2026 (ene-abr)"])
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("retorno total en prueba (%)")
    ax.legend(ncol=3, loc="upper right", frameon=False)
    ax.set_ylim(-80, 175)
    guardar(fig, "p_resumen_folds.png")


def validacion_contra_prueba() -> None:
    c = pd.read_csv(ART / "comparacion_algoritmos.csv")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for algo, color in (("DQN", AZUL), ("PPO", ROJO)):
        g = c[c["algoritmo"] == algo]
        ax.scatter(g["sharpe_val"], g["sharpe_test"], s=40 + 0.6 * g["operaciones_test"], color=color, alpha=0.75,
                   label=algo)
    lim = [-3, 2.2]
    ax.plot(lim, lim, ls="--", color="gray", lw=1.2, label="prueba = validación")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(0, color="k", lw=0.8)
    r = c[["sharpe_val", "sharpe_test"]].corr().iloc[0, 1]
    ax.set_title(f"24 modelos: correlación {r:.2f}")
    ax.set_xlabel("Sharpe en validación")
    ax.set_ylabel("Sharpe en prueba")
    ax.legend(loc="upper left", frameon=False)
    guardar(fig, "p_validacion_prueba.png")


def ablacion() -> None:
    a = pd.read_csv(ART / "ablacion_validacion.csv")
    g = a.groupby("variante")["sharpe"]
    t = pd.DataFrame({"media": g.mean(), "ee": g.std(ddof=1) / np.sqrt(g.count())})
    orden = ["base", "sin_momentum", "sin_calendario", "sin_tendencia", "sin_volatilidad", "sin_creencia",
             "sin_volumen", "recompensa_paso"]
    t = t.reindex(orden)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    colores = [AZUL if i == "base" else (NARANJA if i == "recompensa_paso" else AZUL_CLARO) for i in t.index]
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["media"], xerr=1.96 * t["ee"], color=colores, capsize=4)
    ax.set_yticks(y)
    ax.set_yticklabels([i.replace("_", " ") for i in t.index])
    ax.axvline(t.loc["base", "media"], color=AZUL, ls="--", lw=1)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Sharpe en validación (media ± 1.96 e.e., n = 12)", fontsize=13)
    guardar(fig, "p_ablacion.png")


def curvas(fold: int) -> None:
    c = pd.read_csv(ART / f"capital_diario_test_fold_{fold}.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for col in c.columns:
        s = c[col].dropna()
        if col.startswith("agente"):
            ax.plot(s.index, s / s.iloc[0], color=AZUL, lw=3, label="Agente final", zorder=4)
        elif col.startswith("DQN"):
            ax.plot(s.index, s / s.iloc[0], color=AZUL_CLARO, lw=1, label="_")
        elif col.startswith("PPO"):
            ax.plot(s.index, s / s.iloc[0], color=ROJO_CLARO, lw=1, label="_")
        elif "BTC" in col:
            ax.plot(s.index, s / s.iloc[0], color=NARANJA, lw=2.2, label="BTC comprar y mantener")
        elif "S&P" in col:
            ax.plot(s.index, s / s.iloc[0], color=VERDE, lw=2.2, label="S&P 500")
    ax.plot([], [], color=AZUL_CLARO, lw=1, label="otras semillas DQN")
    ax.plot([], [], color=ROJO_CLARO, lw=1, label="semillas PPO")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_ylabel("capital (base 1)")
    ax.legend(ncol=2, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    guardar(fig, f"p_curvas_fold_{fold}.png")


def drawdown() -> None:
    dd = json.loads((ART / "drawdown_agente_final.json").read_text())
    fold, v = min(dd.items(), key=lambda kv: kv[1]["max_drawdown"])
    h = pd.read_csv(ART / f"capital_horario_agente_fold_{fold}.csv", index_col=0, parse_dates=True)
    ops = pd.read_csv(ART / f"trade_log_fold_{fold}.csv", parse_dates=["fecha_entrada", "fecha_salida"])
    ini, fin = pd.Timestamp(v["pico"]) - pd.Timedelta(days=3), pd.Timestamp(v["fondo"]) + pd.Timedelta(days=3)
    h = h.loc[ini:fin]
    ops = ops[(ops["fecha_salida"] >= ini) & (ops["fecha_entrada"] <= fin)]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    a1.plot(h.index, h["close_btc"] / 1000, color="k", lw=1)
    for _, o in ops.iterrows():
        color = "tab:green" if o["lado"] == "largo" else "tab:red"
        a1.axvspan(o["fecha_entrada"], o["fecha_salida"], color=color, alpha=0.18, lw=0)
    a1.set_ylabel("BTC (miles USDT)")
    a1.set_title(f"Fold {fold}: {len(ops)} operaciones en el periodo (verde: largo), drawdown {100 * v['max_drawdown']:.1f}%")
    a2.plot(h.index, h["capital_agente"] / h["capital_agente"].iloc[0], color=AZUL, lw=2)
    a2.set_ylabel("capital (base 1)")
    fig.autofmt_xdate()
    guardar(fig, "p_drawdown.png")


def curva_entrenamiento(fold: int = 3) -> None:
    carpeta = ART / "modelos" / f"fold{fold}"
    sel = json.loads((ART / "seleccion_congelada.json").read_text())["folds"][str(fold)]["configuraciones"]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    estilos = {0: "-", 1: "--", 2: ":"}
    for algo, color in (("DQN", AZUL), ("PPO", ROJO)):
        for s in (0, 1, 2):
            v = pd.read_csv(carpeta / f"{algo}_{sel[algo]['id']}_s{s}" / "validacion.csv")
            ax.plot(v["pasos"] / 1000, v["sharpe_val"], color=color, ls=estilos[s], lw=1.8, marker="o", ms=4,
                    label=f"{algo} s{s}")
            mejor = v.loc[v["sharpe_val"].idxmax()]
            ax.scatter(mejor["pasos"] / 1000, mejor["sharpe_val"], s=160, facecolors="none", edgecolors=color, lw=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("miles de decisiones de entrenamiento")
    ax.set_ylabel("Sharpe en validación")
    ax.set_title(f"Fold {fold}: puntos de control (círculo: el que se conserva)")
    ax.legend(ncol=1, fontsize=12, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    guardar(fig, "p_entrenamiento.png")


def sensibilidad() -> None:
    s = pd.read_csv(ART / "sensibilidad_test.csv")
    d = s[s["semilla"].astype(str).str.startswith("DQN")]
    nombres = {"base": "base", "take_profit_primero": "TP primero", "retraso_1_barra": "1 barra de retraso",
               "costo_0.175%_por_lado": "costo 0.175%"}
    g = d.groupby("escenario")["sharpe"].agg(["mean", "std", "count"]).reindex(list(nombres))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar([nombres[i] for i in g.index], g["mean"], yerr=1.96 * g["std"] / np.sqrt(g["count"]),
           color=[AZUL, AZUL_CLARO, AZUL_CLARO, AZUL_CLARO], capsize=5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Sharpe medio en prueba")
    ax.set_title("12 modelos DQN, IC de 95%")
    plt.setp(ax.get_xticklabels(), rotation=12)
    guardar(fig, "p_sensibilidad.png")


def main() -> None:
    SALIDA.mkdir(exist_ok=True)
    resumen_folds()
    validacion_contra_prueba()
    ablacion()
    curvas(1)
    curvas(2)
    drawdown()
    curva_entrenamiento()
    sensibilidad()
    print("figuras de la presentacion en", SALIDA)


if __name__ == "__main__":
    main()
