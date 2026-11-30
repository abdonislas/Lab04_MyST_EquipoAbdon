"""Graficas del laboratorio. Todas con titulo, ejes etiquetados y leyenda."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

import data as D

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.titlesize": 12,
                     "axes.labelsize": 10, "legend.fontsize": 9})
COLORES = {"agente": "#1f4e79", "btc": "#e08a00", "spy": "#6b8e23", "dqn": "#1f4e79", "ppo": "#8b1a1a"}


def _pagina_texto(pdf: PdfPages, titulo: str, lineas: list[str]) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.92, titulo, fontsize=16, weight="bold")
    for k, l in enumerate(lineas):
        fig.text(0.06, 0.86 - k * 0.035, l, fontsize=10, family="monospace" if l.startswith("  ") else None)
    pdf.savefig(fig)
    plt.close(fig)


def _tabla(ax, df: pd.DataFrame, titulo: str) -> None:
    ax.axis("off")
    ax.set_title(titulo, loc="left")
    t = ax.table(cellText=df.values, colLabels=list(df.columns), loc="upper left", cellLoc="right")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.25)


def _anotar_sin_choques(ax, puntos: list[tuple[float, float, str, str]], fontsize: float = 8) -> None:
    """Etiqueta cada punto (x, y, texto, color) probando desplazamientos hasta no chocar con otras etiquetas, con
    los puntos, con la leyenda ni con los bordes del eje. Usa flecha fina solo si el desplazamiento es grande.
    Llamar despues de fijar limites y layout."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    marco = ax.get_window_extent(rend)
    radio = 4 * fig.dpi / 72
    marcas = [ax.transData.transform((x, y)) for x, y, _, _ in puntos]
    ocupado = []
    if ax.get_legend() is not None:
        ocupado.append(ax.get_legend().get_window_extent(rend))
    candidatos = [(dx * r, dy * r) for r in (5, 10, 16, 24, 34)
                  for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1), (1.4, 0), (-1.4, 0), (0, 1.4), (0, -1.4))]

    def choque(caja, propia) -> float:
        area = sum(max(0, min(caja.x1, o.x1) - max(caja.x0, o.x0)) * max(0, min(caja.y1, o.y1) - max(caja.y0, o.y0))
                   for o in ocupado)
        area += sum(1e4 for k, (mx, my) in enumerate(marcas) if k != propia
                    and caja.x0 - radio < mx < caja.x1 + radio and caja.y0 - radio < my < caja.y1 + radio)
        fuera = max(0, marco.x0 - caja.x0) + max(0, caja.x1 - marco.x1) + max(0, marco.y0 - caja.y0) + max(0, caja.y1 - marco.y1)
        return area + 1e5 * fuera

    for k, (x, y, texto, color) in enumerate(puntos):
        mejor = None
        for dx, dy in candidatos:
            flecha = dict(arrowstyle="-", lw=0.5, color=color) if np.hypot(dx, dy) > 14 else None
            a = ax.annotate(texto, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, color=color,
                            ha="left" if dx > 0 else "right" if dx < 0 else "center",
                            va="bottom" if dy > 0 else "top" if dy < 0 else "center", arrowprops=flecha)
            caja = a.get_window_extent(rend)
            costo = choque(caja, k)
            if mejor is None or costo < mejor[0]:
                if mejor is not None:
                    mejor[1].remove()
                mejor = (costo, a, caja)
            else:
                a.remove()
            if costo == 0:
                break
        ocupado.append(mejor[2])


def eda_pdf(df: pd.DataFrame, ruta: Path) -> dict:
    """btcusdt_eda.pdf: regimenes, distribuciones, autocorrelacion, estacionariedad y calidad de datos.
    Usa solo datos de entrenamiento (el entrenamiento mas largo, 2017-08 a 2024-12, contiene a los demas)."""
    from statsmodels.graphics.tsaplots import plot_acf
    from statsmodels.stats.diagnostic import acorr_ljungbox

    resultados = {}
    train4 = D.tramo(df, 4, "train")
    reg = D.regimenes(train4["close"], umbral=0.5)
    resultados["regimenes"] = reg
    limpieza = D.resumen_limpieza()
    with PdfPages(ruta) as pdf:
        _pagina_texto(pdf, "BTCUSDT 1h: analisis exploratorio de los datos de entrenamiento", [
            "Datos: Binance BTCUSDT horario (archivo de Canvas). Solo se usan los tramos de entrenamiento de cada fold.",
            f"Filas en el archivo: {limpieza['filas_archivo']:,}; filas tras limpieza: {limpieza['filas_limpias']:,} "
            f"({limpieza['duplicadas_eliminadas']} marcas duplicadas eliminadas).",
            f"Horas faltantes entre {limpieza['inicio']} y {limpieza['fin']}: {limpieza['horas_faltantes']:,} "
            f"en {limpieza['huecos_mayores_a_1h']} huecos; el mayor dura {limpieza['hueco_maximo_h']:.0f} h.",
            "Los huecos no se rellenan (no hay precio observado y no se permiten fuentes externas).",
            "",
            "Contenido:",
            "  1. Regimenes de mercado (zigzag de 50% en log sobre cierres diarios)",
            "  2. Distribucion de retornos horarios por fold de entrenamiento",
            "  3. Autocorrelacion de retornos y de su magnitud (fold 1)",
            "  4. Pruebas de estacionariedad (ADF y KPSS) por fold",
            "  5. Volatilidad a lo largo del tiempo y calidad de datos",
            "  6. Eleccion del horizonte: tamano del movimiento contra el costo",
        ])
        # 1. regimenes
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8.5), gridspec_kw={"height_ratios": [1.3, 1]})
        d = train4["close"].resample("D").last().dropna()
        a1.semilogy(d.index, d.values, color="k", lw=1, label="cierre diario")
        for _, r in reg.iterrows():
            a1.axvspan(pd.Timestamp(r["inicio"]), pd.Timestamp(r["fin"]),
                       color="tab:green" if r["tipo"] == "alcista" else "tab:red", alpha=0.12)
        a1.set_title("Regimenes en entrenamiento (verde alcista, rojo bajista)")
        a1.set_ylabel("precio USDT (escala log)")
        a1.set_xlabel("fecha")
        a1.legend(loc="upper left")
        t = reg.assign(retorno_total=lambda x: (x["retorno_total"] * 100).round(0).astype(int).astype(str) + "%",
                       vol_anual=lambda x: (x["vol_anual"] * 100).round(0).astype(int).astype(str) + "%",
                       max_drawdown=lambda x: (x["max_drawdown"] * 100).round(0).astype(int).astype(str) + "%")
        _tabla(a2, t, "Caracterizacion de cada regimen")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # 2. distribuciones
        fig, ejes = plt.subplots(2, 2, figsize=(11, 8.5))
        stats = []
        for k, ax in zip(D.FOLDS, ejes.ravel()):
            tr = D.tramo(df, k, "train")
            r = np.log(tr["close"]).diff().dropna()
            ax.hist(r, bins=200, density=True, color=COLORES["agente"], alpha=0.7, label="retornos 1h")
            g = np.linspace(-0.05, 0.05, 400)
            ax.plot(g, np.exp(-0.5 * ((g - r.mean()) / r.std()) ** 2) / (r.std() * np.sqrt(2 * np.pi)), "r",
                    label="normal con la misma varianza")
            ax.set_xlim(-0.05, 0.05)
            ax.set_yscale("log")
            ax.set_ylim(1e-2, None)
            ax.set_title(f"Fold {k} (entrenamiento hasta {D.FOLDS[k]['train'][1][:4]})")
            ax.set_xlabel("retorno log horario")
            ax.set_ylabel("densidad (log)")
            ax.legend()
            stats.append({"fold": k, "n": len(r), "media": r.mean(), "desv": r.std(), "asimetria": r.skew(),
                          "curtosis_exceso": r.kurt(), "p1": r.quantile(0.01), "p99": r.quantile(0.99)})
        fig.suptitle("Colas pesadas: la normal subestima mucho los movimientos extremos")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        resultados["distribucion"] = pd.DataFrame(stats)
        # 3. autocorrelacion (fold 1, el mas corto: las decisiones de diseno se tomaron con el)
        tr1 = D.tramo(df, 1, "train")
        r1 = np.log(tr1["close"]).diff().dropna()
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8.5))
        plot_acf(r1, lags=72, ax=a1, alpha=0.05, zero=False, title="ACF de retornos 1h (fold 1)")
        plot_acf(r1.abs(), lags=168, ax=a2, alpha=0.05, zero=False, title="ACF de |retornos| 1h (fold 1)")
        a1.set_ylim(-0.08, 0.08)
        a2.set_ylim(-0.05, 0.4)
        for a in (a1, a2):
            a.set_xlabel("rezago (horas)")
            a.set_ylabel("autocorrelacion")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        lb = {f"r_lag{k}": acorr_ljungbox(r1, lags=[k])["lb_pvalue"].iloc[0] for k in (1, 24, 168)}
        lb.update({f"abs_lag{k}": acorr_ljungbox(r1.abs(), lags=[k])["lb_pvalue"].iloc[0] for k in (1, 24, 168)})
        from statsmodels.tsa.stattools import acf
        resultados["acf_fold1"] = {"acf_r": acf(r1, nlags=168, fft=True), "acf_abs": acf(r1.abs(), nlags=168, fft=True),
                                   "ljung_box": lb}
        # 4. estacionariedad por fold
        filas = []
        for k in D.FOLDS:
            tr = D.tramo(df, k, "train")
            lp = np.log(tr["close"])
            for nombre, s in (("log precio", lp), ("retorno 1h", lp.diff()), ("|retorno 1h|", lp.diff().abs())):
                filas.append({"fold": k, "serie": nombre, **D.pruebas_estacionariedad(s)})
        est = pd.DataFrame(filas)
        resultados["estacionariedad"] = est
        fig, ax = plt.subplots(figsize=(11, 8.5))
        _tabla(ax, est.assign(p_adf=est["p_adf"].map("{:.3f}".format), p_kpss=est["p_kpss"].map("{:.3f}".format)),
               "ADF (H0: raiz unitaria) y KPSS (H0: estacionaria), ultimas 20,000 horas de cada entrenamiento.\n"
               "KPSS reporta 0.010 / 0.100 en los limites de su tabla.")
        pdf.savefig(fig)
        plt.close(fig)
        # 5. volatilidad y huecos
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8.5))
        r_all = np.log(train4["close"]).diff()
        vol30 = r_all.rolling(720, min_periods=500).std() * np.sqrt(24 * 365)
        a1.plot(vol30.index, vol30, color=COLORES["agente"], label="volatilidad anualizada (30 dias)")
        a1.set_title("La volatilidad cambia por regimen (agrupamiento de volatilidad)")
        a1.set_ylabel("volatilidad anual")
        a1.set_xlabel("fecha")
        a1.legend()
        h = df["horas_desde_anterior"]
        a2.scatter(h.index[h > 1], h[h > 1], s=8, color="tab:red", label="hueco (horas sin registro)")
        a2.axvline(pd.Timestamp("2025-01-01"), color="k", ls="--", lw=1, label="inicio de 2025")
        a2.set_yscale("log")
        a2.set_title("Calidad de datos: huecos en el archivo (todo el periodo)")
        a2.set_ylabel("duracion del hueco (h)")
        a2.set_xlabel("fecha")
        a2.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # 6. horizonte
        filas = []
        for hh in (1, 6, 12, 24, 48, 72, 168):
            y = D.objetivo_analisis(tr1, hh).dropna()
            filas.append({"horizonte_h": hh, "mov_abs_medio": y.abs().mean(), "costo_ida_vuelta": 2 * 0.00125,
                          "costo_sobre_mov": 2 * 0.00125 / y.abs().mean(),
                          "operaciones_independientes": len(y) // hh})
        hz = pd.DataFrame(filas)
        resultados["horizonte"] = hz
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.plot(hz["horizonte_h"], hz["costo_sobre_mov"] * 100, "o-", color=COLORES["agente"],
                label="costo ida y vuelta / |retorno| medio")
        ax2 = ax.twinx()
        ax2.plot(hz["horizonte_h"], hz["operaciones_independientes"], "s--", color=COLORES["btc"],
                 label="operaciones independientes posibles")
        ax.set_xscale("log")
        ax.set_xlabel("horizonte de la operacion (horas)")
        ax.set_ylabel("costo como % del movimiento")
        ax2.set_ylabel("operaciones independientes en entrenamiento")
        ax.set_title("Fold 1: el costo pesa menos con horizontes largos, pero hay menos operaciones para aprender")
        l1, e1 = ax.get_legend_handles_labels()
        l2, e2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, e1 + e2, loc="center right")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    return resultados


def curva_entrenamiento(historial: pd.DataFrame, validacion: pd.DataFrame, ruta: Path, fold: int,
                        titulo_cfg: str = "", anotaciones: list[tuple[float, str]] | None = None) -> None:
    """Arriba: recompensa por episodio de entrenamiento (media movil de 20 episodios) por algoritmo y semilla.
    Abajo: Sharpe en validacion en cada punto de control; el punto marcado es el que se conserva (parada temprana)."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    estilos = {0: "-", 1: "--", 2: ":"}
    for (algo, semilla), g in historial.groupby(["algoritmo", "semilla"]):
        suave = g["recompensa_episodio"].rolling(20, min_periods=1).mean()
        a1.plot(g["pasos"], suave, color=COLORES[algo.lower()], ls=estilos.get(semilla, "-"), lw=1.1,
                label=f"{algo} semilla {semilla}")
    for x, texto in anotaciones or []:
        for ax in (a1, a2):
            ax.axvline(x, color="gray", lw=0.9, ls="-.")
        a1.annotate(texto, (x, 0.97), xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, va="top", ha="left", color="dimgray",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    a1.axhline(0, color="k", lw=0.8)
    a1.set_ylabel("recompensa por episodio\n(suma de log retornos netos x 100)")
    a1.set_title(f"Fold {fold}: curvas de entrenamiento {titulo_cfg}")
    a1.legend(ncol=2, fontsize=9)
    puntos = []
    for (algo, semilla), g in validacion.groupby(["algoritmo", "semilla"]):
        a2.plot(g["pasos"], g["sharpe_val"], color=COLORES[algo.lower()], ls=estilos.get(semilla, "-"), lw=1.1,
                marker=".", label=f"{algo} semilla {semilla}")
        mejor = g.loc[g["sharpe_val"].idxmax()]
        a2.scatter(mejor["pasos"], mejor["sharpe_val"], s=70, facecolors="none", edgecolors=COLORES[algo.lower()],
                   lw=1.5, zorder=3)
        puntos.append((mejor["pasos"], mejor["sharpe_val"], f"{algo} s{semilla}", COLORES[algo.lower()]))
    a2.axhline(0, color="k", lw=0.8)
    a2.set_ylabel("Sharpe anualizado en validacion")
    a2.set_xlabel("pasos de entrenamiento (decisiones del agente)")
    a2.set_title("Sharpe en validacion por punto de control (circulo: punto que se conserva)")
    a2.margins(y=0.15)
    fig.tight_layout()
    _anotar_sin_choques(a2, puntos)
    fig.savefig(ruta)
    plt.close(fig)


def curvas_capital(curvas: dict[str, pd.Series], ruta: Path, titulo: str) -> None:
    """Capital en base 1. El agente final va en trazo grueso; las demas semillas de DQN y PPO, en trazo delgado."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for nombre, s in curvas.items():
        if "agente" in nombre.lower():
            estilo = dict(color=COLORES["agente"], lw=2.2, zorder=4)
        elif nombre.startswith("DQN"):
            estilo = dict(color="#7fa7cf", lw=0.9, alpha=0.9)
        elif nombre.startswith("PPO"):
            estilo = dict(color="#d08a8a", lw=0.9, alpha=0.9)
        elif "BTC" in nombre:
            estilo = dict(color=COLORES["btc"], lw=1.6)
        elif "S&P" in nombre:
            estilo = dict(color=COLORES["spy"], lw=1.6)
        else:
            estilo = dict(lw=1.2)
        ax.plot(s.index, s / s.iloc[0], label=nombre, **estilo)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_title(titulo)
    ax.set_xlabel("fecha")
    ax.set_ylabel("capital (base 1)")
    ax.legend(fontsize=9, ncol=2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def periodo_drawdown(precio: pd.Series, capital: pd.Series, bitacora: pd.DataFrame, ruta: Path, titulo: str) -> None:
    """Precio, capital y operaciones del agente durante su peor drawdown."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    a1.plot(precio.index, precio, color="k", lw=1, label="BTCUSDT")
    for _, op in bitacora.iterrows():
        color = "tab:green" if op["lado"] == "largo" else "tab:red"
        a1.axvspan(op["fecha_entrada"], op["fecha_salida"], color=color, alpha=0.15)
        a1.scatter(op["fecha_entrada"], op["precio_entrada"], marker="^" if op["lado"] == "largo" else "v",
                   color=color, s=25, zorder=3)
    a1.scatter([], [], marker="^", color="tab:green", label="entrada larga (sombra verde: en posicion)")
    a1.scatter([], [], marker="v", color="tab:red", label="entrada corta (sombra roja: en posicion)")
    a1.set_ylabel("precio USDT")
    a1.set_title(titulo)
    a1.legend(fontsize=9)
    a2.plot(capital.index, capital / capital.iloc[0], color=COLORES["agente"], label="capital del agente (marcado a mercado)")
    a2.set_ylabel("capital (base 1 al inicio del periodo)")
    a2.set_xlabel("fecha")
    a2.legend(fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def barras(df: pd.DataFrame, x: str, ys: list[str], ruta: Path, titulo: str, ylabel: str,
           colores: dict[str, str] | None = None) -> None:
    """Barras agrupadas de las columnas ys por categoria x; rota las etiquetas si son muchas o largas."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ancho = 0.8 / len(ys)
    pos = np.arange(len(df))
    for k, y in enumerate(ys):
        ax.bar(pos + k * ancho, df[y], ancho, label=y, color=(colores or {}).get(y))
    ax.set_xticks(pos + ancho * (len(ys) - 1) / 2)
    etiquetas = df[x].astype(str)
    if len(etiquetas) > 5 or etiquetas.str.len().max() > 13:
        ax.set_xticklabels(etiquetas, rotation=25, ha="right")
    else:
        ax.set_xticklabels(etiquetas)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(titulo)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(x)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


def validacion_vs_prueba(comparacion: pd.DataFrame, ruta: Path) -> None:
    """Sharpe de validacion contra Sharpe de prueba de cada modelo (fold, algoritmo, semilla). Si la seleccion en
    validacion funcionara, los puntos seguirian la diagonal."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    puntos = []
    for algo, g in comparacion.groupby("algoritmo"):
        ax.scatter(g["sharpe_val"], g["sharpe_test"], s=25 + 0.35 * g["operaciones_test"], alpha=0.75,
                   color=COLORES[algo.lower()], label=f"{algo} (tamano: operaciones en prueba)")
        puntos += [(r["sharpe_val"], r["sharpe_test"], f"f{r['fold']}s{r['semilla']}", COLORES[algo.lower()])
                   for _, r in g.iterrows()]
    lim = [min(comparacion[["sharpe_val", "sharpe_test"]].min()) - 0.3, max(comparacion[["sharpe_val", "sharpe_test"]].max()) + 0.3]
    ax.plot(lim, lim, color="gray", ls="--", lw=1, label="prueba = validacion")
    ax.axhline(0, color="k", lw=0.7)
    ax.axvline(0, color="k", lw=0.7)
    rho = comparacion[["sharpe_val", "sharpe_test"]].corr().iloc[0, 1]
    ax.set_title(f"Sharpe en validacion contra prueba, 24 modelos (correlacion {rho:.2f})")
    ax.set_xlabel("Sharpe anualizado en validacion (punto conservado)")
    ax.set_ylabel("Sharpe anualizado en prueba")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    fig.tight_layout()
    _anotar_sin_choques(ax, puntos, fontsize=7)
    fig.savefig(ruta)
    plt.close(fig)
