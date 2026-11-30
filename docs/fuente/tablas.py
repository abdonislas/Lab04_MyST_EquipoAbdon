"""Genera las tablas en Markdown del reporte a partir de artifacts/ (las cifras del reporte salen de aqui)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
ART = RAIZ / "artifacts"
SALIDA = Path(__file__).resolve().parent / "generado"


def pct(x, d=1):
    """Porcentaje con signo menos tipografico (no se parte al final de una linea)."""
    return "" if pd.isna(x) else f"{100 * x:.{d}f}%".replace("-", "\u2212")


def num(x, d=2):
    return "" if pd.isna(x) else f"{x:.{d}f}".replace("-", "\u2212")


def md(df: pd.DataFrame) -> str:
    """Tabla pipe de Markdown. Los guiones de la linea separadora son proporcionales al texto de cada columna:
    pandoc los usa como anchos relativos cuando la tabla es mas ancha que la pagina."""
    anchos = [max(len(str(c)), *(len(str(v)) for v in df[c])) for c in df.columns]
    cab = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("-" * max(3, a) if i == 0 else "-" * max(3, a - 1) + ":" for i, a in enumerate(anchos)) + "|"
    filas = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([cab, sep, *filas]) + "\n"


def nombre_corto(e: str) -> str:
    return (e.replace(" (media de 3 semillas)", " (3 sem.)").replace(" (media de 5 semillas)", " (5 sem.)")
            .replace("buy & hold S&P 500 (SPY)", "S&P 500").replace("buy & hold BTC", "BTC mantener"))


def tabla_agregada(m: pd.DataFrame) -> str:
    """Tres tablas: media entre folds, desviacion estandar entre folds, y alfa y exceso (media ± desviacion)."""
    med = m[m["fold"] == "media"].set_index("estrategia")
    de = m[m["fold"] == "desv_est_folds"].set_index("estrategia")

    def metricas(a) -> dict:
        return {"Ret. total": pct(a.retorno_total), "Ret. anual": pct(a.retorno_anual), "Vol. anual": pct(a.vol_anual),
                "Sharpe": num(a.sharpe), "Sortino": num(a.sortino), "MDD": pct(a.max_drawdown),
                "Calmar": num(a.calmar), "Hit rate": pct(a.hit_rate, 1), "Duración (h)": num(a.duracion_media_h, 1),
                "Rotación": "" if pd.isna(a.rotacion_anual) else f"{a.rotacion_anual:.0f}x"}

    t1 = pd.DataFrame([{"Media": nombre_corto(e), **metricas(med.loc[e])} for e in med.index])
    t2 = pd.DataFrame([{"Desv. est.": nombre_corto(e), **metricas(de.loc[e])} for e in de.index])
    filas = []
    for e in med.index:
        a, d = med.loc[e], de.loc[e]
        fila = {"Media ± desv. est.": nombre_corto(e)}
        for col, nombre in (("alfa_btc", "Alfa BTC"), ("alfa_spy", "Alfa SPY"), ("exceso_anual_btc", "Exceso anual BTC"),
                            ("exceso_anual_spy", "Exceso anual SPY")):
            fila[nombre] = "" if pd.isna(a.get(col)) else f"{pct(a[col])} ± {pct(d[col])}"
        filas.append(fila)
    return md(t1) + "\n" + md(t2) + "\n" + md(pd.DataFrame(filas))


def tabla_folds(m: pd.DataFrame) -> str:
    f = m[~m["fold"].isin(["media", "desv_est_folds"])].copy()
    f["e"] = f["estrategia"].str.replace(r" \(DQN semilla \d\)", "", regex=True)
    clave = ["agente final", "DQN (media de 3 semillas)", "PPO (media de 3 semillas)", "buy & hold BTC",
             "buy & hold S&P 500 (SPY)", "aleatorio (media de 5 semillas)"]
    filas = []
    for k, g in f.groupby("fold"):
        g = g.set_index("e")
        fila = {"Prueba": ['2023', '2024', '2025', '2026 (4 meses)'][int(k) - 1]}
        for c in clave:
            fila[nombre_corto(c).replace("agente final", "Agente").replace(" (3 sem.)", "").replace(" (5 sem.)", "")
                 .replace("siempre largo", "Largo").replace("aleatorio", "Aleatorio")] = (
                f"{pct(g.loc[c, 'retorno_total'])} / {num(g.loc[c, 'sharpe'])}")
        filas.append(fila)
    return md(pd.DataFrame(filas))


def tabla_agente_por_fold(m: pd.DataFrame) -> str:
    f = m[m["estrategia"].str.startswith("agente final (")]
    filas = [{"Fold": r.fold, "Semilla": r.estrategia[-2], "Ret. total": pct(r.retorno_total),
              "Sharpe": num(r.sharpe), "MDD": pct(r.max_drawdown), "Operaciones": f"{r.operaciones:.0f}",
              "Hit": pct(r.hit_rate, 0), "Corr. BTC": num(r.correlacion_btc), "Beta BTC": num(r.beta_btc),
              "Alfa BTC": pct(r.alfa_btc), "Alfa SPY": pct(r.alfa_spy)} for r in f.itertuples()]
    return md(pd.DataFrame(filas))


def tabla_busqueda() -> str:
    filas = []
    for k in (1, 2, 3, 4):
        v = pd.read_csv(ART / f"validation_results_fold_{k}.csv")
        v = v[(v["variante"] == "base") & (v["semilla"] == 0)]
        for _, r in v.sort_values(["algoritmo", "config"]).iterrows():
            filas.append({"Fold": k, "Algoritmo": r.algoritmo, "Config.": r.config, "lr": f"{r.lr:g}",
                          "λ MAE": f"{r.lambda_mae:g}", "Sharpe val.": num(r.sharpe), "Ret. val.": pct(r.retorno_total),
                          "Operaciones": f"{r.operaciones:.0f}", "Mejor punto": f"{r.mejor_punto_pasos / 1000:.0f}k",
                          "Elegida": "sí" if r.config_elegida else ""})
    return md(pd.DataFrame(filas))


def tabla_semillas() -> str:
    c = pd.read_csv(ART / "comparacion_algoritmos.csv")
    filas = [{"Fold": r.fold, "Algoritmo": r.algoritmo, "Semilla": r.semilla, "Sharpe val.": num(r.sharpe_val),
              "Sharpe prueba": num(r.sharpe_test), "Ret. prueba": pct(r.retorno_test),
              "Operaciones prueba": f"{r.operaciones_test:.0f}"} for r in c.itertuples()]
    return md(pd.DataFrame(filas))


def tabla_sensibilidad() -> str:
    s = pd.read_csv(ART / "sensibilidad_test.csv")
    d = s[s["semilla"].astype(str).str.startswith("DQN")]
    nombres = {"base": "Base", "take_profit_primero": "Take-profit primero",
               "retraso_1_barra": "1 barra de retraso", "costo_0.175%_por_lado": "Costo 0.175% por lado"}
    filas = []
    for esc in nombres:
        g = d[d["escenario"] == esc]
        a = g[g["agente_final"]]
        filas.append({"Escenario": nombres[esc], "DQN: retorno": pct(g.retorno_total.mean()),
                      "DQN: Sharpe": num(g.sharpe.mean()), "Finales: retorno": pct(a.retorno_total.mean()),
                      "Finales: Sharpe": num(a.sharpe.mean()), "Operaciones": f"{g.operaciones.sum():.0f}",
                      "Ambiguas": f"{g.operaciones_ambiguas.sum():.0f}"})
    b = s[~s["semilla"].astype(str).str.startswith("DQN")]
    for esc in ("base", "take_profit_primero"):
        g = b[b["escenario"] == esc]
        filas.append({"Escenario": f"Referencias: {nombres[esc].lower()}",
                      "DQN: retorno": pct(g.retorno_total.mean()), "DQN: Sharpe": num(g.sharpe.mean()),
                      "Finales: retorno": "", "Finales: Sharpe": "", "Operaciones": f"{g.operaciones.sum():.0f}",
                      "Ambiguas": f"{g.operaciones_ambiguas.sum():.0f}"})
    return md(pd.DataFrame(filas))


def tabla_ablacion() -> str:
    a = pd.read_csv(ART / "ablacion_validacion.csv")
    t = a.groupby(["variante", "fold"])["sharpe"].mean().unstack("fold")
    g = a.groupby("variante")
    t["media"] = g["sharpe"].mean()
    t["desv. 12 corridas"] = g["sharpe"].std(ddof=1)
    t["operaciones medias"] = g["operaciones"].mean()
    orden = ["base", "sin_momentum", "sin_volatilidad", "sin_tendencia", "sin_volumen", "sin_calendario",
             "sin_creencia", "recompensa_paso"]
    t = t.reindex([o for o in orden if o in t.index])
    filas = [{"Variante (DQN, validación)": i.replace("_", " "), **{f"Fold {k}": num(r[k]) for k in (1, 2, 3, 4)},
              "Media": num(r["media"]), "Desv.": num(r["desv. 12 corridas"]),
              "Operaciones": f"{r['operaciones medias']:.0f}"} for i, r in t.iterrows()]
    return md(pd.DataFrame(filas))


def tabla_peores() -> str:
    w = pd.read_csv(ART / "peores_operaciones_test.csv")
    filas = [{"Fold": r.fold, "Lado": r.lado, "Entrada (UTC)": str(r.fecha_entrada)[:16],
              "Precio entrada": f"{r.precio_entrada:,.0f}", "Salida (UTC)": str(r.fecha_salida)[:16],
              "Precio salida": f"{r.precio_salida:,.0f}", "Razón": r.razon_salida, "Duración": f"{r.duracion_h:.0f} h",
              "Neto": pct(r.ret_neto, 2)} for r in w.itertuples()]
    return md(pd.DataFrame(filas))


def tabla_estado_peores() -> str:
    w = pd.read_csv(ART / "peores_operaciones_test.csv")
    vars_ = [c[:-2] for c in w.columns if c.endswith("_z")]
    filas = []
    for v in vars_:
        fila = {"Variable": v}
        for i, r in w.iterrows():
            crudo = r[v]
            fila[f"Op. {i + 1}: valor"] = f"{crudo:.4g}".replace("-", "\u2212")
            fila[f"Op. {i + 1}: z"] = num(r[v + "_z"])
        filas.append(fila)
    return md(pd.DataFrame(filas))


def tabla_barreras() -> str:
    b = pd.read_csv(ART / "barreras_fold_1_train.csv")
    filas = [{"k stop": f"{r.k_stop:g}", "k TP": f"{r.k_take:g}", "Horizonte": pct(r.salida_horizonte, 0),
              "Stop": pct(r.salida_stop, 0), "TP": pct(r.salida_take_profit, 0), "Ambiguas": pct(r.ambiguas, 2),
              "Dur. media": f"{r.duracion_media:.1f} h", "Neto medio": pct(r.neto_medio, 2),
              "Neto p5": pct(r.neto_p5, 1)} for r in b.itertuples()]
    return md(pd.DataFrame(filas))


def main() -> None:
    SALIDA.mkdir(exist_ok=True)
    m = pd.read_csv(ART / "metrics_summary.csv")
    for nombre, texto in {"agregada": tabla_agregada(m), "folds": tabla_folds(m),
                          "agente_por_fold": tabla_agente_por_fold(m), "busqueda": tabla_busqueda(),
                          "semillas": tabla_semillas(), "sensibilidad": tabla_sensibilidad(),
                          "ablacion": tabla_ablacion(), "peores": tabla_peores(),
                          "estado_peores": tabla_estado_peores(), "barreras": tabla_barreras()}.items():
        (SALIDA / f"{nombre}.md").write_text(texto)
    print("tablas en", SALIDA)


if __name__ == "__main__":
    main()


def cifras() -> dict[str, str]:
    """Cifras sueltas que cita el texto del reporte y de la presentacion, siempre leidas de artifacts/."""
    m = pd.read_csv(ART / "metrics_summary.csv")
    c: dict[str, str] = {}
    med = m[m["fold"] == "media"].set_index("estrategia")
    de = m[m["fold"] == "desv_est_folds"].set_index("estrategia")
    claves = {"ag": "agente final", "dqn": "DQN (media de 3 semillas)", "ppo": "PPO (media de 3 semillas)",
              "btc": "buy & hold BTC", "spy": "buy & hold S&P 500 (SPY)", "alea": "aleatorio (media de 5 semillas)",
              "largo": "siempre largo"}
    for k, e in claves.items():
        for met, f in (("retorno_total", pct), ("retorno_anual", pct), ("max_drawdown", pct), ("vol_anual", pct)):
            c[f"{k}_{met}"] = f(med.loc[e, met])
            c[f"{k}_{met}_de"] = f(de.loc[e, met])
        c[f"{k}_sharpe"] = num(med.loc[e, "sharpe"])
        c[f"{k}_sharpe_de"] = num(de.loc[e, "sharpe"])
        for met in ("alfa_btc", "alfa_spy", "correlacion_btc", "beta_btc", "hit_rate", "operaciones", "rotacion_anual"):
            if met in med.columns and not pd.isna(med.loc[e, met]):
                v = med.loc[e, met]
                c[f"{k}_{met}"] = (pct(v) if met.startswith("alfa") or met == "hit_rate"
                                   else f"{v:.0f}" if met in ("operaciones", "rotacion_anual") else num(v))
    fo = m[~m["fold"].isin(["media", "desv_est_folds"])].copy()
    fo["e"] = fo["estrategia"].str.replace(r" \(DQN semilla \d\)", "", regex=True)
    for _, r in fo.iterrows():
        k = {v: kk for kk, v in claves.items()}.get(r["e"])
        if k:
            f = r["fold"]
            c[f"{k}_f{f}_ret"] = pct(r.retorno_total)
            c[f"{k}_f{f}_sharpe"] = num(r.sharpe)
            c[f"{k}_f{f}_ops"] = "" if pd.isna(r.operaciones) else f"{r.operaciones:.0f}"
            c[f"{k}_f{f}_hit"] = pct(r.hit_rate, 0)
            c[f"{k}_f{f}_corr"] = num(r.get("correlacion_btc"))
            c[f"{k}_f{f}_beta"] = num(r.get("beta_btc"))
            c[f"{k}_f{f}_mdd"] = pct(r.max_drawdown)
            if k == "ag":
                c[f"ag_f{f}_semilla"] = r["estrategia"][-2]
    comp = pd.read_csv(ART / "comparacion_algoritmos.csv")
    c["corr_val_test"] = num(comp[["sharpe_val", "sharpe_test"]].corr().iloc[0, 1])
    for a, g in comp.groupby("algoritmo"):
        c[f"{a.lower()}_sharpe_val_media"] = num(g.sharpe_val.mean())
        c[f"{a.lower()}_sharpe_test_media"] = num(g.sharpe_test.mean())
    s = pd.read_csv(ART / "sensibilidad_test.csv")
    d = s[s["semilla"].astype(str).str.startswith("DQN")]
    for esc, g in d.groupby("escenario"):
        k = {"base": "base", "take_profit_primero": "tp", "retraso_1_barra": "retraso", "costo_0.175%_por_lado": "costo"}[esc]
        c[f"sens_{k}_ret"] = pct(g.retorno_total.mean())
        c[f"sens_{k}_sharpe"] = num(g.sharpe.mean())
        c[f"sens_{k}_ag_ret"] = pct(g[g.agente_final].retorno_total.mean())
        c[f"sens_{k}_ag_sharpe"] = num(g[g.agente_final].sharpe.mean())
        c[f"sens_{k}_ops"] = f"{g.operaciones.sum():.0f}"
        c[f"sens_{k}_amb"] = f"{g.operaciones_ambiguas.sum():.0f}"
    b = s[~s["semilla"].astype(str).str.startswith("DQN")]
    c["sens_bases_ops"] = f"{b[b.escenario == 'base'].operaciones.sum():,.0f}"
    c["sens_bases_amb"] = f"{b[b.escenario == 'base'].operaciones_ambiguas.sum():.0f}"
    a = pd.read_csv(ART / "ablacion_validacion.csv")
    g = a.groupby("variante")["sharpe"]
    for v, x in g.mean().items():
        c[f"abl_{v}"] = num(x)
    c["abl_desv"] = num(a[a.variante == "base"].sharpe.std(ddof=1))
    c["abl_ops_base"] = f"{a[a.variante == 'base'].operaciones.mean():.0f}"
    c["abl_ops_paso"] = f"{a[a.variante == 'recompensa_paso'].operaciones.mean():.0f}"
    for k, e in claves.items():
        for pref in ("btc", "spy"):
            col = f"exceso_anual_{pref}"
            if col in med.columns and not pd.isna(med.loc[e, col]):
                c[f"{k}_{col}"] = pct(med.loc[e, col])
    dd_ruta = ART / "drawdown_agente_final.json"
    if dd_ruta.exists():
        import json
        dd = json.loads(dd_ruta.read_text())
        f, v = min(dd.items(), key=lambda kv: kv[1]["max_drawdown"])
        c.update({"dd_fold": f, "dd_valor": pct(v["max_drawdown"]), "dd_pico": v["pico"][:10], "dd_fondo": v["fondo"][:10],
                  "dd_btc_pico": f"{v['btc_en_pico']:,.0f}", "dd_btc_fondo": f"{v['btc_en_fondo']:,.0f}",
                  "dd_btc_cambio": pct(v["btc_en_fondo"] / v["btc_en_pico"] - 1)})
        for ff, vv in dd.items():
            c[f"dd_f{ff}"] = pct(vv["max_drawdown"])
    w = pd.read_csv(ART / "peores_operaciones_test.csv")
    for i, r in w.reset_index(drop=True).iterrows():
        n = i + 1
        c.update({f"peor{n}_fold": f"{r.fold}", f"peor{n}_decision": str(r.fecha_decision)[:16], f"peor{n}_lado": r.lado,
                  f"peor{n}_razon": r.razon_salida.replace("_", "-"), f"peor{n}_ret": pct(r.ret_neto, 1),
                  f"peor{n}_entrada": f"{r.precio_entrada:,.0f}", f"peor{n}_salida": f"{r.precio_salida:,.0f}",
                  f"peor{n}_fecha_salida": str(r.fecha_salida)[:16], f"peor{n}_dur": f"{r.duracion_h:.0f}"})
        for v in ("r_1", "r_6", "r_24", "rango_1", "vol_24", "ratio_vol", "z_volumen_168", "t_mu_168", "dist_sma_168",
                  "sigma_ewma"):
            c[f"peor{n}_{v}"] = pct(r[v], 1) if v in ("r_1", "r_6", "r_24", "rango_1", "vol_24", "sigma_ewma", "dist_sma_168") else num(r[v])
            c[f"peor{n}_{v}_z"] = num(r[v + "_z"])
    import sys
    sys.path.insert(0, str(RAIZ / "code"))
    import data as D
    df = D.cargar_btc()
    for k in (1, 2, 3, 4):
        t = pd.read_csv(ART / f"trade_log_fold_{k}.csv")
        c[f"ag_f{k}_tiempo"] = pct(t.duracion_h.sum() / len(D.tramo(df, k, "test")), 0)
        c[f"ag_f{k}_largos"] = f"{(t.lado == 'largo').sum()}"
        c[f"ag_f{k}_cortos"] = f"{(t.lado == 'corto').sum()}"
        c[f"ag_f{k}_horas"] = f"{t.duracion_h.sum():.0f}"
    return c


def escribir_cifras() -> dict[str, str]:
    c = cifras()
    (SALIDA / "cifras.txt").write_text("\n".join(f"{k} = {v}" for k, v in sorted(c.items())))
    return c
