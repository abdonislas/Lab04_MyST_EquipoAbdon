---
title: "Laboratorio 04: recorrido del código"
subtitle: "Agente de RL semi-Markov para BTCUSDT horario"
author: "Abdon (Lab04_MyST_EquipoN)"
lang: es
geometry: margin=2.2cm
fontsize: 10pt
mainfont: "DejaVu Serif"
monofont: "DejaVu Sans Mono"
colorlinks: true
toc: true
toc-depth: 2
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{etoolbox}
  - \AtBeginEnvironment{longtable}{\footnotesize}
---

# Cómo se corre

```text
pip install -r requirements.txt
python main.py                              # todo (unos 90 min con 2 núcleos)
python main.py --etapas validacion,prueba   # reusa los modelos ya entrenados
python -m pytest -q tests                   # 8 pruebas
python docs/fuente/construir.py             # vuelve a generar los tres PDF
```

`main.py` es el único punto de entrada. Tiene cuatro etapas que se pueden correr juntas o por separado:

| Etapa | Qué hace | Qué escribe en `artifacts/` |
|---|---|---|
| `datos` | EDA, análisis de variables por fold, `check_env` y líneas base con costos (antes de entrenar) | `btcusdt_eda.pdf`, `feature_analysis_fold_k.csv`, `barreras_fold_1_train.csv`, `lineas_base_validacion.csv` |
| `entrenamiento` | búsqueda de hiperparámetros, 3 semillas, recompensa por paso, ablación | `modelos/fold k/<corrida>/` |
| `validacion` | tablas de validación, curvas, selección congelada | `validation_results_fold_k.csv`, `training_curves_fold_k.png`, `seleccion_congelada.json` |
| `prueba` | evaluación única en prueba y análisis | `metrics_summary.csv`, `equity_curves_test_fold_k.png`, `trade_log_fold_k.csv`, `drawdown_test_fold_k.png`, `peores_operaciones_test.csv`, `sensibilidad_test.csv`, `ablacion_validacion.*`, `comparacion_algoritmos.csv`, `capital_*_fold_k.csv` |

Cada entrenamiento guarda su carpeta con `modelo.zip`, `meta.json` (hiperparámetros, configuración del entorno, normalizador, versiones de librerías, tiempo), `historial.csv` (recompensa por episodio) y `validacion.csv` (Sharpe de validación en cada punto de control). Si la carpeta ya tiene `meta.json`, la corrida no se repite: el pipeline se puede interrumpir y reanudar.

# Mapa del código

![Flujo entre módulos. Las flechas sólidas son flujo de datos; las punteadas, quién llama a quién.](figuras/pipeline.png){width=100%}

| Archivo | Responsabilidad |
|---|---|
| `code/data.py` | carga y limpieza, variables causales, folds, normalizador por fold, regímenes, pruebas de estacionariedad, análisis de variables |
| `code/env.py` | entorno Gymnasium semi-Markov y gestor de posiciones |
| `code/reward.py` | funciones de contribución (terminal y por paso) y MAE |
| `code/train.py` | DQN y PPO con descuento $\gamma^\tau$, parada temprana por validación, búsqueda, semillas, ablación |
| `code/evaluate.py` | correr una política sobre un tramo, métricas, benchmarks, bitácora, alfa y beta |
| `code/plots.py` | EDA en PDF y todas las figuras |
| `tests/test_entorno.py` | las 4 pruebas obligatorias (8 casos) |

# `data.py`: datos, variables y normalización

## Carga y limpieza (`cargar_btc`, `resumen_limpieza`)

El CSV de Binance tiene una línea de encabezado extra (por eso `skiprows=1`). En 672 filas (12 de febrero a 11 de marzo de 2025) la columna `Unix` viene en microsegundos en lugar de milisegundos: todo valor mayor a $10^{14}$ se divide entre 1000. Se usa `Unix` y no la columna `Date` porque esta trae dos formatos (640 filas con milisegundos `.000`).

Decisiones de limpieza, todas cuantificadas en la primera página del EDA:

* 506 filas duplicadas (mismo timestamp): se conserva la primera.
* 1,114 horas faltantes en 376 huecos (el mayor de 146 horas): **no se rellenan**. Rellenar inventaría precios que nadie pudo operar. La consecuencia es que las ventanas cuentan barras, no horas de reloj; la columna `horas_desde_anterior` deja registrado cada hueco.

## Variables (`calcular_variables`)

Todas son causales: la fila $t$ usa solo filas $\le t$ (operaciones `diff`, `rolling` y `ewm(adjust=False)`, que solo miran hacia atrás). La prueba `test_causalidad_variables` lo verifica numéricamente.

| Familia | Variable | Definición ($c$ = log cierre, $r$ = log retorno horario) |
|---|---|---|
| momentum | `r_1, r_6, r_24, r_168` | $\sum_{i=0}^{k-1} r_{t-i}$ |
| volatilidad | `vol_24, vol_168` | desviación estándar de $r$ en 24 y 168 barras |
| | `ratio_vol` | $\log(\text{vol}_{24}/\text{vol}_{168})$: régimen de volatilidad de corto contra largo plazo |
| | `parkinson_24` | $\sqrt{\overline{(\log H - \log L)^2}/(4\ln 2)}$ en 24 barras |
| | `rango_1` | $\log H_t - \log L_t$ |
| tendencia | `dist_sma_168, dist_sma_720` | $c_t - \log \text{SMA}_k(C)$ |
| | `dd_720` | $c_t - \log \max_{720}(C)$: caída desde el máximo de 30 días |
| volumen | `z_volumen_168` | z del log volumen contra su media y desviación de 168 barras |
| calendario | `hora_sin/cos, dia_sin/cos` | codificación circular de la hora UTC y el día |
| creencia | `t_mu_168` | $\hat\mu/(\hat s/\sqrt{168})$: deriva estimada dividida entre su error estándar |
| | `sigma_ewma` | $\sqrt{\text{EWMA}_{\lambda=0.97}(r^2)}$: volatilidad que también fija las barreras |

Por qué `t_mu_168` es de *creencia* y no de información: no es un dato observado sino un estimador de la deriva con su incertidumbre. Un $t$ de 0.5 dice "la media de la semana fue positiva, pero no se distingue de cero"; el agente recibe la estimación y su confianza a la vez.

## Folds y normalizador (`FOLDS`, `tramo`, `Normalizador`)

`FOLDS` codifica exactamente la tabla del laboratorio (entrenamiento expansivo desde 2017-08). `tramo(df, fold, parte)` devuelve el corte por fechas.

`Normalizador.ajustar` calcula, **solo con el entrenamiento del fold**, la mediana y una escala robusta $\text{IQR}/1.349$ (igual a la desviación estándar si los datos fueran normales, pero insensible a colas). `aplicar` hace $z = (x - \text{mediana})/\text{escala}$ y recorta a $[-5, 5]$. Se eligió sobre la media y desviación estándar porque los retornos horarios tienen curtosis de 30 a 34: con media y desviación, unas cuantas barras extremas dominan la escala y comprimen todo lo demás cerca de cero. Cada fold tiene su propio normalizador; sus parámetros quedan en `meta.json` de cada corrida.

No se usa `VecNormalize` de SB3: la normalización es externa y fija, así que no hay estadísticos que congelar en validación y prueba.

## Análisis exploratorio (`regimenes`, `pruebas_estacionariedad`, `analisis_variables`)

* `regimenes`: algoritmo zigzag sobre el log del cierre diario. Un régimen termina cuando el precio se aleja más de `umbral` (50% en el EDA) del extremo del régimen actual. Para cada tramo reporta retorno, volatilidad anual y máximo drawdown.
* `pruebas_estacionariedad`: ADF (hipótesis nula: raíz unitaria) y KPSS (nula: estacionaria). Se usan juntas porque se complementan: precio en log no rechaza raíz unitaria y sí rechaza estacionariedad; los retornos rechazan raíz unitaria.
* `analisis_variables`: por fold y solo en entrenamiento, correlación de Pearson y Spearman con el retorno futuro a 24 h, Spearman con su valor absoluto, información mutua (estimador de vecinos cercanos sobre 10,000 filas al azar con semilla 0), autocorrelación a 1 y 24 barras y las dos pruebas de estacionariedad. El objetivo futuro (`objetivo_analisis`) **mira al futuro a propósito** y solo se usa aquí, nunca en el entorno. Se calcula solo con precios del entrenamiento: las últimas 24 filas del entrenamiento no tienen objetivo y se descartan, para no usar precios de validación.

# `env.py`: el entorno semi-Markov

![Una transición del agente. El agente no decide mientras tiene posición; la duración real $\tau$ viaja en `info["duracion"]`.](figuras/semi_markov.png){width=100%}

## Estado y acciones

La observación es un vector de 22 números: las 19 variables normalizadas de la barra $t$ (o $t-1$ con `retraso_datos=1`) más 3 variables físicas:

* `dd_capital`: $10 \cdot \log(\text{capital}/\text{máximo capital})$, recortado a $[-10, 0]$.
* `ultimo_resultado`: $50 \cdot$ retorno neto de la última operación, recortado a $[-10, 10]$.
* `log_barras_sin_operar`: $\log(1 + n)/3$.

Los multiplicadores solo llevan cada componente a una escala de orden 1, como el resto del vector. Posición, precio de entrada y tiempo en posición son parte del estado físico en la formulación, pero en una época de decisión siempre valen "sin posición", por eso no entran al vector.

Acciones: `0` esperar una barra, `1` abrir largo, `2` abrir corto. No hay acciones inválidas porque el agente solo decide cuando está plano; "cerrar" o "aumentar" no existen en esos instantes. La alternativa (decidir en cada barra con una acción de cierre) se discute en el reporte.

## `reset`

* Entrenamiento (`aleatorio=True`): un episodio son 720 barras (30 días) con inicio al azar dentro del entrenamiento del fold. El generador del entorno se siembra con la semilla de la corrida.
* Evaluación (`aleatorio=False`): un solo episodio que recorre todo el tramo (validación o prueba) de principio a fin.

## `simular_operacion`: el gestor de posiciones, línea por línea

Es una función pura de los datos (no cambia el estado), por eso las pruebas la pueden revisar con precios sintéticos.

1. Entrada en el **open de $t+1$** (la decisión se toma al cierre de $t$; operar al cierre de $t$ supondría ejecución instantánea al mismo precio que se usó para decidir).
2. Distancia $d = \sigma_t \sqrt{H}$, con $\sigma_t$ = `sigma_ewma` en $t$ (conocida al decidir). Stop en $\text{entrada}\cdot e^{-\ell\, k_{sl} d}$ y take-profit en $\text{entrada}\cdot e^{+\ell\, k_{tp} d}$, con $\ell = +1$ largo y $-1$ corto. Las barreras escalan con la volatilidad porque $|r|$ tiene autocorrelación fuerte (0.30 a 1 barra): una barrera fija en porcentaje se tocaría todo el tiempo en volatilidad alta y nunca en volatilidad baja.
3. Recorre las barras $j = t+1, \dots, \min(t+H, n-1)$:
    * Si $j > t+1$ y la barra **abre más allá** de una barrera (hueco), se llena al open, no al nivel: no se puede vender a un precio por el que el mercado nunca pasó.
    * Si el rango de la barra toca stop y take-profit, el orden real es desconocido con OHLC: con `stop_primero=True` (por defecto, conservador) gana el stop; la operación se marca `ambigua`.
    * Si toca solo una barrera, sale exactamente en su nivel.
4. Si no tocó nada, sale al **cierre de $t+H$** (`horizonte`) o, si se acabaron los datos del tramo, al último cierre disponible (`cierre`).
5. Retornos sobre el nocional de entrada, con $q$ = salida/entrada:
   $$\text{bruto} = \ell(q-1), \qquad \text{costos} = 0.00125\,(1 + q), \qquad \text{neto} = \text{bruto} - \text{costos}.$$
   El costo de salida es $0.125\%$ del nocional de salida ($q$ veces el de entrada), tanto en largos como en cortos.
6. Duración $\tau = j - t$: de la decisión (cierre de $t$) a la siguiente decisión (cierre de $j$).

## `step`

* Esperar: avanza una barra, recompensa 0, $\tau = 1$.
* Operar: simula la operación, actualiza el capital con $K \leftarrow K(1+\text{neto})$, registra la operación en la bitácora, guarda el capital marcado a mercado de cada barra (solo para gráficas y métricas diarias), calcula la recompensa con `reward.contribucion` y salta a la barra de salida.
* `terminated` solo si el capital llega a cero. `truncated` cuando se acaba la ventana del episodio: es un **límite de tiempo, no un estado terminal**. La diferencia importa: SB3 hace bootstrap del valor del siguiente estado cuando el episodio se trunca y no lo hace cuando termina. Si el fin de la ventana se marcara como terminal, el agente aprendería que el mundo se acaba cada 30 días.

## Bitácora (`_registrar`)

Cada operación guarda: fecha de decisión, entrada y salida, lado, razón de salida, precios, tamaño en USD (todo el capital, sin apalancamiento), P&L bruto, costos, P&L neto, duración, si fue ambigua y el capital después. Es la base de `trade_log_fold_k.csv` y de la prueba de identidad contable.

# `reward.py`: la contribución

* `terminal(op)` $= \log(1 + \text{neto})$: se paga una sola vez, al cierre, en la transición que abrió la operación.
* `por_paso(op)`: la misma operación pero repartida barra por barra (cambio del log del capital marcado a mercado, descontado dentro de la posición). Se usa solo en el experimento de la pregunta 3.
* `mae(op)`: máxima excursión adversa con cierres horarios; `contribucion` resta $\lambda_{mae}\cdot\text{MAE}$ (el log retorno solo no ve que una operación pasó por $-8\%$ antes de terminar en $+1\%$).
* El entorno multiplica por 100 (`escala_recompensa`) para que las recompensas sean de orden 1 y no de orden 0.01; no cambia la política óptima.

# `train.py`: entrenamiento semi-Markov con SB3

## Por qué hace falta tocar SB3

La ecuación de Bellman de un proceso semi-Markov descuenta según el tiempo transcurrido:
$$Q(s,a) = \mathbb{E}\left[C + \gamma^{\tau}\max_{a'} Q(s', a')\right].$$
SB3 usa siempre $\gamma$ fijo. Con $\gamma$ fijo, esperar 1 hora y una operación de 24 horas se descuentan igual, lo que sesga al agente hacia operaciones largas (el futuro "llega antes"). Con $\gamma = 0.999$ por barra, una operación de 24 h se descuenta $0.999^{24} = 0.976$.

## DQN: `BufferSemiMarkov`

Subclase de `ReplayBuffer`. En `add` guarda `info["duracion"]` de cada transición; en `_get_samples` devuelve `discounts` $=\gamma^{\tau}$. El `DQN.train` de SB3 2.9 ya usa ese campo si existe (es el mismo que usa su replay de $n$ pasos): `target = r + (1 - done) * discounts * max Q'`. Así cada muestra del buffer es exactamente (estado al abrir, acción, recompensa al cerrar, estado al cerrar, duración real), como pide el laboratorio.

## PPO: `RolloutSemiMarkov` y el callback

PPO no tiene replay buffer sino un rollout buffer que calcula GAE. En `RolloutSemiMarkov`, el método\
`compute_returns_and_advantage` reescribe GAE con $\gamma^{\tau_t}$ en cada paso:
$$\delta_t = r_t + \gamma^{\tau_t} V(s_{t+1}) - V(s_t), \qquad A_t = \delta_t + \gamma^{\tau_t}\lambda A_{t+1}.$$
Detalle no evidente: el rollout buffer no recibe `infos`. La duración la escribe el callback `Registro` en `rollout_buffer.duraciones[pos]`, y funciona porque en `collect_rollouts` de SB3 `callback.on_step()` se llama **justo antes** de `rollout_buffer.add(...)`, cuando `pos` todavía apunta a la transición que se va a guardar.

Segundo detalle: cuando un episodio se trunca, SB3 suma $\gamma V(s')$ a la recompensa (bootstrap) entre el callback y el `add`, con el $\gamma$ del modelo. El callback fija `model.gamma = 0.999 ** tau` en cada paso, así que ese bootstrap también es $\gamma^{\tau}$; PPO no usa `model.gamma` en ningún otro lugar (el buffer tiene su propia copia) y al terminar `entrenar` lo regresa a 0.999. También lo regresa a 0.999 justo antes de cada `model.save` y después reasigna el de paso, para que el archivo no guarde el $\gamma^\tau$ transitorio. Los modelos de `artifacts/modelos/` se guardaron antes de este ajuste y no se reentrenaron; su `gamma` serializado puede ser el de una transición, lo que no afecta la evaluación porque `predict` no usa `gamma`.

## Parada temprana por validación (`Registro`)

Cada 10% del entrenamiento el callback corre la política determinista sobre todo el tramo de validación, calcula el Sharpe diario y, si es el mejor hasta ese momento, guarda el modelo. Al final se carga el mejor punto. Se agregó por una observación del desarrollo: sin ella, dos modelos DQN del fold 1 tenían Sharpe de 2.5 y 5.4 en entrenamiento y de $-1.1$ y $-0.8$ en validación (sobreajuste; operaban casi en cada oportunidad y los costos se comían el resultado). Validación sigue siendo el único conjunto usado para elegir; prueba no participa.

## Búsqueda, semillas y variantes

* `GRID`: 4 configuraciones por algoritmo (tasa de aprendizaje $\times$ $\lambda_{mae} \in \{0, 0.5\}$); la búsqueda usa la semilla 0 (`trabajos_busqueda`).
* `seleccion`: por fold y algoritmo, la configuración con mayor Sharpe en validación.
* `trabajos_semillas`: la configuración elegida con semillas 0, 1 y 2.
* `trabajos_ablacion`: el algoritmo principal (DQN) sin una familia de variables a la vez, 3 semillas.
* `trabajos_recompensa_paso`: DQN con contribución por paso, 3 semillas.
* `ejecutar`: corre 2 entrenamientos en paralelo (`multiprocessing` con `spawn`, una hebra de torch por proceso para que los resultados no dependan del número de núcleos) y se salta las corridas que ya existen.

Hiperparámetros fijos: red $[64, 64]$; DQN con buffer de 50,000, 2,000 pasos de calentamiento, lote 128, actualización cada 4 pasos, red objetivo cada 2,000, $\varepsilon$ de 1 a 0.05 en el primer 30%; PPO con 2,048 pasos por rollout, lote 256, 10 épocas, $\lambda_{GAE} = 0.95$, coeficiente de entropía 0.01. 100,000 decisiones por modelo.

# `evaluate.py`: métricas y benchmarks

* `preparar_fold`: ajusta el normalizador con el entrenamiento del fold y normaliza todo; con `quitar` excluye familias (ablación).
* `correr_politica`: un episodio completo sobre el tramo con `aleatorio=False`.
* `metricas` sobre el capital diario $K_d$ (cierre de cada día UTC, con el capital inicial el día anterior), $r_d = K_d/K_{d-1} - 1$, 365 días para BTC y el agente, 252 para SPY, tasa libre de riesgo cero:
    * retorno anualizado $(1+R)^{365/n}-1$; volatilidad $s(r_d)\sqrt{365}$; Sharpe $\bar r_d / s(r_d)\cdot\sqrt{365}$;
    * Sortino $\bar r_d \cdot 365 / (\sqrt{\overline{\min(r_d,0)^2}}\sqrt{365})$; MDD $\min(K/\max K - 1)$; Calmar = anualizado / |MDD|;
    * hit rate = fracción de operaciones con P&L neto positivo; rotación anual = $2\sum \text{tamaño} / \bar K / \text{años}$.
* `benchmark_btc`: compra en el open de la primera barra y vende en el último cierre, 0.125% en cada lado. `benchmark_spy`: igual con SPY diario ajustado por dividendos.
* `alfa_beta`: regresión de los retornos diarios del agente contra los del benchmark (alfa de Jensen anualizado, beta y correlación). Contra SPY se toma el capital del agente en los días hábiles de SPY.

# `main.py`: orden y protección de prueba

1. `etapa_validacion` recalcula la validación de todos los modelos guardados con el mismo código de métricas, escribe las tablas y las curvas, y guarda `seleccion_congelada.json` (configuración por algoritmo y agente final por fold).
2. `etapa_prueba` **solo lee** `seleccion_congelada.json`. El agente final de cada fold es DQN (algoritmo principal) con la semilla de mayor Sharpe en validación; además se reportan las 3 semillas de DQN y de PPO para medir dispersión. La ablación y la recompensa por paso se comparan en validación, para no usar prueba en decisiones de diseño.
3. `metrics_summary.csv` tiene una fila por fold y estrategia, y dos filas agregadas por estrategia: media y desviación estándar entre los 4 folds.

# Pruebas (`tests/test_entorno.py`)

| Prueba | Qué verifica |
|---|---|
| `test_check_env_sin_advertencias` | `check_env` de SB3 no emite ninguna advertencia |
| `test_causalidad_variables` | en 5 índices, recalcular las variables con datos hasta $i$ da el mismo vector que con la serie completa |
| `test_causalidad_entorno` | triplicar los precios después de $t$ no cambia la observación en $t$, con y sin retraso de datos (y sí cambia la de $t+1$, para que la prueba no sea trivial) |
| `test_operacion_de_referencia_take_profit` | largo con precios sintéticos: sale por take-profit en 107.6252, duración 4, bruto 762.52, costos 25.95, neto 736.57 (cuentas a mano en el docstring) |
| `test_..._stop_con_hueco_y_ambiguedad` | corto con hueco por encima del stop (llena al open de 106) y barra ambigua resuelta con cada supuesto |
| `test_retraso_datos_usa_sigma_retrasado` | con una barra de retraso el stop se calcula con $\sigma_{t-1}$ (90.6667) y sin retraso con $\sigma_t$ (95.2191) |
| `test_operacion_de_referencia_horizonte` | sin tocar barreras sale al cierre de $t+24$ con duración 24 |
| `test_identidad_contable` | capital final = inicial + $\sum$ P&L neto, y neto = bruto $-$ costos, en las 3 políticas de referencia |

# Documentos (`docs/fuente/`)

Las cifras del reporte y de la presentación no se copian a mano: `tablas.py` las lee de `artifacts/` y `construir.py` las inserta donde el texto dice `{{clave}}` o `{{tabla:nombre}}` (si falta una cifra, se detiene). `figuras_presentacion.py` redibuja algunas figuras con letra grande para las diapositivas, solo con CSV de `artifacts/`. Requiere pandoc y XeLaTeX.

# Decisiones no evidentes, en una lista

* Huecos de datos sin rellenar; ventanas por barras.
* Entrada en el open de $t+1$, no en el cierre de $t$.
* Barreras con $\sigma$ de la barra de decisión, no recalculadas durante la operación.
* Hueco más allá de la barrera: se llena al open.
* Fin de ventana = truncado (bootstrap), quiebra = terminal.
* Descuento $\gamma^\tau$ en los dos algoritmos; para PPO, la duración entra por el callback.
* Parada temprana por validación: el modelo guardado es el mejor punto de control, no el último.
* Métricas diarias para que el agente y los benchmarks se midan igual, sin importar cuántas operaciones haga el agente.
* Una hebra de torch por proceso y semillas fijas: dos corridas idénticas dan el mismo resultado (comprobado).
