# Lab04_MyST_EquipoN — Agente de RL Semi-Markov para BTCUSDT (1h)

**Curso:** Microestructuras y Sistemas de Trading — ITESO
**Entrega:** Laboratorio 04 · Módulo 4 (Reinforcement Learning)

## Integrantes

| Nombre | Rol |
|---|---|
| Abdon Islas Leon | Formulación matemática, implementación del entorno y entrenamiento, análisis cuantitativo, documentación y exposición |

> *Nota:* Sustituir `EquipoN` por el número de equipo asignado en clase.

---

## Nivel de alcance

Implementación completa de todos los requerimientos técnicos y analíticos del laboratorio:

* **Formulación secuencial en el marco de Powell:** descomposición explícita del estado $S_n = (R_n, I_n, B_n)$ con 22 variables causales, acción $x_n \in \{0, +1, -1\}$ evaluada únicamente sin posición abierta (cero acciones inválidas por construcción), transición determinista sobre trayectorias históricas, función de contribución con costos de `0.125%` por lado y descuento por tiempo reloj $\gamma^{t_n}$. Cada elección de diseño incluye su justificación empírica en entrenamiento y la alternativa descartada (`docs/reporte.pdf`).
* **Simulador Gymnasium semi-Markov:** ejecución en el *open* de $t+1$ y gestor automático de salida por *stop-loss*, *take-profit*, horizonte máximo de 24 horas o fin de muestra, con resolución conservadora de ambigüedad intrabarra (*stop-loss* primero) cuantificada experimentalmente.
* **Corrección de descuento semi-Markov ($\gamma^\tau$) en dos algoritmos de Stable-Baselines3:** `BufferSemiMarkov` para DQN y cálculo de GAE en `RolloutSemiMarkov` para PPO.
* **Evaluación walk-forward expansiva en 4 folds:** normalización robusta ajustada exclusivamente sobre `train` en cada fold (`mediana` e `IQR / 1.349`, recorte en $\pm 5$), búsqueda de hiperparámetros en validación, evaluación multasemilla (3 semillas por configuración seleccionada) y selección congelada antes de evaluar en prueba.
* **Validación, ablación y análisis de producción:** verificación previa con `pytest` (8 pruebas unitarias) y líneas base con costos, comparación contra *Buy & Hold* BTCUSDT y S&P 500 (`SPY`), ablación por familias de variables, contraste de contribución terminal vs. por paso, sensibilidad a supuestos y análisis de fallas en producción (`docs/reporte.pdf` y `docs/presentacion.pdf`).

---

## Resumen de resultados en prueba

Media ± desviación estándar entre los 4 folds de prueba, incluyendo costos de transacción de `0.125%` por lado (`artifacts/metrics_summary.csv`):

| Estrategia | Retorno total | Sharpe anualizado | Max Drawdown | Operaciones / fold |
|---|---:|---:|---:|---:|
| **Agente final (DQN, semilla elegida en val.)** | **−3.7% ± 4.5%** | **−0.65 ± 1.00** | **−16.0% ± 12.4%** | **52** |
| DQN (media de 3 semillas) | −10.2% ± 9.7% | −0.54 ± 0.41 | −24.2% ± 15.4% | 94 |
| PPO (media de 3 semillas) | −21.1% ± 13.8% | −1.40 ± 0.82 | −29.0% ± 8.0% | 117 |
| Buy & Hold BTCUSDT | +64.6% ± 85.7% | 0.93 ± 1.32 | −28.3% ± 6.7% | — |
| Buy & Hold S&P 500 (SPY) | +18.1% ± 9.7% | 1.42 ± 0.47 | −11.5% ± 4.9% | — |
| Siempre largo (con barreras y costos) | −43.3% ± 23.4% | −1.61 ± 1.26 | −57.5% ± 15.6% | 384 |
| Aleatorio (media de 5 semillas) | −53.4% ± 21.3% | −2.13 ± 0.60 | −61.5% ± 16.8% | 452 |
| Siempre plano | 0.0% ± 0.0% | 0.00 ± 0.00 | 0.0% ± 0.0% | 0 |

**Hallazgo principal:** con velas horarias públicas y costos de `0.25%` de ida y vuelta, el agente no obtiene alfa positivo frente a *Buy & Hold* BTC ni frente al S&P 500; sin embargo, supera ampliamente a las políticas aleatoria y siempre comprada porque aprende a restringir su rotación (`123x` anual frente a `907x` del azar). El Sharpe de validación no predice el desempeño fuera de muestra ($\rho = -0.01$ en los 24 modelos evaluados).

---

## Requisitos e instalación

Se requiere **Python 3.13**. Desde la raíz del repositorio:

```bash
python -m venv .venv
# En Windows:
.venv\Scripts\activate
# En Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Las versiones exactas del entorno (`stable-baselines3==2.9.2`, `gymnasium==1.4.0`, `torch==2.15.0`, `numpy==2.5.3`, `pandas==3.0.5`) están fijadas en `requirements.txt` y quedan registradas automáticamente en cada `meta.json` y en `artifacts/metadatos_corrida.json`.

---

## Instrucciones de reproducción

Para ejecutar el pipeline completo de principio a fin con semillas fijas y generar todos los artefactos obligatorios:

```bash
python main.py
```

* **Semillas fijas y determinismo:** semillas `0, 1, 2` para entrenamiento RL, semillas `0..4` para la línea base aleatoria, semilla `0` para información mutua y `torch.set_num_threads(1)` por proceso.
* **Reanudación y tiempos:** el entrenamiento completo de los 132 modelos (`100,000` decisiones cada uno) toma ~86 minutos con 2 procesos en paralelo. Si los modelos ya existen en `artifacts/modelos/`, el script los reutiliza automáticamente; para reentrenar desde cero basta eliminar `artifacts/modelos/`.

Comandos útiles por etapa:

```bash
python -m pytest -q tests                     # Ejecuta las 8 pruebas obligatorias y de consistencia
python main.py --etapas datos                 # EDA, análisis causal de variables, check_env y líneas base (~3 min)
python main.py --etapas entrenamiento         # Entrena únicamente las corridas faltantes en artifacts/modelos/
python main.py --etapas validacion,prueba     # Recalcula tablas, métricas y gráficas usando modelos guardados (~3 min)
python docs/fuente/construir.py               # Compila docs/reporte.pdf, walkthrough.pdf y presentacion.pdf (Pandoc + XeLaTeX)
```

---

## Estructura del repositorio

```text
Lab04_MyST_EquipoN/
├── README.md
├── requirements.txt             # Dependencias con versiones exactas fijadas
├── .gitignore
├── main.py                      # Punto de entrada único del pipeline reproducible
├── code/
│   ├── data.py                  # Limpieza OHLCV, features causales, splits walk-forward, normalizador y EDA
│   ├── env.py                   # Entorno Gymnasium semi-Markov (EntornoBTC) y gestor de posiciones
│   ├── reward.py                # Funciones de contribución (terminal y por paso) y penalización MAE
│   ├── train.py                 # DQN y PPO con descuento gamma^tau, parada temprana, rejilla y ablación
│   ├── evaluate.py              # Métricas financieras, benchmarks (BTC y SPY), alfa/beta y bitácoras
│   └── plots.py                 # Generación de visualizaciones de entrenamiento, capital y diagnóstico
├── data/
│   ├── Binance_BTCUSDT_1h.csv   # Serie horaria BTCUSDT provista en el curso
│   └── spy_diario.csv           # Serie diaria ajustada de SPY para benchmark bursátil
├── artifacts/                   # Todos los CSV, PNG, JSON, PDF de EDA y modelos generados por main.py
├── tests/
│   ├── conftest.py
│   └── test_entorno.py          # 8 pruebas: check_env, causalidad, operaciones a mano, retraso e identidad contable
└── docs/
    ├── reporte.pdf              # Reporte ejecutivo completo
    ├── walkthrough.pdf          # Documento de recorrido del código y decisiones de implementación
    ├── presentacion.pdf         # Presentación ejecutiva (12 diapositivas de contenido + portada y cierre)
    └── fuente/                  # Fuentes en Markdown/LaTeX y scripts de compilación automática de cifras
```

---

## Artefactos principales en `artifacts/`

| Archivo | Descripción |
|---|---|
| `btcusdt_eda.pdf` | Análisis exploratorio sobre entrenamiento: regímenes, colas, ACF, ADF/KPSS, volatilidad y huecos horarios. |
| `feature_analysis_fold_{1..4}.csv` | Correlaciones, información mutua, ACF y estacionariedad por variable calculadas solo en `train`. |
| `lineas_base_validacion.csv` | Verificación previa al entrenamiento de políticas triviales con costos (falla si el azar gana dinero). |
| `training_curves_fold_{1..4}.png` | Recompensa por episodio y Sharpe en validación por punto de control con hitos del entrenamiento. |
| `validation_results_fold_{1..4}.csv` | Resultados completos en validación (rejilla, semillas, recompensa por paso y ablación). |
| `seleccion_congelada.json` | Hiperparámetros y semilla ganadora congelados por fold antes de evaluar en prueba. |
| `equity_curves_test_fold_{1..4}.png` | Curvas de capital en prueba frente a *Buy & Hold* BTCUSDT y S&P 500. |
| `trade_log_fold_{1..4}.csv` | Bitácora detallada operación por operación del agente final en prueba. |
| `metrics_summary.csv` | Resumen de todas las métricas exigidas por fold, más media y desviación estándar agregadas. |
| `peores_operaciones_test.csv` | Las 3 mayores pérdidas porcentuales en prueba junto con su vector de estado al decidir. |
| `drawdown_test_fold_{1..4}.png` | Precio, exposición y curva de capital durante el peor drawdown de cada fold. |
| `sensibilidad_test.csv` | Impacto de resolución intrabarra opuesta, retraso de 1 barra y aumento de costos. |
| `ablacion_validacion.csv` / `.png` | Efecto de retirar cada familia de variables y de usar recompensa por paso. |
| `comparacion_algoritmos.csv` / `validacion_vs_prueba.png` | Contraste DQN vs. PPO y dispersión Sharpe validación vs. prueba ($\rho = -0.01$). |

---

## Uso de herramientas de IA

Se utilizaron asistentes de IA de forma puntual como apoyo en tareas específicas:

* **Claude (Anthropic):** apoyo en refactorización de funciones auxiliares, generación de pruebas unitarias base y formato de scripts para tablas y figuras.
* **Gemini (Google):** revisión del proyecto, ajustes visuales en gráficas (`code/plots.py`) y maquetación LaTeX de `docs/presentacion.pdf`.

El diseño de la formulación en el marco de Powell, las decisiones metodológicas, la ejecución experimental, la verificación numérica de los artefactos y la interpretación financiera fueron realizados y validados por el autor, quien asume la responsabilidad total sobre el código y los resultados entregados.