---
title: "Laboratorio 04: agente de RL semi-Markov para BTCUSDT horario"
subtitle: "Reporte ejecutivo · Microestructuras y Sistemas de Trading, ITESO"
author: "Abdon (Lab04_MyST_EquipoN)"
lang: es
geometry: margin=2cm
fontsize: 10pt
mainfont: "DejaVu Serif"
monofont: "DejaVu Sans Mono"
colorlinks: true
toc: true
toc-depth: 1
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{longtable}
  - \renewcommand{\arraystretch}{1.15}
  - \usepackage{etoolbox}
  - \AtBeginEnvironment{longtable}{\footnotesize}
---

# Resumen ejecutivo

Se diseñó un entorno semi-Markov para operar BTCUSDT con datos horarios: el agente decide solo cuando no tiene posición (esperar una hora, abrir largo o abrir corto con todo el capital) y un gestor cierra cada posición por stop-loss, take-profit, horizonte de 24 horas o fin de datos. La contribución es el log del retorno neto de cada operación, con 0.125% de costo por lado, pagada al cierre, menos una penalización opcional por la máxima excursión adversa. DQN y PPO de Stable-Baselines3 se entrenaron con el descuento $\gamma^\tau$ que corresponde a la duración real de cada transición, en el walk-forward de 4 folds del laboratorio, con búsqueda de hiperparámetros en validación, 3 semillas y la selección congelada antes de abrir prueba.

**Resultado.** El agente no supera a ningún benchmark después de costos. Media de los 4 folds de prueba: agente final {{ag_retorno_total}} de retorno total (Sharpe {{ag_sharpe}}); comprar y mantener BTC {{btc_retorno_total}} (Sharpe {{btc_sharpe}}); S&P 500 {{spy_retorno_total}} (Sharpe {{spy_sharpe}}). Sí supera con amplitud a la política aleatoria ({{alea_retorno_total}}) y a abrir largos en cada oportunidad ({{largo_retorno_total}}), pero no a quedarse plano (0%). Lo que el agente aprendió es a operar poco, no a anticipar la dirección del precio.

**Por qué.** (1) La información disponible casi no tiene contenido direccional: en entrenamiento, ninguna de las 19 variables tiene correlación mayor a 0.05 con el retorno de las 24 horas siguientes, mientras que el costo de ida y vuelta (0.25%) es 8.6% del movimiento absoluto medio a ese horizonte. (2) La selección en validación es muy ruidosa: la correlación entre el Sharpe de validación y el de prueba de los 24 modelos finales es {{corr_val_test}}. (3) Atrasar los datos una barra no cambia el Sharpe medio ({{sens_base_sharpe}} contra {{sens_retraso_sharpe}}) y mueve el retorno menos que el ruido entre semillas: no hay ventaja que la latencia pueda destruir.

**Advertencia obligatoria.** El simulador modela la política y supone que el resto del sistema es gratuito, instantáneo y perfecto: llena al open de la barra siguiente y en el nivel exacto de las barreras, sin impacto ni rechazo de órdenes. La sección de fallas de producción mide esa distancia: 0.05% más de costo por lado baja el retorno medio de DQN de {{sens_base_ret}} a {{sens_costo_ret}}; 2 segundos de latencia equivalen a un movimiento típico de 0.012%, una décima del costo por lado; el supuesto intrabarra no afecta ninguna operación de prueba. Con supuestos favorables el agente ya pierde; en operación real perdería más.

**Sobre la prueba.** El pipeline se corrió completo dos veces por dos errores de código, y la selección del agente final no cambió: su resultado es el de la primera evaluación. El detalle está en Limitaciones.
