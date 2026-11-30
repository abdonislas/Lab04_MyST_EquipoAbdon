# Resultados en prueba

La selección se escribió en `seleccion_congelada.json` antes de abrir prueba, y ningún resultado de prueba se usó para cambiarla (la corrida repetida por errores de código se explica en Limitaciones). Todas las cifras son con costos de 0.125% por lado. Media $\pm$ desviación estándar entre los 4 folds (`metrics_summary.csv`):

{{tabla:agregada}}

*Retorno total y anual, Sharpe y Sortino con tasa libre de riesgo cero sobre retornos diarios (365 días para BTC y el agente, 252 para SPY). Alfa: alfa de Jensen anualizado contra cada benchmark; el retorno en exceso simple contra cada benchmark también está en `metrics_summary.csv` (columnas `exceso_anual_*`). "DQN (3 sem.)" y "PPO (3 sem.)" son el promedio de las tres semillas de la configuración elegida; "agente final" es DQN con la semilla elegida en validación.*

Retorno total y Sharpe por fold:

{{tabla:folds}}

![Retorno total en prueba por fold.](artifacts/resumen_folds_test.png){width=85%}

![Fold 1 (2023).](artifacts/equity_curves_test_fold_1.png){width=49%} ![Fold 2 (2024).](artifacts/equity_curves_test_fold_2.png){width=49%}

![Fold 3 (2025).](artifacts/equity_curves_test_fold_3.png){width=49%} ![Fold 4 (2026, enero a abril).](artifacts/equity_curves_test_fold_4.png){width=49%}

Detalle del agente final por fold:

{{tabla:agente_por_fold}}

**Pregunta 5. ¿Supera a comprar y mantener BTC y al S&P 500 después de costos?** No. El agente final pierde contra BTC por más de 100 puntos porcentuales en 2023 y 2024; en 2025 y 2026, cuando BTC cayó, pierde menos que BTC ({{ag_f3_ret}} contra $-6.6\%$ y {{ag_f4_ret}} contra $-10.6\%$) solo porque casi no estuvo en el mercado; y pierde contra el S&P 500 en los cuatro folds. Su alfa de Jensen es {{ag_alfa_btc}} contra BTC y {{ag_alfa_spy}} contra SPY. **Qué mide entonces el resultado:** casi solo cuánto deja de operar. El agente está en el mercado {{ag_f1_tiempo}}, {{ag_f2_tiempo}}, {{ag_f3_tiempo}} y {{ag_f4_tiempo}} del tiempo en los folds 1 a 4; su hit rate medio ({{ag_hit_rate}}) es apenas superior al de la política aleatoria ({{alea_hit_rate}}). Comparado con quedarse plano, que es la política óptima cuando no hay ventaja, pierde. La diferencia contra el aleatorio y contra "siempre largo" es la rotación: {{ag_rotacion_anual}} veces el capital al año contra {{alea_rotacion_anual}} del aleatorio; cada rotación cuesta 0.125%.

# Variación entre folds y calidad de la selección

**Pregunta 4.** El agente final va de {{ag_f2_ret}} (fold 2) a {{ag_f4_ret}} (fold 4, cuatro meses); el promedio de las tres semillas de DQN va de {{dqn_f1_ret}} (fold 1) a {{dqn_f3_ret}} (fold 3). El agente final solo tiene retorno positivo en un fold ({{ag_f2_ret}} en 2024) y ninguna de las 12 corridas de DQN gana más de 12% en un año.

* **El fold más débil para DQN es el 1** (prueba 2023, Sharpe medio de 3 semillas {{dqn_f1_sharpe}}). Su entrenamiento (2017 a 2021) contiene los regímenes de mayor volatilidad de la muestra, su validación es el colapso de 2022 y su prueba es el alcista de baja volatilidad de 2023. Con el normalizador del fold 1, la mediana de `vol_168` en 2023 queda 0.86 IQR por debajo de la del entrenamiento y `dd_720` 0.52 por encima: el agente opera con estados que vio poco. Dos de sus tres semillas perdieron más de 25%, la tercera (la elegida) apenas operó.
* **El fold más débil para el agente final es el 4** ({{ag_f4_ret}} en cuatro meses, Sharpe {{ag_f4_sharpe}}, {{ag_f4_ops}} operaciones con hit rate {{ag_f4_hit}}). La semilla se eligió por un Sharpe de validación de 1.04 en 2025 con solo 45 operaciones; en 2026 hizo {{ag_f4_ops}} operaciones y acertó una de cada tres.
* **La selección por validación no informa sobre prueba.** Con los 24 modelos finales (4 folds, 2 algoritmos, 3 semillas) la correlación entre el Sharpe de validación y el de prueba es {{corr_val_test}}. El caso extremo es el fold 3: la semilla 1 tuvo el mejor Sharpe de validación del fold (1.69) con solo 14 operaciones en todo 2024 y en prueba hizo 2 operaciones en todo 2025. Un año de validación con decenas de operaciones es una muestra muy pequeña para distinguir habilidad de suerte; además, al conservar el mejor de 10 puntos de control, el Sharpe de validación está sesgado hacia arriba por construcción.

![Cada punto es un modelo (fold, algoritmo, semilla); el tamaño es el número de operaciones en prueba.](artifacts/validacion_vs_prueba.png){width=62%}

{{tabla:semillas}}

\clearpage

# Análisis de operaciones

## Las tres operaciones con mayor pérdida porcentual en prueba

{{tabla:peores}}

*Ordenadas por retorno neto porcentual. En dólares, la tercera mayor pérdida fue el largo del 22 de marzo de 2024 en el fold 2 (−492.63 USD, −4.07%, cerrada por stop tras 10 horas), con una posición de 12,092 USD.*

Estado del agente en el momento de cada decisión (valor de la variable y su $z$ con el normalizador del fold; $z$ está recortado a $\pm5$):

{{tabla:estado_peores}}

1. **Fold {{peor1_fold}}, {{peor1_lado}} decidido el {{peor1_decision}}.** La barra anterior cayó {{peor1_r_1}} con un rango de {{peor1_rango_1}} y volumen muy alto ($z$ = {{peor1_z_volumen_168_z}}). El agente vendió en corto después del desplome; el precio rebotó y tocó el stop ({{peor1_ret}}) en {{peor1_dur}} horas. *Por qué la tomó:* las variables de momentum de corto plazo estaban en el extremo negativo y la red, entrenada con caídas de 2018 y 2022 que siguieron cayendo, extrapoló. *Qué cambiar:* el recorte en $\pm5$ hace que una caída de 6% y una de 15% se vean iguales; hace falta un indicador de barra extrema sin recortar. En riesgo, un filtro que impida abrir en la barra siguiente a un rango mayor a $k\,\hat\sigma$: la autocorrelación negativa a 1 barra dice que justo ahí la reversión es más probable.
2. **Fold {{peor2_fold}}, {{peor2_lado}} decidido el {{peor2_decision}}.** El caso opuesto: compró cuando la última hora había caído {{peor2_r_1}} y el retorno de 24 horas seguía en {{peor2_r_24}} (venía de un rally), con volatilidad de corto plazo alta ($z$ de `vol_24` = {{peor2_vol_24_z}}); el precio siguió bajando y tocó el stop ({{peor2_ret}}) en {{peor2_dur}} horas. Que un agente venda tras un desplome (fold 1) y otro compre tras uno parecido (fold 3) muestra que no aprendieron una regla estable para barras extremas. *Qué cambiar:* lo mismo que en el caso 1 y, en la contribución, una penalización por MAE mayor en estados de volatilidad alta (este agente se entrenó con $\lambda_{mae} = 0.5$ y no bastó).
3. **Fold {{peor3_fold}}, {{peor3_lado}} decidido el {{peor3_decision}}.** Compró tras un rally: $r_{24}$ con $z$ = {{peor3_r_24_z}}, precio {{peor3_dist_sma_168}} por encima de su media semanal ($z$ = {{peor3_dist_sma_168_z}}) y deriva semanal con $t$ = {{peor3_t_mu_168}}. La barra de entrada tocó el stop en la misma hora ({{peor3_ret}}, duración {{peor3_dur}} h). *Por qué:* persecución de momentum en un estado de sobreextensión. *Qué cambiar:* el stop se fija con $\hat\sigma$ EWMA, que reacciona lento; en un estallido de volatilidad el stop queda corto respecto al rango de la barra. Escalar las barreras con el máximo entre $\hat\sigma$ y la volatilidad de 24 barras evitaría salidas en la primera hora.

## Periodo del mayor drawdown

El mayor drawdown de los agentes finales fue en el fold {{dd_fold}}: {{dd_valor}} del capital horario entre {{dd_pico}} y {{dd_fondo}}. En ese periodo BTC pasó de {{dd_btc_pico}} a {{dd_btc_fondo}} USDT ({{dd_btc_cambio}}): terminó prácticamente donde empezó, con caídas de 20% a 30% y recuperaciones en medio, después del máximo de marzo de 2024. El agente perdió un tercio del capital en un mercado que no se movió. El agente hizo casi solo largos ({{ag_f2_largos}} de {{ag_f2_ops}} operaciones en el año), muchas veces después de subidas, y cerró la mayoría por horizonte o por stop. En un rango, comprar después de subir es comprar cerca del techo; cada operación pagó 0.25% de costo y el promedio bruto no alcanzó para cubrirlo.

![Precio, entradas y capital del agente durante su mayor drawdown.](artifacts/drawdown_test_fold_{{dd_fold}}.png){width=92%}

## Correlación con BTC

Correlación diaria entre los retornos del agente final y los de BTC: {{ag_f1_corr}}, {{ag_f2_corr}}, {{ag_f3_corr}} y {{ag_f4_corr}} en los folds 1 a 4 (media {{ag_correlacion_btc}}; beta media {{ag_beta_btc}}). En el fold 2 la correlación de {{ag_f2_corr}} con {{ag_f2_largos}} largos de {{ag_f2_ops}} operaciones dice que ese agente es **una posición larga filtrada**: entra largo un {{ag_f2_tiempo}} del tiempo y paga costos cada vez. En los demás folds la correlación es baja porque el agente casi no está en el mercado, no porque tenga una fuente de retorno distinta.

\clearpage

# Sensibilidad a los supuestos

**Pregunta 6.** Los mismos modelos reevaluados en prueba sin reentrenar. "DQN": media de los 12 modelos DQN (4 folds $\times$ 3 semillas); "Finales": media de los 4 agentes finales; "Referencias": política aleatoria (5 semillas) y siempre largo, que operan mucho más y sirven para medir la ambigüedad intrabarra:

{{tabla:sensibilidad}}

* **Resolución intrabarra.** Ninguna operación de prueba fue ambigua: ni las {{sens_base_ops}} de los modelos DQN ni las {{sens_bases_ops}} del aleatorio y de siempre largo. El resultado es idéntico con el supuesto contrario. La razón es de diseño: el stop está a $1\,\hat\sigma\sqrt{24}$ y el take-profit a $1.5\,\hat\sigma\sqrt{24}$, juntos unos 6% de rango, y una sola barra horaria rara vez recorre eso. Con barreras 4 veces más estrechas (0.25 y 0.375) la ambigüedad sube a 1.4% de las operaciones en entrenamiento:

{{tabla:barreras}}

* **Una barra de retraso en los datos.** El agente decide con la barra $t-1$ y opera en el open de $t+1$; las barreras también usan la volatilidad de $t-1$. El Sharpe medio pasa de {{sens_base_sharpe}} a {{sens_retraso_sharpe}} y el retorno medio de {{sens_base_ret}} a {{sens_retraso_ret}}. Modelo por modelo, el retorno cambia en promedio −2.8 puntos con desviación de 8.4 (error estándar 2.4), así que el efecto no se distingue de cero. Si las variables tuvieran poder predictivo a una hora, atrasarlas lo destruiría; que no pase nada es evidencia adicional de que no lo tienen.
* **Costo.** Con 0.175% por lado (0.05% de deslizamiento adicional) el retorno medio pasa de {{sens_base_ret}} a {{sens_costo_ret}}.

# Ablación y segundo algoritmo

**Pregunta 7.** DQN con la configuración elegida, quitando una familia de variables a la vez, 3 semillas por fold. Se compara en validación para no usar prueba en una decisión de diseño:

{{tabla:ablacion}}

![Sharpe de validación por variante y fold.](artifacts/ablacion_validacion.png){width=80%}

* La desviación del Sharpe entre las 12 corridas de cada variante es de alrededor de {{abl_desv}}, así que el error estándar de cada media es de 0.2. **Ninguna familia cambia el resultado más allá del ruido de semillas.**
* Quitar momentum ({{abl_sin_momentum}}) o calendario ({{abl_sin_calendario}}) sube el Sharpe medio respecto a la base ({{abl_base}}); es consistente con su información mutua casi nula en entrenamiento: agregan dimensiones con las que la red puede sobreajustar. Quitar volumen lo baja ({{abl_sin_volumen}}). Con el ruido medido, ninguna de estas diferencias justifica cambiar el estado después de haber visto prueba; quedan como recomendación para una siguiente iteración.
* **DQN contra PPO.** DQN es mejor en validación (Sharpe medio de los 12 modelos {{dqn_sharpe_val_media}} contra {{ppo_sharpe_val_media}}) y en prueba ({{dqn_sharpe_test_media}} contra {{ppo_sharpe_test_media}}; retorno medio {{dqn_retorno_total}} contra {{ppo_retorno_total}}). Con 100,000 decisiones, el replay de DQN reutiliza muchas veces cada operación observada, mientras que PPO usa cada rollout pocas épocas y explora con una política estocástica con bono de entropía, que en este problema significa operar más y pagar más costo.

**Pregunta 3. Contribución terminal contra por paso.** La contribución es terminal. Con log retornos, la versión por paso (suma de los cambios del log del capital marcado a mercado durante la posición) es casi la misma cantidad, porque la suma es telescópica; solo difiere en que cada cambio se descuenta según el momento de la operación en que ocurre. Ese descuento pesa menos el final de la operación, que es donde caen el costo de salida y los stops; la versión por paso hace que operar parezca un poco mejor de lo que es. Experimento (DQN, misma configuración, 12 corridas): por paso da Sharpe de validación {{abl_recompensa_paso}} con {{abl_ops_paso}} operaciones medias, contra {{abl_base}} con {{abl_ops_base}} de la terminal. La dirección coincide con el argumento (más operaciones, menos Sharpe) aunque la diferencia está dentro del ruido. La alternativa de fondo, una formulación de Markov que decide en cada barra con recompensa marcada a mercado, habría inducido algo peor: el agente podría cerrar y reabrir por ruido, y cada cierre cuesta 0.125%.

# Análisis de fallas de producción

* **Supuestos de ejecución.** El simulador llena la entrada en el open de la barra siguiente y la salida exactamente en el nivel del stop o del take-profit (o al open si hay hueco), sin deslizamiento, sin impacto y sin rechazo. En la realidad, un stop es una orden de mercado que se dispara al tocar el nivel y se llena en el siguiente precio disponible, que en una caída rápida está por debajo; dos de las tres peores operaciones de prueba se abrieron justo después de barras con rango de 5% a 7%, y la tercera tocó el stop en su primera hora: es donde ese deslizamiento es mayor. A 10,000 USD el tamaño es irrelevante frente a un volumen mediano de 46 a 61 millones de USD por hora en 2025 y 2026; con 0.05% de deslizamiento por lado el retorno medio baja de {{sens_base_ret}} a {{sens_costo_ret}}. Además, desde el 19 de abril de 2025 el archivo no trae la barra de 00:00 UTC casi ningún día (687 horas faltantes en 2025 y 300 en 2026): en esas horas el simulador no ve el rango y puede no detectar un stop que se tocó y se recuperó dentro de la hora faltante.
* **Latencia.** Con 2 segundos de inferencia el precio de llenado se mueve en promedio $\sigma_h\sqrt{2/3600} = 0.49\% \times 0.024 \approx 0.012\%$ (volatilidad horaria de 2025), una décima del costo por lado: la latencia de inferencia no es el problema. Si la fuente de datos se retrasa una barra, el agente decide con información de hace dos horas: medido arriba, no cambia el Sharpe medio porque no había ventaja que perder.
* **Capacidad y saturación.** Una estrategia sin ventaja no tiene capacidad que saturar. Si la tuviera, sus señales (retornos, volatilidad y medias móviles de OHLCV público) son las primeras que cualquier fondo cuantitativo prueba; con 50 fondos operando lo mismo, las entradas ocurrirían en los mismos opens, empeorarían los precios de llenado y la ventaja, si es menor que el costo de ida y vuelta, desaparecería. Del otro lado están creadores de mercado y operadores de alta frecuencia que cobran el diferencial y las comisiones; operan con el agente porque cada operación del agente les paga, en promedio, 0.25% de ida y vuelta.
* **Cambio de régimen.** Un año como 2018 o 2022 (bajista y de alta volatilidad) movería sobre todo las variables de **nivel**: `vol_168`, `sigma_ewma`, `parkinson_24`, `dist_sma_720` y `dd_720`. Son las de mayor información mutua en entrenamiento, pero esa información es en buena parte identificación del régimen (la autocorrelación a 24 barras de `vol_168`, `dist_sma_720` y `dd_720` es de 0.95 a 0.97 y KPSS rechaza su estacionariedad). Ya se vio en los folds: la mediana normalizada de `vol_168` fue $-0.86$ en la prueba del fold 1 y $-0.87$ en la validación del fold 2. Las variables de retorno ($r_1$ a $r_{24}$) tienen medianas cercanas a 0 en todos los tramos y serían las más estables. Un régimen ausente del entrenamiento (por ejemplo, volatilidad de 20% anual o un desplome de 50% en un día) pondría varias variables en el recorte de $\pm5$ al mismo tiempo, donde la red no tiene datos.

# Respuestas breves a las preguntas de análisis

1. **Regímenes:** 12 tramos en el entrenamiento más largo; seis muy distintos en la tabla de la sección de datos (de $-77\%$ a $+1{,}225\%$, volatilidad de 48% a 143%).
2. **Estado de información:** retornos y distancias en log porque el log precio no es estacionario; volatilidad porque $|r|$ persiste (0.30, 0.21 y 0.13 a 1, 24 y 168 barras) y predice el tamaño del movimiento; momentum corto por la autocorrelación negativa a 1 barra. Alternativa rechazada: ventana de precios normalizados.
3. **Contribución:** terminal; la por paso descuenta más el final de la operación y empuja a operar más ({{abl_ops_paso}} contra {{abl_ops_base}} operaciones en validación).
4. **Variación entre folds:** ninguno gana con margen y la validación no predice prueba (correlación {{corr_val_test}}); el más débil es el 1 para DQN (cambio de volatilidad) y el 4 para el agente final (selección por un Sharpe de validación ruidoso).
5. **Benchmarks:** no los supera; el resultado mide cuánto deja de operar.
6. **Sensibilidad:** nula al supuesto intrabarra (0 operaciones ambiguas); no distinguible de cero al retraso de una barra (no hay señal que retrasar); moderada al costo.
7. **Ablación y algoritmos:** ninguna familia se distingue del ruido de semillas; DQN supera a PPO en validación y en prueba.

# Limitaciones

* **La exploración en validación fue corta.** Solo se buscaron la tasa de aprendizaje y $\lambda_{mae}$ (4 configuraciones por algoritmo, con una semilla). El horizonte, las barreras ($k_{sl}$, $k_{tp}$), las familias del estado y la red de $[64, 64]$ se fijaron con datos de entrenamiento y no se compararon en validación antes de abrir prueba. La ablación sí se hizo en validación, pero sus diferencias (por ejemplo, quitar calendario) no se aplicaron porque ya se había visto prueba.
* **La selección premia la suerte.** Se conserva el mejor de 10 puntos de control y el agente final es la semilla con mejor validación: el Sharpe de validación está sesgado hacia arriba y no predice prueba (correlación {{corr_val_test}}). Un paso de guardado común, el promedio de semillas como criterio y un mínimo de operaciones son las mejoras más directas; no se aplicaron porque se identificaron después de ver prueba.
* Un año de validación contiene un solo régimen; 100,000 decisiones por modelo.
* **La prueba se abrió en dos corridas completas.** La primera ya incluía la prueba. Después se corrigieron dos errores de código: la definición del capital diario cambió a mitad del entrenamiento (unos modelos se midieron sin el primer día y otros con él), y el bootstrap de PPO en episodios truncados usaba $\gamma$ fijo en lugar de $\gamma^\tau$. La segunda corrida repitió la misma rejilla, las mismas semillas y la misma regla de selección. Los modelos DQN, su configuración y la semilla del agente final salieron idénticos, así que el resultado del agente final ({{ag_retorno_total}}) es el de la primera evaluación. PPO se reentrenó con la corrección; con la misma regla, su configuración elegida cambió en los folds 3 y 4 y su retorno medio en prueba pasó de −17.9% a {{ppo_retorno_total}}. Las reevaluaciones posteriores de la prueba solo agregaron columnas y figuras y dan cifras idénticas, con una excepción: en el escenario de una barra de retraso, las barreras usaban la volatilidad de $t$ en lugar de la de $t-1$; se corrigió y solo cambió esa fila de la sensibilidad (antes, el Sharpe medio de DQN con retraso era −0.47 y el retorno −11.2%).

# Apéndice: búsqueda de hiperparámetros (validación, semilla 0)

{{tabla:busqueda}}
