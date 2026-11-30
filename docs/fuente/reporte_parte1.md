# Datos y regímenes

**Datos.** BTCUSDT horario de Binance, 2017-08-17 04:00 a 2026-04-26 23:00. El archivo publicado trae 75,588 filas (los lineamientos mencionan 75,558; se usó el archivo tal como se publicó); tras quitar 506 duplicadas (las mismas horas repetidas con la marca de tiempo en microsegundos, entre el 12 de febrero y el 11 de marzo de 2025) quedan 75,082 barras. Faltan 1,114 horas repartidas en 376 huecos (el mayor, 146 horas). Los huecos **no se rellenan**: rellenar inventaría precios a los que nadie pudo operar. Las ventanas de las variables cuentan barras, no horas de reloj. El único dato externo es SPY diario ajustado por dividendos, usado solo como benchmark.

**Pregunta 1. Regímenes del entrenamiento.** Con un zigzag de 50% sobre el cierre diario del entrenamiento más largo (2017-08 a 2024-12) aparecen 12 tramos (6 alcistas y 6 bajistas). Seis de ellos, con perfiles muy distintos:

| Régimen (tramo del zigzag) | Fechas | Días | Retorno | Vol. anual | Máx. drawdown |
|-------------------------------------|---------------------------|------:|-----------:|---------:|------------:|
| Colapso tras la burbuja de 2017 | 2017-12-16 a 2018-02-05 | 51 | $-64\%$ | 143% | $-64\%$ |
| Mercado bajista 2018 | 2018-03-04 a 2018-12-15 | 286 | $-72\%$ | 69% | $-72\%$ |
| Caída hasta el choque COVID | 2019-06-26 a 2020-03-12 | 260 | $-63\%$ | 91% | $-63\%$ |
| Ciclo alcista 2020-21 | 2020-03-12 a 2021-04-13 | 397 | $+1{,}225\%$ | 71% | $-25\%$ |
| Mercado bajista 2022 | 2021-11-08 a 2022-11-21 | 378 | $-77\%$ | 67% | $-77\%$ |
| Alcista de baja volatilidad 2023-24 | 2022-11-21 a 2024-12-31 | 771 | $+493\%$ | 48% | $-26\%$ |

(Tabla completa en `artifacts/btcusdt_eda.pdf`.) Dos hechos importan para el diseño: la volatilidad del último régimen es casi la mitad de la de 2017-2018, y el fold 1 se valida en 2022, el único año del protocolo que es un régimen bajista completo.

**Propiedades de los retornos (entrenamiento de cada fold).** Media horaria de 0.3 a 0.6 puntos base contra una desviación de 0.82% a 0.95%: la deriva es dos órdenes de magnitud menor que el ruido. Curtosis de 30 a 34 y asimetría de $-0.45$ a $-0.48$ (colas gruesas, sobre todo a la baja). Autocorrelación de los retornos a 1 barra de $-0.044$ a $-0.052$ (reversión de muy corto plazo) y del valor absoluto de 0.30 a 1 barra, 0.21 a 24 y 0.13 a 168 (la volatilidad persiste por semanas). El log del precio no rechaza raíz unitaria (ADF) y sí rechaza estacionariedad (KPSS) en los cuatro folds; los retornos y las distancias a medias móviles rechazan raíz unitaria.

# Formulación del problema de decisión secuencial (Powell)

## Épocas de decisión

El agente decide **solo cuando no tiene posición**, al cierre de una barra. Si abre una posición, el gestor la administra sin intervención del agente hasta que se cierra; la siguiente decisión ocurre al cierre de la barra de salida. El tiempo entre decisiones, $\tau_n$, es endógeno: 1 barra si espera, de 1 a $H$ barras si opera. Indexamos por la época $n$ con tiempo de reloj $t_n$, $t_{n+1} = t_n + \tau_n$.

## Variables de estado $S_n = (R_n, I_n, B_n)$

**Físico (recursos) $R_n$.** Posición $p \in \{-1, 0, +1\}$, precio de entrada $P^{e}$, tiempo en posición $h$, capital $K_n$ (efectivo, todo invertido cuando hay posición), máximo histórico del capital $K^{max}_n$, resultado neto de la última operación $\rho_n$ y barras desde la última operación $m_n$. En una época de decisión siempre $p = 0$ (y $P^e$, $h$ no existen), por lo que el vector que observa el agente incluye solo $\log(K_n/K^{max}_n)$, $\rho_n$ y $\log(1+m_n)$; $p$, $P^e$ y $h$ viven dentro de la transición mientras la posición está abierta.

**Información $I_n$.** Variables de mercado de la barra $t_n$ (o $t_n - 1$ en el experimento de retraso), todas causales y normalizadas con mediana y escala robusta del entrenamiento del fold: momentum ($r_1, r_6, r_{24}, r_{168}$), volatilidad (desviación de 24 y 168 barras, su razón, Parkinson de 24 y rango de la barra), tendencia (distancia del log precio a las medias de 168 y 720 barras, caída desde el máximo de 720), volumen ($z$ del log volumen contra 168 barras) y calendario (hora y día en seno y coseno). Además, el gestor usa los precios OHLC de las barras siguientes, que el agente no ve.

**Creencia $B_n$.** Dos estimadores con su incertidumbre: la deriva de la última semana expresada como estadístico $t$, $\hat\mu_{168}/(\hat s_{168}/\sqrt{168})$, y la volatilidad EWMA $\hat\sigma_n = \sqrt{\text{EWMA}_{0.97}(r^2)}$. $\hat\sigma_n$ entra al estado y también fija el tamaño de las barreras.

## Variables de decisión

$x_n \in \mathcal{X} = \{0: \text{esperar 1 barra},\ 1: \text{abrir largo},\ 2: \text{abrir corto}\}$, con tamaño igual a todo el capital, sin apalancamiento. **Acciones inválidas:** no existen por construcción. Como el agente solo decide plano, "cerrar", "aumentar" o "abrir en el lado contrario" nunca están disponibles; no hace falta enmascarar ni penalizar. La política es $X^\pi(S_n)$, una red neuronal (DQN o PPO).

## Información exógena

$W_{n+1}$ son las barras OHLCV de $t_n + 1$ a $t_{n+1}$: la trayectoria de precios que decide si se toca stop o take-profit, el cierre de salida y las nuevas variables de mercado. No hay otro participante modelado: se supone que el mercado llena las órdenes sin impacto.

## Función de transición $S_{n+1} = S^M(S_n, x_n, W_{n+1})$

* Si $x_n = 0$: $t_{n+1} = t_n + 1$, $K_{n+1} = K_n$, $m_{n+1} = m_n + 1$.
* Si $x_n \in \{1,2\}$, con $\ell = +1$ (largo) o $-1$ (corto):
    1. Entrada en $P^e = O_{t_n+1}$ (open de la barra siguiente a la decisión).
    2. Barreras: $d = \hat\sigma_n\sqrt{H}$, $\text{SL} = P^e e^{-\ell k_{sl} d}$, $\text{TP} = P^e e^{+\ell k_{tp} d}$, con $H = 24$, $k_{sl} = 1$, $k_{tp} = 1.5$.
    3. Para $j = t_n+1, \dots, t_n+H$, el primero de estos eventos cierra la posición: (a) la barra abre más allá de una barrera (hueco): sale al open; (b) el rango $[L_j, H_j]$ toca una barrera: sale en el nivel; (c) si toca las dos en la misma barra, **supuesto conservador: el stop se ejecutó primero**; (d) si no hubo evento, sale al cierre de $t_n+H$ (horizonte) o al último cierre disponible si se acaban los datos (cierre). No hay acción explícita de cierre.
    4. Con $q = P^{s}/P^{e}$: $\text{neto} = \ell(q-1) - c(1+q)$, $c = 0.125\%$ por lado (el costo de salida se cobra sobre el nocional de salida). $K_{n+1} = K_n(1+\text{neto})$, $K^{max}_{n+1} = \max(K^{max}_n, K_{n+1})$, $\rho_{n+1} = \text{neto}$, $m_{n+1} = 0$.
    5. $\tau_n = j - t_n$ y $t_{n+1} = j$.
* Las variables de información y creencia se recalculan con los datos hasta $t_{n+1}$.

## Función de contribución

$$C(S_n, x_n, W_{n+1}) = 100\left[\log(1 + \text{neto}_n) - \lambda_{mae}\,\text{MAE}_n\right]\ \text{si opera}, \qquad 0\ \text{si espera},$$

donde $\text{MAE}_n = \max\left(0, -\min_{t_n < j \le t_{n+1}} \ell(C_j/P^e - 1)\right)$ es la máxima excursión adversa y $\lambda_{mae} \in \{0, 0.5\}$ se elige en validación. Es **terminal**: se paga una vez, al cierre, en la transición que abrió la posición. Los costos están dentro de $\text{neto}$. El factor 100 solo pone la recompensa en escala de orden 1.

### Modos de falla de la contribución (trampas de la sección 3.4)

| Trampa | Qué se hizo | Lo que queda sin resolver |
|---|---|---|
| El P&L bruto premia el riesgo apalancado | Contribución sobre el retorno **neto** (costos dentro), en logaritmo y sin apalancamiento: siempre todo el capital, una posición a la vez. El log castiga más una pérdida que una ganancia del mismo tamaño ($\log 0.5 = -0.69$ contra $\log 1.5 = +0.41$) | Ninguna para el apalancamiento, porque el agente no puede elegir tamaño |
| El Sharpe por episodio no es markoviano | No se usa como recompensa: cada operación recibe su contribución en la transición que la abrió. El Sharpe solo se usa para seleccionar en validación y para reportar | La selección por Sharpe de validación resultó ruidosa (sección de variación entre folds) |
| Los log retornos por paso ignoran el drawdown | Dentro de cada operación, $\lambda\,\text{MAE}$ castiga la peor pérdida no realizada; la caída del capital desde su máximo entra al estado | No se castiga el drawdown **entre** operaciones (una racha de pérdidas pesa solo la suma de sus logs); el MAE se mide con cierres horarios, no con mínimos dentro de la hora |
| Los coeficientes de moldeo son hiperparámetros | $\lambda_{mae}$ se eligió en validación entre $\{0, 0.5\}$: DQN eligió 0 en los folds 1 y 2 y 0.5 en los folds 3 y 4; PPO, 0.5 en los cuatro. La escala $\times 100$ multiplica todas las recompensas por la misma constante y no cambia la política óptima | Solo se probaron dos valores de $\lambda$ |

## Función objetivo

$$\max_\pi\ \mathbb{E}\left[\sum_{n \ge 0} \gamma^{t_n} C\left(S_n, X^\pi(S_n), W_{n+1}\right) \,\middle|\, S_0\right], \qquad \gamma = 0.999 \text{ por barra}.$$

El descuento se aplica por tiempo de reloj, no por decisión: entre dos decisiones el factor es $\gamma^{\tau_n}$. Sin $\lambda_{mae}$ y con $\gamma \to 1$, el objetivo es maximizar el log del capital final (crecimiento geométrico). La ecuación de Bellman correspondiente, que es la que se entrena, es
$$Q(s, x) = \mathbb{E}\left[C + \gamma^{\tau}\max_{x'} Q(s', x')\right].$$

## Episodio

El mercado no cierra, así que el episodio es una elección. **Entrenamiento:** ventanas de 720 barras (30 días) con inicio al azar dentro del entrenamiento del fold; al terminar la ventana el episodio se **trunca** (límite de tiempo, con bootstrap del valor) y solo **termina** si el capital llega a cero. **Evaluación:** un episodio que recorre todo el tramo de validación o de prueba, sin reinicios. **Qué se pierde:** dependencias de más de 30 días (el capital y su drawdown se reinician cada ventana, así que el agente no aprende a administrar una racha de pérdidas de varios meses) y la secuencia real de regímenes. **Alternativa rechazada:** un solo episodio con todo el entrenamiento (38,000 a 64,000 barras): son 1 a 2 episodios por entrenamiento de 100,000 decisiones, siempre en el mismo orden cronológico, y el agente vería el ciclo 2020-21 justo después de 2019 en cada pasada; las ventanas al azar dan cientos de episodios que mezclan regímenes.

## Formulación semi-Markov en el entrenamiento

Cada transición guardada es (estado al abrir, acción, recompensa al cerrar, estado al cerrar, duración real), como pide la sección 3.3:

* **DQN.** `BufferSemiMarkov` (subclase del `ReplayBuffer` de SB3) guarda $\tau$ de cada transición y entrega $\gamma^\tau$ como factor de descuento en el objetivo de la red.
* **PPO.** `RolloutSemiMarkov` calcula GAE con $\gamma^{\tau_t}$ en cada paso: $\delta_t = r_t + \gamma^{\tau_t}V(s_{t+1}) - V(s_t)$ y $A_t = \delta_t + \gamma^{\tau_t}\lambda A_{t+1}$; el bootstrap de los episodios truncados también usa $\gamma^{\tau}$.

Con $\gamma$ fijo por decisión (el comportamiento por defecto de SB3), una espera de 1 hora y una operación de 24 horas se descontarían igual: el futuro después de operar parecería llegar 24 veces más rápido de lo que llega, y el agente preferiría operar.
