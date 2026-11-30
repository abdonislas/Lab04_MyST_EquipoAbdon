\clearpage

# Apéndice: cumplimiento de los lineamientos

| Sección | Requisito | Dónde se cumple |
|---|---|---|
| 2.1 | Repositorio, reporte, walkthrough y presentación en PDF | `docs/reporte.pdf`, `docs/walkthrough.pdf`, `docs/presentacion.pdf` (12 diapositivas de contenido + portada y cierre) |
| 2.2 | Estructura de carpetas; `main.py` único con semillas fijas; README con integrantes, alcance, instalación y comando; versiones fijadas y registradas | Repositorio; `requirements.txt`; `meta.json` de cada modelo y `artifacts/metadatos_corrida.json` |
| 3.1 | Variables causales | `calcular_variables`; pruebas `test_causalidad_variables` y `test_causalidad_entorno` |
| 3.1 | Normalizador por fold, solo con entrenamiento, sin cambios en validación y prueba | `Normalizador`, `preparar_fold`; parámetros en cada `meta.json` |
| 3.2 | Formulación de Powell completa (estado físico, de información y de creencia; decisiones y acciones inválidas; exógena; transición; contribución; objetivo) | Sección de formulación |
| 3.2 | Cada decisión con alternativa rechazada y evidencia de entrenamiento | Tabla de decisiones de diseño; `feature_analysis_fold_k.csv`, `barreras_fold_1_train.csv`, EDA |
| 3.2 | Episodio explícito y qué se pierde | Sección de episodio |
| 3.3 | Cierre por horizonte, stop, take-profit (y fin de datos); replay buffer semi-Markov | `simular_operacion`; `BufferSemiMarkov`, `RolloutSemiMarkov` |
| 3.3 | Supuesto intrabarra declarado, proporción afectada y resultado con el supuesto contrario | Transición (stop primero); `sensibilidad_test.csv`; sección de sensibilidad |
| 3.4 | Contribución por paso o terminal, con costos y modos de falla | Función de contribución y su tabla de modos de falla; pregunta 3 |
| 3.5 | SB3, `check_env` y líneas base con costos antes de entrenar; varias semillas; búsqueda y criterio documentados; normalización congelada | Etapa `datos`, `lineas_base_validacion.csv`; 3 semillas; `validation_results_fold_k.csv`, `seleccion_congelada.json`; sin `VecNormalize` |
| 3.6 | Walk-forward de 4 folds, 4 modelos, prueba una vez con la selección congelada, media y desviación, variación entre folds | `FOLDS`; `seleccion_congelada.json`; `metrics_summary.csv`; pregunta 4. Ver la nota de la última fila |
| 3.7 | Benchmarks con costos y todas las métricas, con alfa contra cada benchmark | `metrics_summary.csv` (alfa de Jensen y retorno en exceso) |
| 3.8 | Artefactos obligatorios | `artifacts/`: los 7 tipos, por fold cuando aplica |
| 3.9 | Tres peores operaciones con estado e interpretación; periodo de máximo drawdown graficado; correlación con BTC | Análisis de operaciones; `peores_operaciones_test.csv`, `drawdown_test_fold_k.png` |
| 3.10 | Ejecución, latencia, capacidad y cambio de régimen | Análisis de fallas de producción |
| 3.11 | Cuatro pruebas con pytest | `tests/test_entorno.py` (8 casos) |
| 4 | Preguntas 1 a 7 y advertencia sobre el simulador | Resumen ejecutivo y secciones de resultados; respuestas breves |
| 6 | Sección de uso de IA en el README | `README.md` |
| 3.6 | Nota sobre "prueba una sola vez" | El pipeline completo se corrió dos veces por dos errores de código (ver Limitaciones), con la misma rejilla, semillas y regla de selección. El agente final no cambió; PPO se reentrenó y su configuración elegida cambió en los folds 3 y 4. Ningún resultado de prueba se usó para decidir. Las reevaluaciones posteriores solo agregaron columnas y figuras y dan cifras idénticas, salvo la fila de retraso de la sensibilidad, que se corrigió (ver Limitaciones) |
