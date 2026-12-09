# Bitácora del proyecto

## Sesión 1 (2026-11-14): estructura del proyecto
**Hecho**
- Entorno conda `predict_future_sales` (Python 3.11) con pandas, statsmodels, seaborn, pyarrow y jupyter. Kernel registrado como "Python (predict_future_sales)".
- Estructura generada con cookiecutter-data-science v2.3 (`ccds`): conda, environment.yml, pytest, ruff, sin licencia y con el scaffold del paquete `predict_future_sales`.
- `.gitignore` ajustado: se ignoran los archivos dentro de `data/*/` pero se conservan los `.gitkeep`. También se ignoran `*.csv`, `*.zip`, `*.parquet` y `*.pkl`.
- Datos de Kaggle copiados en `data/raw/` (6 CSV, ~100 MB).
- Notebook esqueleto `notebooks/01_exploratory_data_analysis.ipynb` con las secciones 1–10 del enunciado.
- `git init` y primer commit.

- Repo de GitHub creado por Fabio: https://github.com/25001013-star/fs-pd-predict-future-sales (remoto `origin`).
- **EDA completo (secciones 1–10)** en el notebook, ejecutado sin errores. Las funciones están en `predict_future_sales/eda.py` (carga, limpieza, `monthly_series`, `plot_acf_pacf`, `save_fig`) y las figuras clave en `reports/figures/`.
- Limpieza → `data/interim/sales_clean.parquet`:
  - Se eliminaron 6 duplicados exactos, 1 precio ≤ 0 y 2 outliers (precio > 100k, cantidad > 1000).
  - Se unificaron tiendas: 0→57, 1→58, 11→10. La 40 no se unificó con la 39 porque vendieron en paralelo.
  - Se conservan las devoluciones.

**Hallazgos clave**
- Tendencia descendente en unidades (ADF p = 0.15, no estacionaria; con una diferencia sí lo es). Pico en diciembre; noviembre es mayor que octubre.
- Ciclo semanal (el sábado es el día más fuerte). ACF diaria con picos cada 7 días.
- PACF con rezago 1 en todos los niveles (AR(1)). Lag 12 significativo en la serie diferenciada (≈ 0.45).
- 18 % de los productos concentra el 80 % de las unidades. La bolsa de compra `20949` es un caso especial.
- Test = malla de 42 tiendas × 5,100 productos:
  - 52 % de los pares tiene historial.
  - 41 % son productos conocidos, nuevos en esa tienda.
  - 7 % son productos nuevos.
  - Solo 13 % de los pares vendió en oct-2015.
- La mediana de meses sin venta por par es 94 % (series intermitentes) → conviene un modelo global de ML con lags y variables de respaldo.

**Cierre del Proyecto 1**
- Push a GitHub hecho (repo público) y screenshot del `git pull` tomado. Los 3 entregables están completos.
- Fabio decidió entregar las interpretaciones tal como quedaron (se permite el uso de Claude Code).

**Siguiente paso**
- Fase 2: feature engineering (malla mensual, `item_cnt_month` recortado a [0, 20], lags) y pasar el flujo a scripts.

## Sesión 2 (2026-11-22): Proyecto 2, pipeline de ML
**Decisiones con Fabio**
- Entrega: **29-nov-2026**, en Word + ZIP como el Proyecto 1. Los `.pkl` y el `.csv` también se suben a GitHub (con excepciones en `.gitignore`). Claude hace el commit y el push.
- El "Mapper de clase" no aparece en las clases 3 y 4. En la clase 3 (29-oct, min 43:59) el profesor usó `SklearnTransformerWrapper(OrdinalEncoder)` con un diccionario de orden; la clase 4 (05-nov) es de git, scripts y MLflow. Por eso se creó un `Mapper` propio en el paquete.
- Librerías: scikit-learn 1.9.1 y feature-engine 1.9.4 (las mismas versiones de clase), más LightGBM y XGBoost.

**Hecho**
- `predict_future_sales/features.py`: historial mensual (objetivo recortado a [0, 20]), malla con ceros, `LagFeatureBuilder` (lags sin fuga de información, con el historial dentro del operador) y `Mapper`.
- `predict_future_sales/modeling/pipeline.py`: pipeline de 14 pasos (feature-engine + sklearn), `ClippedRegressor` y `rmse`.
- `config/features.yaml`: lags, listas de variables y mapeos (tienda → ciudad, categoría → grupo).
- Notebooks 02–05 ejecutados con sus interpretaciones. Los 6 tests de pytest pasan y ruff no marca errores.

**Hallazgos**
- Correlación del objetivo con su lag: 0.57 (lag 1) → 0.21 (lag 12). Lags elegidos: par y producto [1, 2, 3, 6, 12]; tienda [1, 12]; categoría [1]; tienda-categoría [1, 12].
- El log(x+1) sobrecorrige los lags de tienda y de categoría, así que esos no se transforman.
- Validación secuencial (train 12–26 / valid 27–33). Ganador: **XGBoost** (depth 10, lr 0.03, 800 árboles), con RMSE de **0.8127**; el naïve da 1.037 y Ridge 0.932.
- En el test, la venta media predicha para noviembre es 0.300 (octubre: 0.256).

**Archivos generados**
- `models/pipeline_fe.pkl` (9.5 MB) y `models/pipeline_completo.pkl` (18 MB).
- `reports/submission.csv` y `reports/resultados_modelos.csv`.

**Pendientes**
- Word y ZIP de entrega.
- Opcional: subir `submission.csv` a Kaggle.
- Fase siguiente: scripts + MLflow + Docker.

## Sesión 3 (2026-12-09): Proyecto 3, API y web app

- `predict_future_sales/export_product.py` exporta tres cosas:
  - `pipeline_api.pkl`: el pipeline completo sin `crear_lags`, con un assert de que predice igual.
  - `metadata.json` y `ejemplo_entrada.json` para el API.
  - Los parquet agregados para la web app.
- **API** (`../predict_future_sales_api`):
  - FastAPI con `/health`, `/predict_one_row` y `/predict_multiple_rows` (1–1000 filas).
  - Responde 422 en español y 500 si la predicción no es finita; registra en `logs/api.log`.
  - Los lags que llegan nulos se imputan con 0, porque el LogCp falla con NaN.
  - Se copiaron `Mapper` y `ClippedRegressor` dentro del API para poder cargar el pkl.
- **Web app** (`../predict_future_sales_webapp`):
  - Streamlit por capas (core / services / components / views).
  - Dashboard sin API: filtros, KPIs y 5 gráficas.
  - Predicción de uno y de varios pares, con modales y reglas de coherencia.
  - `calcular_variables` replica `LagFeatureBuilder`; coincide en 200/200 filas.
- Par por defecto en la demo: tienda 31, producto 3928 (predice ≈ 3). El 31/5822 llega al tope de 20.
