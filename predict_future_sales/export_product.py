"""Exporta los artefactos que consumen el API y la web app del Proyecto 3.

Uso::

    python -m predict_future_sales.export_product --api-dir ../predict_future_sales_api \
        --webapp-dir ../predict_future_sales_webapp

Genera:

* ``<api-dir>/models/pipeline_api.pkl``: el pipeline completo del Proyecto 2 **sin** el paso
  ``crear_lags``. Recibe directamente las 24 variables (IDs, lags, precio, antigüedades y
  calendario) y da exactamente la misma predicción que ``pipeline_completo.pkl``.
* ``<api-dir>/models/metadata.json``: columnas de entrada, IDs vistos en el entrenamiento y
  rangos observados (para las advertencias del log).
* ``<webapp-dir>/data/*.parquet|csv``: historial mensual agregado (ligero) y catálogos con
  nombres en español para el dashboard y para calcular los lags del formulario.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from predict_future_sales.config import INTERIM_DATA_DIR, MODELS_DIR, RAW_DATA_DIR
from predict_future_sales.eda import SHOP_DUPLICATES, add_category_info, add_shop_info

INPUT_COLUMNS = [
    "date_block_num", "shop_id", "item_id", "item_category_id",
    "cnt_lag_1", "cnt_lag_2", "cnt_lag_3", "cnt_lag_6", "cnt_lag_12",
    "item_cnt_lag_1", "item_cnt_lag_2", "item_cnt_lag_3", "item_cnt_lag_6", "item_cnt_lag_12",
    "shop_cnt_lag_1", "shop_cnt_lag_12", "cat_cnt_lag_1",
    "shop_cat_cnt_lag_1", "shop_cat_cnt_lag_12",
    "item_price_last", "item_age", "pair_age", "month", "days_in_month",
]
INT_COLUMNS = ["date_block_num", "shop_id", "item_id", "item_category_id",
               "month", "days_in_month"]
NULLABLE_COLUMNS = ["item_category_id", "item_price_last", "item_age", "pair_age"]

CATEGORY_ES = {
    0: "PC - Audífonos", 1: "Accesorios - PS2", 2: "Accesorios - PS3",
    3: "Accesorios - PS4", 4: "Accesorios - PSP", 5: "Accesorios - PSVita",
    6: "Accesorios - XBOX 360", 7: "Accesorios - XBOX ONE", 8: "Boletos (digital)",
    9: "Envío de productos", 10: "Consolas - PS2", 11: "Consolas - PS3",
    12: "Consolas - PS4", 13: "Consolas - PSP", 14: "Consolas - PSVita",
    15: "Consolas - XBOX 360", 16: "Consolas - XBOX ONE", 17: "Consolas - Otras",
    18: "Juegos - PS2", 19: "Juegos - PS3", 20: "Juegos - PS4", 21: "Juegos - PSP",
    22: "Juegos - PSVita", 23: "Juegos - XBOX 360", 24: "Juegos - XBOX ONE",
    25: "Juegos - Accesorios para juegos", 26: "Juegos Android - Digital",
    27: "Juegos MAC - Digital", 28: "Juegos PC - Ediciones adicionales",
    29: "Juegos PC - Ediciones de colección", 30: "Juegos PC - Ediciones estándar",
    31: "Juegos PC - Digital", 32: "Tarjetas de pago (cine, música, juegos)",
    33: "Tarjetas de pago - Live!", 34: "Tarjetas de pago - Live! (digital)",
    35: "Tarjetas de pago - PSN", 36: "Tarjetas de pago - Windows (digital)",
    37: "Cine - Blu-Ray", 38: "Cine - Blu-Ray 3D", 39: "Cine - Blu-Ray 4K",
    40: "Cine - DVD", 41: "Cine - Coleccionables", 42: "Libros - Artbooks y enciclopedias",
    43: "Libros - Audiolibros", 44: "Libros - Audiolibros (digital)",
    45: "Libros - Audiolibros 1C", 46: "Libros - Negocios", 47: "Libros - Cómics y manga",
    48: "Libros - Computación", 49: "Libros - Material didáctico 1C",
    50: "Libros - Postales", 51: "Libros - Divulgación", 52: "Libros - Guías de viaje",
    53: "Libros - Literatura", 54: "Libros - Digital", 55: "Música - CD local",
    56: "Música - CD de marca", 57: "Música - MP3", 58: "Música - Vinilo",
    59: "Música - Video musical", 60: "Música - Ediciones de regalo",
    61: "Regalos - Artículos de marca", 62: "Regalos - Gadgets, robots y deporte",
    63: "Regalos - Peluches", 64: "Regalos - Juegos de mesa",
    65: "Regalos - Juegos de mesa (compactos)", 66: "Regalos - Postales y stickers",
    67: "Regalos - Juguetes didácticos", 68: "Regalos - Certificados y servicios",
    69: "Regalos - Souvenirs", 70: "Regalos - Souvenirs (colgantes)",
    71: "Regalos - Bolsas, álbumes y mousepads", 72: "Regalos - Figuras",
    73: "Programas - 1C:Enterprise 8", 74: "Programas - MAC (digital)",
    75: "Programas - Hogar y oficina", 76: "Programas - Hogar y oficina (digital)",
    77: "Programas - Educativos", 78: "Programas - Educativos (digital)",
    79: "Servicio", 80: "Servicio - Boletos", 81: "Medios vírgenes (spindle)",
    82: "Medios vírgenes (unidad)", 83: "Baterías",
}


def build_api_pipeline(full: Pipeline) -> Pipeline:
    """Quita el paso ``crear_lags`` del pipeline completo (ya ajustado)."""
    assert full.steps[0][0] == "crear_lags", "Se esperaba crear_lags como primer paso"
    return Pipeline(full.steps[1:])


def monthly_history(sales: pd.DataFrame) -> pd.DataFrame:
    """Ventas mensuales por mes-tienda-producto: unidades netas, recortadas, precio e ingresos."""
    hist = (sales.groupby(["date_block_num", "shop_id", "item_id", "item_category_id"])
            .agg(unidades=("item_cnt_day", "sum"), ingresos=("revenue", "sum"),
                 precio=("item_price", "mean"))
            .reset_index())
    hist["unidades_modelo"] = hist["unidades"].clip(0, 20)
    return hist.astype({"date_block_num": "int8", "shop_id": "int8", "item_id": "int32",
                        "item_category_id": "int8", "unidades": "float32",
                        "ingresos": "float32", "precio": "float32",
                        "unidades_modelo": "float32"})


def metadata(full: Pipeline, hist: pd.DataFrame) -> dict:
    """Columnas, IDs conocidos y rangos observados para las advertencias del API."""
    lag = full.steps[0][1]
    ranges = {
        "cnt_lag": [0.0, 20.0],
        "item_cnt_lag": [0.0, float(lag.item_month_["item_cnt"].max())],
        "shop_cnt_lag": [0.0, float(lag.shop_month_["shop_cnt"].max())],
        "cat_cnt_lag": [0.0, float(lag.cat_month_["cat_cnt"].max())],
        "shop_cat_cnt_lag": [0.0, float(lag.shop_cat_month_["shop_cat_cnt"].max())],
        "item_price_last": [float(lag.item_month_["item_price"].min()),
                            float(lag.item_month_["item_price"].max())],
        "item_age": [0.0, 34.0], "pair_age": [0.0, 34.0],
        "date_block_num": [0.0, 34.0], "month": [0.0, 11.0], "days_in_month": [28.0, 31.0],
    }
    return {
        "modelo": "XGBoost (Proyecto 2) envuelto en ClippedRegressor [0, 20]",
        "input_columns": INPUT_COLUMNS,
        "int_columns": INT_COLUMNS,
        "nullable_columns": NULLABLE_COLUMNS,
        "rango_prediccion": [0.0, 20.0],
        "rangos": ranges,
        "shop_ids": sorted(int(s) for s in lag.shop_month_["shop_id"].unique()),
        "item_category_ids": sorted(int(c) for c in lag.cat_month_["item_category_id"].unique()),
        "item_ids": sorted(int(i) for i in lag.item_month_["item_id"].unique()),
        "ultimo_mes_historial": int(hist["date_block_num"].max()),
    }


def catalogs(items: pd.DataFrame, categories: pd.DataFrame,
             shops: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Catálogos con nombres en español (categorías) y en ruso con ID (tiendas, productos)."""
    cats = add_category_info(categories)
    cats["categoria"] = cats["item_category_id"].map(CATEGORY_ES)
    cats = cats.rename(columns={"category_group": "grupo",
                                "item_category_name": "nombre_ruso"})
    tiendas = add_shop_info(shops).rename(columns={"shop_name": "nombre", "city": "ciudad"})
    tiendas["duplicada_de"] = tiendas["shop_id"].map(SHOP_DUPLICATES).astype("Int16")
    productos = items.rename(columns={"item_name": "nombre"})
    return {
        "categorias": cats[["item_category_id", "categoria", "grupo", "nombre_ruso"]],
        "tiendas": tiendas[["shop_id", "nombre", "ciudad", "duplicada_de"]],
        "productos": productos[["item_id", "nombre", "item_category_id"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-dir", type=Path, required=True)
    parser.add_argument("--webapp-dir", type=Path, required=True)
    args = parser.parse_args()

    full = joblib.load(MODELS_DIR / "pipeline_completo.pkl")
    api_pipe = build_api_pipeline(full)

    sales = pd.read_parquet(INTERIM_DATA_DIR / "sales_clean.parquet")
    hist = monthly_history(sales)

    # Verificación: el pipeline del API predice igual que el completo
    test = pd.read_csv(RAW_DATA_DIR / "test.csv").head(5000)
    X = test.assign(date_block_num=34)[["date_block_num", "shop_id", "item_id"]]
    Xf = full.steps[0][1].transform(X)[INPUT_COLUMNS]
    diff = np.abs(api_pipe.predict(Xf) - full.predict(X)).max()
    print(f"Diferencia máxima pipeline API vs completo: {diff:.2e}")
    assert diff < 1e-6

    (args.api_dir / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(api_pipe, args.api_dir / "models" / "pipeline_api.pkl", compress=3)
    meta = metadata(full, hist)
    (args.api_dir / "models" / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    Xf.head(5).to_json(args.api_dir / "models" / "ejemplo_entrada.json",
                       orient="records", indent=1)

    data_dir = args.webapp_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    hist.to_parquet(data_dir / "historial_mensual.parquet", index=False, compression="zstd")
    cat = catalogs(pd.read_csv(RAW_DATA_DIR / "items.csv"),
                   pd.read_csv(RAW_DATA_DIR / "item_categories.csv"),
                   pd.read_csv(RAW_DATA_DIR / "shops.csv"))
    for name, df in cat.items():
        df.to_parquet(data_dir / f"{name}.parquet", index=False, compression="zstd")
    test_pairs = pd.read_csv(RAW_DATA_DIR / "test.csv")[["shop_id", "item_id"]]
    test_pairs.to_parquet(data_dir / "pares_test.parquet", index=False, compression="zstd")
    # Muestra de features calculadas por el pipeline (para validar el cálculo de la web app)
    Xf.head(200).to_parquet(data_dir / "validacion_features.parquet", index=False)
    print("Artefactos exportados en", args.api_dir, "y", data_dir)


if __name__ == "__main__":
    main()
