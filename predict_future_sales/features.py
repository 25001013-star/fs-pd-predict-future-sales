"""Ingeniería de características para el forecasting mensual tienda-producto.

Contiene:

* ``build_monthly_history``: ventas mensuales por par tienda-producto (objetivo recortado).
* ``build_monthly_grid``: malla mensual (tiendas activas × productos activos) rellenada con 0.
* ``Mapper``: operador de mapeo con diccionario (por ejemplo tienda → ciudad).
* ``LagFeatureBuilder``: operador de sklearn que crea los lags y las variables exógenas a partir
  del historial, usando solo meses anteriores al mes que se predice (sin fuga de información).

Los notebooks 02 a 05 usan estas piezas para que el pipeline se pueda guardar en ``.pkl`` y
reutilizar en la inferencia.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import yaml

from predict_future_sales.config import PROJ_ROOT

KEYS = ["date_block_num", "shop_id", "item_id"]
TARGET = "item_cnt_month"
TARGET_CLIP = (0, 20)
TEST_MONTH = 34
FEATURES_CONFIG_PATH = PROJ_ROOT / "config" / "features.yaml"


# ---------------------------------------------------------------------------------------------
# Historial mensual y malla
# ---------------------------------------------------------------------------------------------
def build_monthly_history(sales: pd.DataFrame, clip: tuple[int, int] = TARGET_CLIP) -> pd.DataFrame:
    """Agrega las ventas diarias a nivel mes-tienda-producto.

    Devuelve ``item_cnt_month`` (suma neta de unidades, recortada a ``clip`` como en la
    competencia) y ``item_price_month`` (precio promedio del mes).
    """
    hist = (
        sales.groupby(KEYS + ["item_category_id"], observed=True)
        .agg(item_cnt_month=("item_cnt_day", "sum"), item_price_month=("item_price", "mean"))
        .reset_index()
    )
    hist[TARGET] = hist[TARGET].clip(*clip).astype("float32")
    hist["item_price_month"] = hist["item_price_month"].astype("float32")
    hist["item_category_id"] = hist["item_category_id"].astype("int16")
    return _downcast_keys(hist)


def build_monthly_grid(
    history: pd.DataFrame,
    items: pd.DataFrame,
    test: pd.DataFrame | None = None,
    first_month: int = 0,
) -> pd.DataFrame:
    """Crea la malla mensual: para cada mes, todas las tiendas activas × productos activos.

    Los pares sin ventas reciben 0 en ``item_cnt_month``. Si se pasa ``test``, se agregan sus
    pares con ``date_block_num = 34`` y objetivo ``NaN`` (es el mes que se va a predecir).
    """
    blocks = []
    for month, g in history[history["date_block_num"] >= first_month].groupby("date_block_num"):
        shops = g["shop_id"].unique()
        its = g["item_id"].unique()
        idx = pd.MultiIndex.from_product([[month], shops, its], names=KEYS)
        blocks.append(idx.to_frame(index=False))
    grid = _downcast_keys(pd.concat(blocks, ignore_index=True))
    grid = grid.merge(history[KEYS + [TARGET]], on=KEYS, how="left")
    grid[TARGET] = grid[TARGET].fillna(0).astype("float32")
    if test is not None:
        t = test[["shop_id", "item_id"]].assign(date_block_num=TEST_MONTH)[KEYS]
        grid = pd.concat([grid, _downcast_keys(t)], ignore_index=True)
    cats = items.set_index("item_id")["item_category_id"]
    grid["item_category_id"] = grid["item_id"].map(cats).astype("int16")
    return grid


def _downcast_keys(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype({"date_block_num": "int16", "shop_id": "int16", "item_id": "int32"})


def lag_correlations(grid: pd.DataFrame, history: pd.DataFrame, max_lag: int = 12) -> pd.Series:
    """Correlación de Pearson entre ``item_cnt_month`` y su valor ``k`` meses antes (k=1..max_lag).

    Se calcula sobre la malla (con ceros), solo con filas cuyo mes tiene ``k`` meses de historia.
    """
    out = {}
    for k in range(1, max_lag + 1):
        g = grid[grid["date_block_num"] >= k]
        lag = _shift_lookup(g, history, KEYS, TARGET, k).fillna(0)
        out[k] = np.corrcoef(g[TARGET].to_numpy(), lag.to_numpy())[0, 1]
    return pd.Series(out, name="correlacion")


def _shift_lookup(
    X: pd.DataFrame, table: pd.DataFrame, keys: list[str], col: str, k: int
) -> pd.Series:
    """Valor de ``col`` en ``table`` para las mismas llaves, ``k`` meses antes de cada fila."""
    t = table[keys + [col]].copy()
    t["date_block_num"] = t["date_block_num"] + k
    merged = X[keys].merge(t, on=keys, how="left")
    return pd.Series(merged[col].to_numpy(), index=X.index)


# ---------------------------------------------------------------------------------------------
# Operadores de sklearn
# ---------------------------------------------------------------------------------------------
class Mapper(BaseEstimator, TransformerMixin):
    """Mapea los valores de una variable con un diccionario (mecanismo de mapeo visto en clase).

    Si se da ``output_variable``, el resultado se guarda en una columna nueva y la original se
    conserva; si no, se reemplaza la variable. Los valores que no están en el diccionario
    quedan como ``NaN``, para que los atienda el imputador de variables categóricas.
    """

    def __init__(self, variable: str, mappings: dict, output_variable: str | None = None):
        self.variable = variable
        self.mappings = mappings
        self.output_variable = output_variable

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        out = self.output_variable or self.variable
        X[out] = X[self.variable].map(self.mappings)
        return X


class LagFeatureBuilder(BaseEstimator, TransformerMixin):
    """Crea lags y variables exógenas de tienda y producto a partir del historial mensual.

    Recibe filas con ``date_block_num``, ``shop_id``, ``item_id`` e ``item_category_id`` y
    agrega, para cada fila del mes ``m``, únicamente información de los meses ``< m``:

    * ``cnt_lag_k``: ventas del par tienda-producto ``k`` meses antes (0 si no hubo venta).
    * ``item_cnt_lag_k`` / ``shop_cnt_lag_k`` / ``cat_cnt_lag_k`` / ``shop_cat_cnt_lag_k``:
      ventas totales del producto, la tienda, la categoría y la categoría en la tienda.
    * ``item_price_last``: último precio promedio conocido del producto (``NaN`` si es nuevo).
    * ``item_age`` / ``pair_age``: meses desde la primera venta del producto y del par
      (``NaN`` si nunca se ha vendido).
    * ``month`` y ``days_in_month``: calendario (estacionalidad).

    Si la entrada no trae ``item_category_id``, se completa con ``item_categories``
    (diccionario producto → categoría tomado de ``items.csv``).

    El historial se guarda dentro del operador, por lo que el ``.pkl`` del pipeline puede
    predecir directamente sobre ``test.csv``.
    """

    def __init__(
        self,
        history: pd.DataFrame,
        pair_lags: tuple[int, ...] = (1, 2, 3),
        item_lags: tuple[int, ...] = (1,),
        shop_lags: tuple[int, ...] = (1,),
        cat_lags: tuple[int, ...] = (1,),
        shop_cat_lags: tuple[int, ...] = (1,),
        item_categories: dict | None = None,
    ):
        self.history = history
        self.item_categories = item_categories
        self.pair_lags = pair_lags
        self.item_lags = item_lags
        self.shop_lags = shop_lags
        self.cat_lags = cat_lags
        self.shop_cat_lags = shop_cat_lags

    def fit(self, X: pd.DataFrame, y=None):
        h = self.history
        self.item_month_ = h.groupby(["date_block_num", "item_id"], as_index=False).agg(
            item_cnt=(TARGET, "sum"), item_price=("item_price_month", "mean")
        )
        self.shop_month_ = h.groupby(["date_block_num", "shop_id"], as_index=False).agg(
            shop_cnt=(TARGET, "sum")
        )
        self.cat_month_ = h.groupby(["date_block_num", "item_category_id"], as_index=False).agg(
            cat_cnt=(TARGET, "sum")
        )
        self.shop_cat_month_ = h.groupby(
            ["date_block_num", "shop_id", "item_category_id"], as_index=False
        ).agg(shop_cat_cnt=(TARGET, "sum"))
        self.item_first_ = h.groupby("item_id")["date_block_num"].min()
        self.pair_first_ = h.groupby(["shop_id", "item_id"])["date_block_num"].min()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if "item_category_id" not in X.columns:
            X["item_category_id"] = X["item_id"].map(self.item_categories).astype("int16")
        m = X["date_block_num"]
        groups = [
            (self.history, KEYS, TARGET, "cnt", self.pair_lags),
            (self.item_month_, ["date_block_num", "item_id"], "item_cnt", "item_cnt",
             self.item_lags),
            (self.shop_month_, ["date_block_num", "shop_id"], "shop_cnt", "shop_cnt",
             self.shop_lags),
            (self.cat_month_, ["date_block_num", "item_category_id"], "cat_cnt", "cat_cnt",
             self.cat_lags),
            (self.shop_cat_month_, ["date_block_num", "shop_id", "item_category_id"],
             "shop_cat_cnt", "shop_cat_cnt", self.shop_cat_lags),
        ]
        for table, keys, col, prefix, lags in groups:
            for k in lags:
                X[f"{prefix}_lag_{k}"] = (
                    _shift_lookup(X, table, keys, col, k).fillna(0).astype("float32")
                )

        X["item_price_last"] = self._last_known_price(X).astype("float32")

        item_first = X["item_id"].map(self.item_first_)
        X["item_age"] = (m - item_first).where(item_first < m).astype("float32")
        pair_idx = pd.MultiIndex.from_arrays([X["shop_id"], X["item_id"]])
        pair_first = pd.Series(self.pair_first_.reindex(pair_idx).to_numpy(), index=X.index)
        X["pair_age"] = (m - pair_first).where(pair_first < m).astype("float32")

        X["month"] = (m % 12).astype("int8")
        X["days_in_month"] = (
            pd.to_datetime({"year": 2013 + m // 12, "month": m % 12 + 1, "day": 1})
            .dt.days_in_month.astype("int8")
            .to_numpy()
        )
        return X

    def _last_known_price(self, X: pd.DataFrame) -> pd.Series:
        """Último precio del producto en un mes estrictamente anterior (merge_asof)."""
        left = X[["date_block_num", "item_id"]].reset_index().sort_values("date_block_num")
        left["date_block_num"] = left["date_block_num"].astype("int64")
        right = self.item_month_[["date_block_num", "item_id", "item_price"]].sort_values(
            "date_block_num"
        )
        right = right.astype({"date_block_num": "int64", "item_id": left["item_id"].dtype})
        merged = pd.merge_asof(
            left, right, on="date_block_num", by="item_id", allow_exact_matches=False
        )
        return merged.set_index("index")["item_price"].reindex(X.index)


# ---------------------------------------------------------------------------------------------
# Configuración (YAML)
# ---------------------------------------------------------------------------------------------
def load_features_config(path: Path = FEATURES_CONFIG_PATH) -> dict:
    """Lee el archivo YAML con la lista de variables, lags y mapeos del pipeline."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_features_config(config: dict, path: Path = FEATURES_CONFIG_PATH) -> Path:
    """Guarda la configuración del pipeline en YAML (legible y versionable en git)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return path
