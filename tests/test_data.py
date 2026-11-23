"""Pruebas de las piezas del pipeline de ingeniería de características."""

import numpy as np
import pandas as pd
import pytest

from predict_future_sales.features import (
    TARGET,
    LagFeatureBuilder,
    Mapper,
    build_monthly_grid,
    build_monthly_history,
)
from predict_future_sales.modeling.pipeline import ClippedRegressor, rmse


@pytest.fixture
def sales():
    """Ventas diarias de juguete: 2 tiendas, 3 productos, meses 0 a 3."""
    rows = [
        # date_block_num, shop_id, item_id, item_price, item_cnt_day, item_category_id
        (0, 1, 10, 100.0, 5, 7),
        (0, 1, 10, 100.0, 30, 7),  # mes 0, par (1,10): 35 unidades -> se recorta a 20
        (1, 1, 10, 110.0, 3, 7),
        (1, 2, 11, 50.0, 2, 8),
        (2, 1, 10, 120.0, 4, 7),
        (2, 2, 10, 120.0, 1, 7),
        (3, 1, 11, 55.0, 6, 8),
        (3, 2, 12, 999.0, -1, 9),  # devolución neta -> 0
    ]
    cols = ["date_block_num", "shop_id", "item_id", "item_price", "item_cnt_day",
            "item_category_id"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def history(sales):
    return build_monthly_history(sales)


def test_history_recorta_objetivo(history):
    assert history[TARGET].max() == 20
    assert history[TARGET].min() == 0


def test_malla_rellena_con_ceros(history):
    items = pd.DataFrame({"item_id": [10, 11, 12], "item_category_id": [7, 8, 9]})
    grid = build_monthly_grid(history, items)
    mes1 = grid[grid.date_block_num == 1]
    # tiendas activas {1, 2} x productos activos {10, 11} = 4 filas
    assert len(mes1) == 4
    assert mes1.set_index(["shop_id", "item_id"]).loc[(2, 10), TARGET] == 0


def test_lags_sin_fuga_de_informacion(history):
    builder = LagFeatureBuilder(history, pair_lags=(1, 2), item_lags=(1,)).fit(None)
    X = pd.DataFrame({"date_block_num": [2, 3], "shop_id": [1, 1], "item_id": [10, 10],
                      "item_category_id": [7, 7]})
    out = builder.transform(X)
    # mes 2: lag1 = mes 1 (3 unidades), lag2 = mes 0 (recortado a 20)
    assert out.loc[0, "cnt_lag_1"] == 3
    assert out.loc[0, "cnt_lag_2"] == 20
    # mes 3: lag1 = ventas del mes 2 (4), nunca las del propio mes 3
    assert out.loc[1, "cnt_lag_1"] == 4
    # producto 10 en todas las tiendas en el mes 2 = 4 + 1
    assert out.loc[1, "item_cnt_lag_1"] == 5


def test_producto_nuevo_queda_como_faltante(history):
    builder = LagFeatureBuilder(history).fit(None)
    X = pd.DataFrame({"date_block_num": [3], "shop_id": [1], "item_id": [12],
                      "item_category_id": [9]})
    out = builder.transform(X)
    assert np.isnan(out.loc[0, "item_age"])
    assert np.isnan(out.loc[0, "item_price_last"])


def test_mapper_crea_columna_y_deja_nan_si_no_existe():
    X = pd.DataFrame({"shop_id": [1, 2, 99]})
    out = Mapper("shop_id", {1: "Москва", 2: "Уфа"}, "city").fit_transform(X)
    assert out["city"].tolist()[:2] == ["Москва", "Уфа"]
    assert pd.isna(out["city"].iloc[2])
    assert out["shop_id"].tolist() == [1, 2, 99]


def test_clipped_regressor_y_rmse():
    from sklearn.linear_model import LinearRegression

    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([-10.0, 10.0, 30.0])
    pred = ClippedRegressor(LinearRegression()).fit(X, y).predict(X)
    assert pred.min() >= 0 and pred.max() <= 20
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
