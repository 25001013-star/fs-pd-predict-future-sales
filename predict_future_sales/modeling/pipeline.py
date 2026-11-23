"""Construcción del pipeline de ingeniería de características y de los modelos candidatos.

El pipeline sigue el mismo orden que se vio en clase (imputación → codificación → outliers →
transformación → escalado), usando operadores de feature-engine y de scikit-learn. Las listas
de variables, los lags y los mapeos se leen del archivo ``config/features.yaml``.
"""

from __future__ import annotations

from feature_engine.encoding import CountFrequencyEncoder, OneHotEncoder
from feature_engine.imputation import (
    AddMissingIndicator,
    ArbitraryNumberImputer,
    CategoricalImputer,
    MeanMedianImputer,
)
from feature_engine.outliers import Winsorizer
from feature_engine.selection import DropFeatures
from feature_engine.transformation import LogCpTransformer, YeoJohnsonTransformer
from feature_engine.wrappers import SklearnTransformerWrapper
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from predict_future_sales.features import TARGET_CLIP, LagFeatureBuilder, Mapper


def build_preprocessing_pipeline(
    config: dict, history: pd.DataFrame, item_categories: dict
) -> Pipeline:
    """Arma (sin ajustar) el pipeline de ingeniería de características descrito en ``config``."""
    lags = config["lags"]
    v = config["variables"]
    maps = config["mappings"]

    creacion = [
        ("crear_lags", LagFeatureBuilder(
            history=history,
            pair_lags=tuple(lags["par"]),
            item_lags=tuple(lags["producto"]),
            shop_lags=tuple(lags["tienda"]),
            cat_lags=tuple(lags["categoria"]),
            shop_cat_lags=tuple(lags["tienda_categoria"]),
            item_categories=item_categories,
        )),
        ("mapear_ciudad", Mapper("shop_id", maps["tienda_ciudad"], "city")),
        ("mapear_grupo", Mapper("item_category_id", maps["categoria_grupo"], "category_group")),
    ]
    imputacion = [
        ("imputar_categoricas", CategoricalImputer(
            imputation_method="frequent", variables=v["imputar_categoricas"])),
        ("indicador_faltantes", AddMissingIndicator(variables=v["indicador_faltantes"])),
        ("imputar_mediana", MeanMedianImputer(
            imputation_method="median", variables=v["imputar_mediana"])),
        ("imputar_cero", ArbitraryNumberImputer(
            arbitrary_number=0, variables=v["imputar_cero"])),
    ]
    codificacion = [
        ("codificar_onehot", OneHotEncoder(
            top_categories=config["onehot_top_categories"], variables=v["onehot"])),
        ("codificar_frecuencia", CountFrequencyEncoder(
            encoding_method="frequency", variables=v["frecuencia"])),
    ]
    outliers = [
        ("tratar_outliers", Winsorizer(
            capping_method="iqr", tail="right", fold=config["winsorizer_fold"],
            variables=v["outliers"])),
    ]
    transformacion = [
        ("transformar_log", LogCpTransformer(variables=v["log"], C=1)),
        ("transformar_yeojohnson", YeoJohnsonTransformer(variables=v["yeojohnson"])),
    ]
    seleccion = [("eliminar_variables", DropFeatures(features_to_drop=v["eliminar"]))]
    escalado = [
        ("escalado_estandar", SklearnTransformerWrapper(
            transformer=StandardScaler(), variables=v["escalar"])),
    ]
    return Pipeline(
        creacion + imputacion + codificacion + outliers + transformacion + seleccion + escalado
    )


class ClippedRegressor(RegressorMixin, BaseEstimator):
    """Envuelve un regresor y recorta sus predicciones al rango del objetivo [0, 20]."""

    def __init__(self, estimator, clip: tuple[int, int] = TARGET_CLIP):
        self.estimator = estimator
        self.clip = clip

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.estimator_.predict(X), *self.clip)


def rmse(y_true, y_pred) -> float:
    """Raíz del error cuadrático medio (métrica de la competencia)."""
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
