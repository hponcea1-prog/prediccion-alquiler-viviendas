"""Compara el modelo del informe con variantes reajustadas (no modifica la app).

Replica la preparación del notebook (dropna de price, Tipo_Propiedad_Limpia en mayúsculas,
depuración de baños/ambientes, split 80/20 con random_state=42, KFold 5) y evalúa:

  A. Informe: GradientBoostingRegressor(n_estimators=100) sobre price_aprox_usd.
  B. A + sin avisos con título genérico ("Casas en X"), cuyo precio parece mal cargado.
  C. B + objetivo en escala logarítmica (log1p / expm1).
  D. C + hiperparámetros ajustados (más árboles, learning rate menor, submuestreo).

Uso:  python scripts/evaluar_reajuste.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "dataset_alquileres_limpio.csv"

NUM = ["surface_total_in_m2", "surface_covered_in_m2", "lat", "lon", "Num_Banos", "Num_Ambientes"]
CAT = ["Tipo_Propiedad_Limpia", "state_name", "place_name"]
TARGET = "price_aprox_usd"
PATRON_GENERICO = r"^(Casas|Apartamentos|Departamentos|Locales|PH|Tiendas?)\s+en\s+"


def preparar() -> pd.DataFrame:
    df = pd.read_csv(CSV).dropna(subset=["price"]).copy()
    df["Tipo_Propiedad_Limpia"] = df["property_type"].str.upper().str.strip()
    df.loc[~df["Num_Banos"].between(1, 10), "Num_Banos"] = np.nan
    df.loc[~df["Num_Ambientes"].between(1, 15), "Num_Ambientes"] = np.nan
    df["generico"] = df["title"].fillna("").str.match(PATRON_GENERICO, case=False)
    return df


def pipeline(gb_params: dict, log: bool):
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUM),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5))]), CAT),
    ])
    pipe = Pipeline([("preprocessor", pre), ("model", GradientBoostingRegressor(random_state=42, **gb_params))])
    if log:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def metricas(y, pred) -> dict:
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred), "R2": r2_score(y, pred)}


def main() -> None:
    df = preparar()
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    print(f"Train {len(train)} | Test {len(test)} | avisos genéricos en train: {int(train.generico.sum())}")

    base = {"n_estimators": 100}
    ajustado = {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "min_samples_leaf": 5}
    variantes = {
        "A. Informe": (base, False, False),
        "B. Sin avisos dudosos": (base, False, True),
        "C. B + log(precio)": (base, True, True),
        "D. C + hiperparámetros": (ajustado, True, True),
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    test_limpio = test[~test.generico]
    filas = []
    for nombre, (params, log, filtrar) in variantes.items():
        tr = train[~train.generico] if filtrar else train
        modelo = pipeline(params, log)
        cv = cross_validate(modelo, tr[NUM + CAT], tr[TARGET], cv=kf, n_jobs=-1,
                            scoring={"MAE": "neg_mean_absolute_error", "R2": "r2"})
        modelo.fit(tr[NUM + CAT], tr[TARGET])
        t_all = metricas(test[TARGET], modelo.predict(test[NUM + CAT]))
        t_cln = metricas(test_limpio[TARGET], modelo.predict(test_limpio[NUM + CAT]))
        filas.append({
            "Variante": nombre,
            "CV MAE": -cv["test_MAE"].mean(), "CV R2": cv["test_R2"].mean(),
            "Test MAE": t_all["MAE"], "Test R2": t_all["R2"],
            "Test limpio MAE": t_cln["MAE"], "Test limpio RMSE": t_cln["RMSE"], "Test limpio R2": t_cln["R2"],
        })
        print(f"  listo: {nombre}")
    res = pd.DataFrame(filas).set_index("Variante")
    pd.set_option("display.width", 200)
    print(res.round({"CV MAE": 1, "CV R2": 3, "Test MAE": 1, "Test R2": 3,
                     "Test limpio MAE": 1, "Test limpio RMSE": 1, "Test limpio R2": 3}).to_string())
    print("\nNota: en B, C y D la validación cruzada se hace sobre train sin avisos dudosos, así que su "
          "'CV' no es directamente comparable con A; la comparación justa es 'Test limpio'.")


if __name__ == "__main__":
    main()
