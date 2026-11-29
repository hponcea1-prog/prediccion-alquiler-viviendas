"""Genera modelo/localidades.json a partir del dataset limpio (data/, no versionado).

Para cada provincia/zona y cada localidad guarda la mediana de lat/lon de los avisos
con precio y la cantidad de avisos. La app lo usa para filtrar localidades por provincia
y para enviar al modelo coordenadas representativas cuando el usuario no indica las suyas.

Uso:  python scripts/generar_localidades.py
"""
import json
import math
import warnings
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "dataset_alquileres_limpio.csv"
SALIDA = RAIZ / "app_prediccion_alquileres_LISTO_CON_MODELO" / "app_prediccion_alquileres" / "modelo" / "localidades.json"

warnings.filterwarnings("ignore", message="Mean of empty slice")
df = pd.read_csv(CSV, usecols=["state_name", "place_name", "lat", "lon", "price", "price_aprox_usd", "title"])
df = df.dropna(subset=["price", "state_name", "place_name"])  # mismo filtro que el informe
# Avisos con título genérico ("Casas en X", "Apartamentos en X"): suelen tener el precio mal cargado
# (mediana USD 4 400 frente a USD 637 del resto), probablemente pesos marcados como dólares.
df["generico"] = df["title"].fillna("").str.match(r"^(Casas|Apartamentos|Departamentos|Locales|PH|Tiendas?)\s+en\s+", case=False)

resultado = {}
for provincia, grupo in df.groupby("state_name"):
    lat_prov, lon_prov = grupo["lat"].median(), grupo["lon"].median()
    localidades = {}
    for localidad, g in grupo.groupby("place_name"):
        lat, lon = g["lat"].median(), g["lon"].median()
        con_coords = bool(pd.notna(lat) and pd.notna(lon))
        localidades[localidad] = {
            "lat": round(float(lat if con_coords else lat_prov), 5),
            "lon": round(float(lon if con_coords else lon_prov), 5),
            "coords_propias": con_coords,
            "avisos": int(len(g)),
            "mediana_usd": round(float(g["price_aprox_usd"].median()), 0),
            # Localidad dudosa: la mayoría de sus avisos tienen título genérico.
            "dudosa": bool(len(g) >= 3 and g["generico"].mean() >= 0.5),
        }
    resultado[provincia] = {
        "lat": round(float(lat_prov), 5),
        "lon": round(float(lon_prov), 5),
        "avisos": int(len(grupo)),
        "localidades": dict(sorted(localidades.items(), key=lambda kv: -kv[1]["avisos"])),
    }

assert not any(math.isnan(v["lat"]) for v in resultado.values()), "provincia sin coordenadas"
SALIDA.write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(resultado)} provincias, {sum(len(v['localidades']) for v in resultado.values())} localidades -> {SALIDA}")
