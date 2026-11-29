"""Interfaz Streamlit (estilo portal inmobiliario) para el pipeline de Gradient Boosting.

No reentrena el modelo del informe: solo lo carga y genera predicciones.
"""
from __future__ import annotations

import html
import json
import math
import urllib.parse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo" / "pipeline_gradient_boosting.joblib"
CATEGORIES_PATH = BASE_DIR / "modelo" / "categorias.json"
# Provincia -> localidades con mediana de lat/lon, generado con scripts/generar_localidades.py
LOCALIDADES_PATH = BASE_DIR / "modelo" / "localidades.json"

FEATURES = [
    "surface_total_in_m2",
    "surface_covered_in_m2",
    "lat",
    "lon",
    "Num_Banos",
    "Num_Ambientes",
    "Tipo_Propiedad_Limpia",
    "state_name",
    "place_name",
]

# Etiqueta visible -> categoría exacta con la que se entrenó el modelo.
TIPOS = {
    "Departamento": "APARTMENT",
    "Casa": "HOUSE",
    "PH": "PH",
    "Local comercial": "STORE",
}
TIPO_ICONO = {"APARTMENT": "🏢", "HOUSE": "🏡", "PH": "🏘️", "STORE": "🏬"}

# Métricas del informe (validación cruzada de 5 folds, Gradient Boosting).
CV_MAE = 988.99
CV_RMSE = 3591.81
CV_R2 = 0.2712

# Fotos referenciales (Unsplash, licencia libre). No corresponden a inmuebles reales del dataset.
FOTOS = {
    "fachada_APARTMENT": ["1545324418-cc1a3fa10c00", "1460317442991-0ec209397118",
                          "1574362848149-11496d93a7c7", "1515263487990-61b07816b324"],
    "fachada_HOUSE": ["1568605114967-8130f3a36994", "1600585154340-be6161a56a0c",
                      "1600047509807-ba8f99d2cdde", "1449844908441-8829872d2607"],
    "fachada_PH": ["1567496898669-ee935f5f647a", "1600566753190-17f0baa2a6c3"],
    "local": ["1497366216548-37526070297c", "1441986300917-64674bd600d8",
              "1567958451986-2de427a4a0be", "1604719312566-8912e9227c6a"],
    "sala": ["1502672260266-1c1ef2d93688", "1522708323590-d24dbb6b0267", "1493809842364-78817add7ffb",
             "1600607687939-ce8a6c25118c", "1600210492486-724fe5c67fb0", "1560448204-e02f11c3d0e2"],
    "comedor": ["1617806118233-18e1de247200"],
    "cocina": ["1484154218962-a197022b5858", "1556911220-bff31c812dba", "1507089947368-19c1da9775ae"],
    "dormitorio": ["1540518614846-7eded433c457", "1616594039964-ae9021a400a0",
                   "1595526114035-0d45ed16cfbf", "1631049307264-da0ec9d70304"],
    "bano": ["1552321554-5fefe8c9ef14", "1584622650111-993a426fbf0a",
             "1620626011761-996317b8d101", "1507652313519-d4e9174996dd"],
    "exterior_HOUSE": ["1600573472550-8090b5e0745e"],
}

# Zonas del dataset -> (lat, lon de referencia, búsqueda en Google Maps, zoom, referencia).
# Las coordenadas son las de la ciudad principal de cada zona. Se envían al modelo cuando
# el usuario no indica coordenadas, porque el modelo aprende la ubicación sobre todo con lat/lon
# (sin ellas, el imputador usaría la mediana, que cae en Buenos Aires para cualquier provincia).
ZONAS = {
    "Capital Federal": (-34.6037, -58.3816, "Ciudad Autónoma de Buenos Aires, Argentina", 12, "CABA"),
    "Bs.As. G.B.A. Zona Norte": (-34.4708, -58.5286, "San Isidro, Buenos Aires, Argentina", 11, "San Isidro"),
    "Bs.As. G.B.A. Zona Oeste": (-34.6534, -58.6198, "Morón, Buenos Aires, Argentina", 11, "Morón"),
    "Bs.As. G.B.A. Zona Sur": (-34.7609, -58.4043, "Lomas de Zamora, Buenos Aires, Argentina", 11, "Lomas de Zamora"),
    "Buenos Aires Costa Atlántica": (-38.0055, -57.5426, "Mar del Plata, Buenos Aires, Argentina", 10, "Mar del Plata"),
    "Buenos Aires Interior": (-34.9214, -57.9545, "Provincia de Buenos Aires, Argentina", 7, "La Plata"),
    "Catamarca": (-28.4696, -65.7795, "Provincia de Catamarca, Argentina", 7, "San Fernando del Valle de Catamarca"),
    "Chaco": (-27.4514, -58.9867, "Provincia del Chaco, Argentina", 7, "Resistencia"),
    "Chubut": (-43.2490, -65.3051, "Provincia del Chubut, Argentina", 6, "Trelew"),
    "Corrientes": (-27.4692, -58.8306, "Provincia de Corrientes, Argentina", 7, "Corrientes"),
    "Córdoba": (-31.4201, -64.1888, "Provincia de Córdoba, Argentina", 7, "Córdoba"),
    "Entre Ríos": (-31.7413, -60.5115, "Provincia de Entre Ríos, Argentina", 7, "Paraná"),
    "Jujuy": (-24.1858, -65.2995, "Provincia de Jujuy, Argentina", 7, "San Salvador de Jujuy"),
    "La Pampa": (-36.6203, -64.2906, "Provincia de La Pampa, Argentina", 7, "Santa Rosa"),
    "La Rioja": (-29.4131, -66.8558, "Provincia de La Rioja, Argentina", 7, "La Rioja"),
    "Mendoza": (-32.8895, -68.8458, "Provincia de Mendoza, Argentina", 7, "Mendoza"),
    "Misiones": (-27.3671, -55.8961, "Provincia de Misiones, Argentina", 7, "Posadas"),
    "Neuquén": (-38.9516, -68.0591, "Provincia del Neuquén, Argentina", 7, "Neuquén"),
    "Río Negro": (-41.1335, -71.3103, "Provincia de Río Negro, Argentina", 6, "San Carlos de Bariloche"),
    "Salta": (-24.7821, -65.4232, "Provincia de Salta, Argentina", 6, "Salta"),
    "San Luis": (-33.2950, -66.3356, "Provincia de San Luis, Argentina", 7, "San Luis"),
    "Santa Cruz": (-51.6230, -69.2168, "Provincia de Santa Cruz, Argentina", 6, "Río Gallegos"),
    "Santa Fe": (-32.9442, -60.6505, "Provincia de Santa Fe, Argentina", 7, "Rosario"),
    "Santiago Del Estero": (-27.7834, -64.2642, "Provincia de Santiago del Estero, Argentina", 7, "Santiago del Estero"),
    "Tierra Del Fuego": (-54.8019, -68.3030, "Provincia de Tierra del Fuego, Argentina", 7, "Ushuaia"),
    "Tucumán": (-26.8083, -65.2176, "Provincia de Tucumán, Argentina", 8, "San Miguel de Tucumán"),
}

# Nombre legible de cada variable original del modelo (para la sección de importancias).
NOMBRE_VARIABLE = {
    "surface_covered_in_m2": "Superficie cubierta",
    "surface_total_in_m2": "Superficie total",
    "lat": "Ubicación (latitud / longitud)",
    "lon": "Ubicación (latitud / longitud)",
    "place_name": "Barrio o localidad",
    "state_name": "Provincia / zona",
    "Num_Ambientes": "Ambientes",
    "Num_Banos": "Baños",
    "Tipo_Propiedad_Limpia": "Tipo de inmueble",
}

st.set_page_config(page_title="Estimador de alquileres", page_icon="🏠", layout="wide")


def foto_url(photo_id: str, width: int = 900) -> str:
    return f"https://images.unsplash.com/photo-{photo_id}?auto=format&fit=crop&w={width}&q=70"


def armar_galeria(tipo: str, ambientes: int, banos: int, semilla: str) -> list[dict]:
    """Devuelve las fotos referenciales según tipo de inmueble, ambientes y baños."""
    desfase = sum(ord(c) for c in semilla)

    def tomar(categoria: str, i: int = 0) -> str:
        lista = FOTOS[categoria]
        return lista[(desfase + i) % len(lista)]

    if tipo == "STORE":
        fotos = [{"id": tomar("local", i), "titulo": t}
                 for i, t in enumerate(["Salón principal", "Área de exhibición", "Vista interior", "Espacio comercial"])]
        fotos.append({"id": tomar("bano"), "titulo": "Baño"})
        return fotos

    fotos = [{"id": tomar(f"fachada_{tipo}"), "titulo": "Fachada"},
             {"id": tomar("sala"), "titulo": "Sala de estar"}]
    if ambientes >= 4:
        fotos.append({"id": tomar("comedor"), "titulo": "Comedor"})
    fotos.append({"id": tomar("cocina"), "titulo": "Cocina"})
    # En Argentina "ambientes" incluye la sala: dormitorios ≈ ambientes - 1.
    dormitorios = max(ambientes - 1, 1)
    for i in range(min(dormitorios, len(FOTOS["dormitorio"]))):
        fotos.append({"id": FOTOS["dormitorio"][i], "titulo": f"Dormitorio {i + 1}"})
    for i in range(min(banos, len(FOTOS["bano"]))):
        fotos.append({"id": FOTOS["bano"][(desfase + i) % len(FOTOS["bano"])],
                      "titulo": "Baño" if banos == 1 else f"Baño {i + 1}"})
    if tipo == "HOUSE":
        fotos.append({"id": tomar("exterior_HOUSE"), "titulo": "Patio / exterior"})
    return fotos


def _mover_foto(paso: int, total: int) -> None:
    st.session_state.foto_sel = ((st.session_state.get("foto_sel") or 0) + paso) % total


@st.dialog("Fotos referenciales", width="large")
def ver_fotos(fotos: list[dict]) -> None:
    total = len(fotos)
    if st.session_state.get("foto_sel") is None:
        st.session_state.foto_sel = 0
    i = st.session_state.foto_sel % total
    st.markdown(
        f'<img src="{foto_url(fotos[i]["id"], 1400)}" alt="{esc(fotos[i]["titulo"])}" '
        'style="width:100%;height:58vh;object-fit:cover;border-radius:12px;display:block">',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1, 3, 1], vertical_alignment="center")
    c1.button("◀ Anterior", on_click=_mover_foto, args=(-1, total), width="stretch")
    c2.markdown(f'<div style="text-align:center;color:#4B5563"><b>{esc(fotos[i]["titulo"])}</b>'
                f' · {i + 1} / {total}</div>', unsafe_allow_html=True)
    c3.button("Siguiente ▶", on_click=_mover_foto, args=(1, total), width="stretch")
    st.pills("Ir a la foto", options=list(range(total)), format_func=lambda k: fotos[k]["titulo"],
             key="foto_sel", label_visibility="collapsed")
    st.caption("Imágenes ilustrativas de Unsplash; no corresponden al inmueble real.")


def consulta_maps(fila: dict, coords_usuario: bool, en_localidad: bool = False) -> tuple[str, int]:
    """Texto de búsqueda y zoom para Google Maps (siempre dentro de Argentina).

    Con coordenadas del usuario o de la localidad (mediana del dataset) se centra en ese punto;
    si no, muestra la provincia o zona elegida.
    """
    if coords_usuario:
        return f'{fila["lat"]},{fila["lon"]}', 15
    if en_localidad and not math.isnan(fila["lat"]):
        return f'{fila["lat"]},{fila["lon"]}', 13
    zona = fila["state_name"] if isinstance(fila["state_name"], str) else None
    if zona in ZONAS:
        _, _, busqueda, zoom, _ = ZONAS[zona]
        return busqueda, zoom
    return "Argentina", 4


def importancias_agrupadas(modelo) -> list[tuple[str, float]]:
    """Suma la importancia de cada columna transformada por variable original."""
    try:
        nombres = modelo.named_steps["preprocessor"].get_feature_names_out()
        valores = modelo.named_steps["model"].feature_importances_
    except Exception:  # noqa: BLE001 - modelo con otra estructura
        return []
    originales = sorted(NOMBRE_VARIABLE, key=len, reverse=True)
    total: dict[str, float] = {}
    for nombre, valor in zip(nombres, valores):
        base = nombre.split("__", 1)[-1]
        variable = next((o for o in originales if base == o or base.startswith(o + "_")), base)
        etiqueta = NOMBRE_VARIABLE.get(variable, variable)
        total[etiqueta] = total.get(etiqueta, 0.0) + float(valor)
    return sorted(total.items(), key=lambda kv: kv[1], reverse=True)


# --------------------------------------------------------------------------- #
# Estilos
# --------------------------------------------------------------------------- #
CSS = """
<style>
:root{
  --accent:#F25C05; --accent-dark:#D94F00; --ink:#1F2430; --muted:#6B7280;
  --line:#E5E7EB; --soft:#F6F7F9; --ok:#0F7B5F;
}
header[data-testid="stHeader"]{background:transparent;height:0}
#MainMenu, footer{visibility:hidden}
.block-container, [data-testid="stMainBlockContainer"]{padding-top:0 !important;max-width:1180px}

/* Barra superior */
.topbar{display:flex;align-items:center;justify-content:space-between;padding:18px 4px;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:8px;font-size:1.55rem;font-weight:800;color:var(--ink);letter-spacing:-.5px}
.brand .pin{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:50% 50% 50% 0;transform:rotate(-45deg);background:var(--accent)}
.brand .pin span{transform:rotate(45deg);color:#fff;font-size:.9rem}
.brand b{color:var(--accent)}
.nav{display:flex;gap:26px;color:var(--ink);font-size:.98rem}
.nav .tag{background:var(--accent);color:#fff;padding:8px 16px;border-radius:8px;font-weight:700}

/* Portada */
.hero{position:relative;margin-top:18px;border-radius:18px;overflow:hidden;min-height:300px;
  background:
    linear-gradient(100deg, rgba(20,24,33,.82) 0%, rgba(20,24,33,.55) 45%, rgba(242,92,5,.35) 100%),
    url("https://images.unsplash.com/photo-1560448204-e02f11c3d0e2?auto=format&fit=crop&w=1600&q=70") center/cover,
    linear-gradient(120deg,#2b3140,#F25C05);
  display:flex;flex-direction:column;justify-content:center;padding:48px 52px 110px}
.hero h1{color:#fff;font-size:2.6rem;line-height:1.1;margin:0 0 10px;font-weight:800;text-shadow:0 2px 12px rgba(0,0,0,.35)}
.hero p{color:#F3F4F6;font-size:1.08rem;margin:0;max-width:620px}
.hero .pill{display:inline-block;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.35);color:#fff;
  padding:4px 12px;border-radius:999px;font-size:.82rem;margin-bottom:14px;backdrop-filter:blur(4px)}

/* Tarjeta de búsqueda superpuesta */
.st-key-search_card{background:#fff;border-radius:16px;box-shadow:0 12px 32px rgba(17,24,39,.14);
  padding:22px 26px 10px;margin:-92px 28px 0;position:relative;z-index:2;border:1px solid var(--line)}
.st-key-search_card label p{font-weight:600;color:var(--ink)}
.st-key-search_card [data-testid="stSegmentedControl"] button[aria-checked="true"],
.st-key-search_card [data-testid="stBaseButton-segmented_controlActive"]{
  background:#FFF1E8 !important;color:var(--accent) !important;border-color:var(--accent) !important}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"]{
  background:var(--accent);border:none;font-weight:700;height:44px;border-radius:10px}
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover{background:var(--accent-dark)}
.stButton{margin-top:0}

.section-title{font-size:1.15rem;font-weight:700;color:var(--ink);margin:30px 0 12px}

/* Tarjeta de resultado (estilo aviso) */
.listing{display:flex;border:1px solid var(--line);border-radius:16px;overflow:hidden;background:#fff;
  box-shadow:0 4px 16px rgba(17,24,39,.06)}
.listing .media{position:relative;flex:0 0 32%;min-width:170px;min-height:250px;display:grid;place-items:center;font-size:5.5rem;
  background:linear-gradient(135deg,#FFE3D1,#FFF6EF 60%,#F3F4F6)}
.listing .media .ribbon{position:absolute;left:0;right:0;bottom:0;background:#1D3E9E;color:#fff;font-size:.86rem;
  font-weight:700;padding:8px 16px}
.listing .body{flex:1;padding:20px 26px}
.listing .kicker{color:var(--muted);font-size:.86rem}
.listing .price{font-size:2.1rem;font-weight:800;color:var(--ink);margin:2px 0 4px}
.listing .price small{font-size:1rem;font-weight:500;color:var(--muted)}
.listing .range{color:var(--muted);font-size:.9rem;margin-bottom:10px}
.listing .feats{display:flex;gap:18px;color:var(--ink);font-size:.98rem;margin-bottom:12px;flex-wrap:wrap}
.listing .addr{font-weight:700;color:var(--ink);font-size:1.05rem}
.listing .city{color:var(--muted);margin-bottom:12px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.chip{border:1px solid #D1D5DB;border-radius:6px;padding:3px 10px;font-size:.82rem;color:#374151;background:#fff}
.listing .desc{color:#4B5563;font-size:.88rem;border-top:1px solid var(--line);padding-top:12px}

.section-title .sub{font-size:.9rem;font-weight:500;color:var(--muted);margin-left:8px}

/* Mosaico de fotos (estilo galería de aviso) */
.mosaic{display:grid;grid-template-columns:2fr 1fr 1fr;grid-template-rows:170px 170px;gap:10px;
  border-radius:16px;overflow:hidden;margin-bottom:12px}
.mosaic .tile{position:relative;overflow:hidden;background:#E5E7EB}
.mosaic .t0{grid-row:span 2}
.mosaic img{width:100%;height:100%;object-fit:cover;display:block;transition:transform .35s ease}
.mosaic .tile:hover img{transform:scale(1.04)}
.mosaic .tile span{position:absolute;left:10px;bottom:10px;background:rgba(17,24,39,.72);color:#fff;
  font-size:.78rem;padding:3px 9px;border-radius:6px}
.mosaic .more{position:absolute;inset:0;background:rgba(17,24,39,.55);color:#fff;font-weight:700;
  font-size:1.25rem;display:grid;place-items:center}
.st-key-maps_box iframe{border:0 !important;border-radius:16px;box-shadow:0 4px 16px rgba(17,24,39,.08)}
.imp-box{border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin-top:8px;background:#fff}
.imp-title{font-weight:700;color:var(--ink);margin-bottom:10px}
.imp{margin-bottom:8px}
.imp-top{display:flex;justify-content:space-between;font-size:.84rem;color:#374151}
.imp-bar{height:6px;background:#F3F4F6;border-radius:999px;overflow:hidden;margin-top:3px}
.imp-bar i{display:block;height:100%;background:var(--accent);border-radius:999px}
.imp-note{font-size:.76rem;color:var(--muted);margin-top:6px;line-height:1.35}
.maps-link{color:var(--accent) !important;font-weight:600;text-decoration:none;font-size:.92rem}
.maps-note{color:var(--muted);font-size:.85rem}

/* Tarjetas informativas */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:20px;margin-top:8px}
.info{display:flex;gap:16px;border:1px solid var(--line);border-radius:14px;padding:20px;background:#fff}
.info .ic{flex:0 0 54px;height:54px;border-radius:50%;display:grid;place-items:center;font-size:1.5rem;background:#FFF1E8}
.info h4{margin:0 0 4px;font-size:1.05rem;color:var(--ink)}
.info p{margin:0;color:var(--muted);font-size:.9rem;line-height:1.4}

.empty{border:1.5px dashed #D1D5DB;border-radius:16px;padding:34px;text-align:center;color:var(--muted);background:var(--soft)}
.foot{color:var(--muted);font-size:.82rem;text-align:center;padding:28px 0 12px;border-top:1px solid var(--line);margin-top:36px}

@media (max-width: 800px){
  .nav{display:none}
  .hero{padding:32px 24px 110px}.hero h1{font-size:1.9rem}
  .st-key-search_card{margin:-92px 6px 0;padding:16px}
  .listing{flex-direction:column}.listing .media{flex-basis:160px;min-height:160px}
  .cards{grid-template-columns:1fr}
  .mosaic{grid-template-columns:1fr 1fr;grid-template-rows:200px 120px}
  .mosaic .t0{grid-column:span 2;grid-row:auto}
  .mosaic .t3,.mosaic .t4{display:none}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Recursos
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_categories(path: str, mtime: float = 0.0) -> dict:
    # mtime forma parte de la clave de caché: si el archivo cambia, se vuelve a leer.
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fmt_usd(value: float) -> str:
    return f"USD {value:,.0f}"


def esc(value) -> str:
    return html.escape(str(value))


categorias = (load_categories(str(CATEGORIES_PATH), CATEGORIES_PATH.stat().st_mtime)
              if CATEGORIES_PATH.exists() else {})
geo = (load_categories(str(LOCALIDADES_PATH), LOCALIDADES_PATH.stat().st_mtime)
       if LOCALIDADES_PATH.exists() else {})
provincias = sorted(geo) if geo else categorias.get("provincias", [])


def localidades_de(provincia: str | None) -> list[str]:
    """Localidades de la provincia elegida (alfabéticas); sin datos geográficos, todas."""
    if geo and provincia in geo:
        return sorted(geo[provincia]["localidades"])
    return categorias.get("localidades", [])


def localidad_principal(provincia: str | None) -> str | None:
    """La localidad con más avisos de la provincia (se usa como valor inicial)."""
    if geo and provincia in geo and geo[provincia]["localidades"]:
        locs = geo[provincia]["localidades"]  # el JSON viene ordenado por cantidad de avisos
        return next((k for k, v in locs.items() if not v.get("dudosa")), next(iter(locs)))
    return None


def info_localidad(provincia: str | None, localidad: str | None) -> dict:
    if geo and provincia in geo:
        return geo[provincia]["localidades"].get(localidad, {})
    return {}


def coordenadas_referencia(provincia: str | None, localidad: str | None) -> tuple[float, float, str] | None:
    """Mediana de lat/lon de la localidad (o de la provincia) en el dataset de entrenamiento."""
    if geo and provincia in geo:
        info = geo[provincia]["localidades"].get(localidad)
        if info and info["coords_propias"]:
            return info["lat"], info["lon"], f"centro de {localidad}"
        return geo[provincia]["lat"], geo[provincia]["lon"], f"centro de {provincia}"
    if provincia in ZONAS:
        return ZONAS[provincia][0], ZONAS[provincia][1], ZONAS[provincia][4]
    return None


# --------------------------------------------------------------------------- #
# Cabecera y portada
# --------------------------------------------------------------------------- #
st.markdown(
    """
<div class="topbar">
  <div class="brand"><span class="pin"><span>⌂</span></span>estima<b>alquiler</b></div>
  <div class="nav"><span>Cómo funciona</span><span>El modelo</span><span>Datos</span>
    <span class="tag">Proyecto UPAO</span></div>
</div>
<div class="hero">
  <span class="pill">Gradient Boosting · Properati Argentina</span>
  <h1>Descubre cuánto vale el alquiler<br>de una vivienda</h1>
  <p>Ingresa las características del inmueble y obtén un precio mensual de referencia
     estimado con aprendizaje automático.</p>
</div>
""",
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.warning(
        "No se encontró `modelo/pipeline_gradient_boosting.joblib`. Exporta el pipeline completo "
        "desde Colab y colócalo en la carpeta `modelo/`."
    )

# --------------------------------------------------------------------------- #
# Tarjeta de búsqueda
# --------------------------------------------------------------------------- #
with st.container(key="search_card"):
    tipo_label = st.segmented_control(
        "Tipo de inmueble",
        options=list(TIPOS.keys()),
        default="Departamento",
        label_visibility="collapsed",
    ) or "Departamento"

    c1, c2, c3 = st.columns([1.1, 1.4, 0.7], vertical_alignment="bottom")
    with c1:
        provincia = st.selectbox(
            "Provincia / zona",
            provincias,
            index=provincias.index("Capital Federal") if "Capital Federal" in provincias else None,
            placeholder="Elige una provincia",
        )
    with c2:
        opciones_loc = localidades_de(provincia)
        inicial = localidad_principal(provincia)
        localidad = st.selectbox(
            "Barrio o localidad",
            opciones_loc,
            index=opciones_loc.index(inicial) if inicial in opciones_loc else None,
            placeholder="Escribe para buscar",
            key=f"localidad_{provincia}",  # se reinicia al cambiar de provincia
            help="Solo se muestran las localidades de la provincia elegida que aparecen en los datos.",
        )
    with c3:
        calcular = st.button("Estimar precio", type="primary", width="stretch")

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        surface_total = st.number_input("Superficie total (m²)", min_value=10.0, max_value=5000.0, value=80.0, step=5.0)
    with f2:
        num_ambientes = st.number_input("Ambientes", min_value=1, max_value=15, value=3)
    with f3:
        num_banos = st.number_input(
            "Baños", min_value=1, max_value=10, value=1,
            help="El modelo entrenado no aprendió a usar esta variable (importancia 0 %), "
                 "por eso cambiarla no altera el precio. Se usa para las fotos referenciales.",
        )
    with f4:
        surface_covered_raw = st.number_input(
            "Sup. cubierta (m²)", min_value=0.0, max_value=5000.0, value=None, step=5.0,
            placeholder="= sup. total",
            help="Es la variable que más pesa en el modelo. Si la dejas vacía se asume igual "
                 "a la superficie total.",
        )

    with st.expander("Más filtros · ubicación exacta (opcional)"):
        g1, g2 = st.columns(2)
        with g1:
            lat = st.number_input("Latitud", min_value=-56.0, max_value=-21.0, value=None,
                                  format="%.5f", placeholder="Ej. -34.58830")
        with g2:
            lon = st.number_input("Longitud", min_value=-74.0, max_value=-53.0, value=None,
                                  format="%.5f", placeholder="Ej. -58.43000")
        st.caption(
            "Si no indicas coordenadas se usa el punto central de la localidad elegida, calculado "
            "con los avisos del dataset de entrenamiento. Las coordenadas exactas mejoran la "
            "estimación porque el modelo aprende la ubicación sobre todo con latitud y longitud."
        )


# --------------------------------------------------------------------------- #
# Predicción
# --------------------------------------------------------------------------- #
if "resultado" not in st.session_state:
    st.session_state.resultado = None

if calcular:
    problemas = []
    if surface_covered_raw is not None and surface_covered_raw > surface_total:
        problemas.append("La superficie cubierta no puede superar la superficie total.")
    if (lat is None) != (lon is None):
        problemas.append("Indica latitud y longitud juntas, o deja ambas vacías.")
    if not MODEL_PATH.exists():
        problemas.append("Falta el archivo del modelo entrenado.")

    if problemas:
        for p in problemas:
            st.error(p)
        st.session_state.resultado = None
    else:
        tipo = TIPOS[tipo_label]
        coords_usuario = lat is not None
        referencia = None
        if coords_usuario:
            lat_m, lon_m = float(lat), float(lon)
        elif (ref := coordenadas_referencia(provincia, localidad)) is not None:
            lat_m, lon_m, referencia = ref
        else:
            lat_m = lon_m = np.nan
        fila = {
            "surface_total_in_m2": float(surface_total),
            "surface_covered_in_m2": float(surface_total if surface_covered_raw is None else surface_covered_raw),
            "lat": lat_m,
            "lon": lon_m,
            "Num_Banos": int(num_banos),
            "Num_Ambientes": int(num_ambientes),
            "Tipo_Propiedad_Limpia": tipo,
            "state_name": provincia if provincia else np.nan,
            "place_name": localidad if localidad else np.nan,
        }
        X = pd.DataFrame([fila], columns=FEATURES)
        try:
            modelo = load_model(str(MODEL_PATH))
            if hasattr(modelo, "feature_names_in_") and list(modelo.feature_names_in_) != FEATURES:
                raise ValueError("Las variables del modelo no coinciden con las del informe.")
            pred = float(modelo.predict(X)[0])
            if not math.isfinite(pred):
                raise ValueError("El modelo devolvió un valor no finito.")
            st.session_state.resultado = {
                "pred": pred, "fila": fila, "tipo_label": tipo_label, "X": X,
                "coords_usuario": coords_usuario, "cubierta_asumida": surface_covered_raw is None,
                "referencia": referencia,
            }
        except Exception as exc:  # noqa: BLE001 - se muestra al usuario
            st.session_state.resultado = None
            st.error("No se pudo generar la predicción con el modelo cargado.")
            st.code(str(exc), language="text")

res = st.session_state.resultado

st.markdown('<div class="section-title">Resultado de la estimación</div>', unsafe_allow_html=True)

if res is None:
    st.markdown(
        '<div class="empty">Completa los datos de la vivienda y pulsa <b>Estimar precio</b> '
        "para ver el alquiler mensual de referencia.</div>",
        unsafe_allow_html=True,
    )
else:
    fila = res["fila"]
    pred = res["pred"]
    bajo = max(pred - CV_MAE, 0)
    alto = pred + CV_MAE
    lugar = fila["place_name"] if isinstance(fila["place_name"], str) else "Localidad no indicada"
    zona = fila["state_name"] if isinstance(fila["state_name"], str) else "Provincia no indicada"
    por_m2 = pred / fila["surface_total_in_m2"]
    cubierta = (
        f'{fila["surface_covered_in_m2"]:.0f} m² cub. (= total, asumida)'
        if res["cubierta_asumida"] else f'{fila["surface_covered_in_m2"]:.0f} m² cub.'
    )
    if res["coords_usuario"]:
        coords_txt = f'Coordenadas {fila["lat"]:.4f}, {fila["lon"]:.4f}'
    elif res.get("referencia"):
        coords_txt = f'Ubicación aprox.: {res["referencia"]}'
    else:
        coords_txt = "Sin coordenadas"

    col_res, col_side = st.columns([2.3, 1], gap="large")
    with col_res:
        st.markdown(
            f"""
<div class="listing">
  <div class="media">{TIPO_ICONO.get(fila["Tipo_Propiedad_Limpia"], "🏠")}
    <div class="ribbon">Estimación IA</div>
  </div>
  <div class="body">
    <div class="kicker">{esc(res["tipo_label"])} · alquiler mensual estimado</div>
    <div class="price">{fmt_usd(pred)} <small>/ mes</small></div>
    <div class="range">Rango orientativo: {fmt_usd(bajo)} – {fmt_usd(alto)} (± MAE de validación)</div>
    <div class="feats">
      <span>{fila["surface_total_in_m2"]:.0f} m² tot.</span>
      <span>{fila["Num_Ambientes"]} amb.</span>
      <span>{fila["Num_Banos"]} {"baño" if fila["Num_Banos"] == 1 else "baños"}</span>
      <span>≈ USD {por_m2:,.1f} / m²</span>
    </div>
    <div class="addr">{esc(lugar)}</div>
    <div class="city">{esc(zona)}, Argentina</div>
    <div class="chips">
      <span class="chip">{esc(res["tipo_label"])}</span>
      <span class="chip">{esc(cubierta)}</span>
      <span class="chip">{esc(coords_txt)}</span>
    </div>
    <div class="desc">Precio de referencia calculado a partir de alquileres publicados en Properati (Argentina, 2017).
      No es una tasación profesional ni una oferta de alquiler.</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        if pred < 0:
            st.warning("El modelo generó un valor negativo, que no es válido para un alquiler. Revisa los datos.")
        info = info_localidad(zona, lugar)
        if info.get("dudosa"):
            st.warning(
                f"**Estimación poco confiable para {lugar}.** La mayoría de sus avisos en el dataset "
                "tienen títulos genéricos (\"Casas en …\"), no indican superficie y tienen una mediana de "
                f"USD {info.get('mediana_usd', 0):,.0f} al mes, muy por encima del resto del país (USD 637). "
                "Es probable que el precio se haya cargado en pesos como si fueran dólares, y el modelo "
                "aprendió ese valor inflado."
            )
        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(res["X"], width="stretch", hide_index=True)

    with col_side:
        st.metric("Precisión media del modelo (MAE)", fmt_usd(CV_MAE))
        st.metric("R² en validación cruzada", f"{CV_R2:.2f}")
        st.caption("El error crece en alquileres de precio muy alto, que son poco frecuentes en los datos.")
        pesos = importancias_agrupadas(load_model(str(MODEL_PATH)))
        if pesos:
            filas_html = "".join(
                f'<div class="imp"><div class="imp-top"><span>{esc(nombre)}</span>'
                f"<b>{valor * 100:.0f} %</b></div>"
                f'<div class="imp-bar"><i style="width:{max(valor * 100, 0.5):.1f}%"></i></div></div>'
                for nombre, valor in pesos
            )
            st.markdown(
                '<div class="imp-box"><div class="imp-title">¿Qué pesa en el precio?</div>'
                f"{filas_html}<div class=\"imp-note\">Importancia de cada variable en el modelo "
                "entrenado. Las que marcan 0 % no cambian la estimación.</div></div>",
                unsafe_allow_html=True,
            )

    # ---------------- Galería de fotos referenciales ---------------- #
    fotos = armar_galeria(fila["Tipo_Propiedad_Limpia"], fila["Num_Ambientes"], fila["Num_Banos"], lugar)
    visibles = fotos[:5]
    restantes = len(fotos) - len(visibles)
    tiles = []
    for k, foto in enumerate(visibles):
        extra = (f'<div class="more">+{restantes} fotos</div>'
                 if k == len(visibles) - 1 and restantes > 0 else "")
        tiles.append(
            f'<div class="tile t{k}"><img src="{foto_url(foto["id"], 1000 if k == 0 else 500)}" '
            f'alt="{esc(foto["titulo"])}" loading="lazy"><span>{esc(foto["titulo"])}</span>{extra}</div>'
        )
    dormitorios = max(fila["Num_Ambientes"] - 1, 1) if fila["Tipo_Propiedad_Limpia"] != "STORE" else 0
    detalle = (f'{fila["Num_Ambientes"]} ambientes · {dormitorios} '
               f'{"dormitorio" if dormitorios == 1 else "dormitorios"} · {fila["Num_Banos"]} '
               f'{"baño" if fila["Num_Banos"] == 1 else "baños"}') if dormitorios else "Local comercial"
    st.markdown(
        f'<div class="section-title">Fotos referenciales <span class="sub">{esc(detalle)}</span></div>'
        f'<div class="mosaic n{len(visibles)}">{"".join(tiles)}</div>',
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns([1, 2.6], vertical_alignment="center")
    with b1:
        if st.button(f"📷 Ver todas las fotos ({len(fotos)})", width="stretch"):
            st.session_state.foto_sel = 0
            ver_fotos(fotos)
    with b2:
        st.caption("Imágenes ilustrativas (Unsplash) según el tipo de inmueble y su distribución; "
                   "no corresponden a la vivienda real.")

    # ---------------- Mapa de Google Maps ---------------- #
    en_localidad = bool(res.get("referencia")) and res["referencia"] == f"centro de {lugar}"
    consulta, zoom = consulta_maps(fila, res["coords_usuario"], en_localidad)
    q = urllib.parse.quote(consulta)
    zona_txt = ZONAS[zona][2] if zona in ZONAS else f"{zona}, Argentina"
    if res["coords_usuario"]:
        subtitulo = f"Coordenadas {consulta}"
    else:
        subtitulo = f"{lugar} · {zona_txt}"
    st.markdown(
        f'<div class="section-title">Ubicación <span class="sub">{esc(subtitulo)}</span></div>',
        unsafe_allow_html=True,
    )
    maps_embed = f"https://maps.google.com/maps?q={q}&z={zoom}&hl=es&output=embed"
    with st.container(key="maps_box"):
        if hasattr(st, "iframe"):
            st.iframe(maps_embed, height=380)
        else:  # versiones anteriores de Streamlit
            components.iframe(maps_embed, height=380)
    st.markdown(
        f'<a class="maps-link" href="https://www.google.com/maps/search/?api=1&query={q}" '
        'target="_blank" rel="noopener">Abrir en Google Maps ↗</a>'
        + ("" if res["coords_usuario"] else
           ('<span class="maps-note"> · Punto central de la localidad según los avisos del dataset, '
            "no la dirección exacta.</span>" if en_localidad else
            '<span class="maps-note"> · Vista general de la provincia o zona elegida.</span>')),
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Tarjetas informativas
# --------------------------------------------------------------------------- #
st.markdown('<div class="section-title">Sobre esta herramienta</div>', unsafe_allow_html=True)
st.markdown(
    f"""
<div class="cards">
  <div class="info"><div class="ic">🧭</div><div><h4>Cómo funciona</h4>
    <p>Usa 9 variables: superficie total y cubierta, ambientes, baños, tipo, provincia, localidad y coordenadas.</p></div></div>
  <div class="info"><div class="ic">📊</div><div><h4>El modelo</h4>
    <p>Gradient Boosting elegido frente a Regresión Lineal y Random Forest. Validación cruzada de 5 folds:
       MAE {fmt_usd(CV_MAE)}, RMSE {fmt_usd(CV_RMSE)}.</p></div></div>
  <div class="info"><div class="ic">🗂️</div><div><h4>Los datos</h4>
    <p>13 402 avisos de alquiler de Properati Argentina. Los resultados no se trasladan directamente al mercado peruano.</p></div></div>
</div>
<div class="foot">Proyecto académico — Aprendizaje Estadístico · Universidad Privada Antenor Orrego · Trujillo 2026<br>
  Los datos ingresados no se almacenan.</div>
""",
    unsafe_allow_html=True,
)
