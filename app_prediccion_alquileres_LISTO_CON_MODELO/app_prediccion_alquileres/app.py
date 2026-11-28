"""Interfaz Streamlit (estilo portal inmobiliario) para el pipeline de Gradient Boosting.

No reentrena el modelo del informe: solo lo carga y genera predicciones.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo" / "pipeline_gradient_boosting.joblib"
CATEGORIES_PATH = BASE_DIR / "modelo" / "categorias.json"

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

st.set_page_config(page_title="Estimador de alquileres", page_icon="🏠", layout="wide")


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
def load_categories(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fmt_usd(value: float) -> str:
    return f"USD {value:,.0f}"


def esc(value) -> str:
    return html.escape(str(value))


categorias = load_categories(str(CATEGORIES_PATH)) if CATEGORIES_PATH.exists() else {}
provincias = categorias.get("provincias", [])
localidades = categorias.get("localidades", [])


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
        localidad = st.selectbox(
            "Barrio o localidad",
            localidades,
            index=localidades.index("Palermo") if "Palermo" in localidades else None,
            placeholder="Escribe para buscar (ej. Palermo)",
        )
    with c3:
        calcular = st.button("Estimar precio", type="primary", width="stretch")

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        surface_total = st.number_input("Superficie total (m²)", min_value=10.0, max_value=5000.0, value=80.0, step=5.0)
    with f2:
        num_ambientes = st.number_input("Ambientes", min_value=1, max_value=15, value=3)
    with f3:
        num_banos = st.number_input("Baños", min_value=1, max_value=10, value=1)
    with f4:
        surface_covered_raw = st.number_input(
            "Sup. cubierta (m²)", min_value=0.0, max_value=5000.0, value=None, step=5.0,
            placeholder="Opcional",
            help="Déjalo vacío si no la conoces: el modelo la imputa con la mediana de entrenamiento.",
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
            "Si no indicas coordenadas, el pipeline usa la mediana del entrenamiento. "
            "Las coordenadas mejoran la estimación porque el modelo usa la ubicación geográfica."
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
        fila = {
            "surface_total_in_m2": float(surface_total),
            "surface_covered_in_m2": np.nan if surface_covered_raw is None else float(surface_covered_raw),
            "lat": np.nan if lat is None else float(lat),
            "lon": np.nan if lon is None else float(lon),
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
            st.session_state.resultado = {"pred": pred, "fila": fila, "tipo_label": tipo_label, "X": X}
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
        f'{fila["surface_covered_in_m2"]:.0f} m² cub.'
        if not math.isnan(fila["surface_covered_in_m2"]) else "sup. cubierta no indicada"
    )
    coords_txt = (
        f'Coordenadas {fila["lat"]:.4f}, {fila["lon"]:.4f}'
        if not math.isnan(fila["lat"]) else "Sin coordenadas exactas"
    )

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
        with st.expander("Ver datos enviados al modelo"):
            st.dataframe(res["X"], width="stretch", hide_index=True)

    with col_side:
        if not math.isnan(fila["lat"]):
            st.map(pd.DataFrame({"lat": [fila["lat"]], "lon": [fila["lon"]]}), zoom=12, height=250,
                   color="#F25C05")
        st.metric("Precisión media del modelo (MAE)", fmt_usd(CV_MAE))
        st.metric("R² en validación cruzada", f"{CV_R2:.2f}")
        st.caption("El error crece en alquileres de precio muy alto, que son poco frecuentes en los datos.")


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
