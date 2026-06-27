# ============================================================
# GeoSat Kédougou — app.py
# Dashboard Détection Anomalies Aurifères
# Imagerie Satellitaire Sentinel-2 / Landsat-9
# ============================================================
# Auteur  : GeoSat Kédougou
# Version : 2.0.0
# Python  : 3.10+
# Run     : streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
from fpdf import FPDF
import io
import math
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# CONFIG PAGE
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GeoSat Kédougou",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Oxanium:wght@300;400;600;700;800&family=Share+Tech+Mono&display=swap');

  html, body, [class*="css"] {
    font-family: 'Courier New', monospace;
    background-color: #07111d;
    color: #e2e8f0;
  }
  .main { background-color: #07111d; }
  .block-container { padding-top: 1rem; padding-bottom: 1rem; }

  /* Header banner */
  .geo-header {
    background: linear-gradient(135deg, #0d1f35 0%, #07111d 100%);
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 10px;
    padding: 18px 24px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .geo-title {
    font-family: 'Oxanium', sans-serif;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: 4px;
    color: #f59e0b;
    margin: 0;
  }
  .geo-subtitle {
    font-size: 10px;
    color: rgba(255,255,255,0.35);
    letter-spacing: 2px;
    margin: 0;
  }

  /* Metric cards */
  .metric-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 8px;
    padding: 14px 16px;
    text-align: center;
  }
  .metric-val {
    font-family: 'Share Tech Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    margin: 0;
  }
  .metric-label {
    font-size: 9px;
    letter-spacing: 1.5px;
    color: rgba(255,255,255,0.35);
    text-transform: uppercase;
    margin: 0;
  }

  /* Zone badge */
  .badge-aurifere  { background: rgba(245,158,11,0.15); color:#f59e0b; border:1px solid rgba(245,158,11,0.35); }
  .badge-sterile   { background: rgba(148,163,184,0.1);  color:#94a3b8; border:1px solid rgba(148,163,184,0.25); }
  .badge-structure { background: rgba(56,189,248,0.1);   color:#38bdf8; border:1px solid rgba(56,189,248,0.3);  }
  .badge-prio-haute   { background:rgba(245,158,11,0.15); color:#f59e0b; }
  .badge-prio-moyenne { background:rgba(56,189,248,0.12); color:#38bdf8; }
  .badge-prio-faible  { background:rgba(148,163,184,0.1); color:#94a3b8; }
  .badge-prio-nulle   { background:rgba(71,85,105,0.2);   color:#475569; }

  .zone-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin: 2px;
  }

  /* Section titles */
  .section-title {
    font-size: 9px;
    letter-spacing: 2.5px;
    color: rgba(255,255,255,0.3);
    text-transform: uppercase;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    padding-bottom: 6px;
    margin-bottom: 12px;
  }

  /* Info row */
  .info-row {
    display: flex;
    justify-content: space-between;
    padding: 6px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 11px;
  }
  .info-key   { color: rgba(255,255,255,0.35); }
  .info-value { color: #cbd5e1; font-weight: 500; }

  /* Progress bar custom */
  .prog-wrap { background: rgba(255,255,255,0.06); border-radius: 3px; height: 5px; margin: 4px 0 10px 0; }
  .prog-bar  { height: 5px; border-radius: 3px; }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: #08111e;
    border-right: 1px solid rgba(255,255,255,0.06);
  }
  [data-testid="stSidebar"] .stSelectbox label,
  [data-testid="stSidebar"] .stRadio label { color: rgba(255,255,255,0.6) !important; font-size: 11px; }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background: rgba(255,255,255,0.02); border-radius: 6px; }
  .stTabs [data-baseweb="tab"]      { color: rgba(255,255,255,0.4); font-size: 11px; letter-spacing: 0.5px; }
  .stTabs [aria-selected="true"]    { color: #f59e0b !important; border-bottom: 2px solid #f59e0b !important; }

  /* Streamlit overrides */
  div[data-testid="metric-container"] { background: rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07); border-radius:8px; padding:10px; }
  .stDataFrame { background: rgba(255,255,255,0.02) !important; }
  h1,h2,h3 { font-family:'Oxanium',sans-serif; color:#f1f5f9; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# DONNÉES
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_zones():
    return pd.DataFrame([
        {"id":1,"nom":"Falémé Nord",       "type":"aurifere",  "lat":12.85,"lng":-12.18,"intensite":92,"surface":14.2,"ndvi":-0.12,"band_ratio":3.21,"structure":"Cisaillement NE-SW",   "mineraux":"Limonite, Goethite, Or natif",   "confiance":94,"priorite":"HAUTE",  "alteration":88,"faille_dist":0.4,"hydrothermal":91},
        {"id":2,"nom":"Sabodala Est",       "type":"sterile",   "lat":12.71,"lng":-11.97,"intensite":28,"surface":8.7, "ndvi":0.18, "band_ratio":1.42,"structure":"Intrusion granitique", "mineraux":"Quartz, Feldspath, Mica",        "confiance":78,"priorite":"FAIBLE", "alteration":22,"faille_dist":4.2,"hydrothermal":15},
        {"id":3,"nom":"Dinguiraye",         "type":"structure", "lat":12.63,"lng":-12.34,"intensite":78,"surface":22.1,"ndvi":0.05, "band_ratio":2.87,"structure":"Faille régionale NNE", "mineraux":"Pyrite, Arsenopyrite, Chlorite", "confiance":86,"priorite":"MOYENNE","alteration":74,"faille_dist":0.1,"hydrothermal":68},
        {"id":4,"nom":"Tomboronkoto",       "type":"aurifere",  "lat":12.58,"lng":-12.06,"intensite":88,"surface":18.4,"ndvi":-0.08,"band_ratio":3.05,"structure":"Anticlinal E-W",        "mineraux":"Or, Pyrite, Chalcopyrite",       "confiance":91,"priorite":"HAUTE",  "alteration":85,"faille_dist":0.6,"hydrothermal":87},
        {"id":5,"nom":"Kédougou Centre",    "type":"sterile",   "lat":12.55,"lng":-12.19,"intensite":18,"surface":5.3, "ndvi":0.34, "band_ratio":1.12,"structure":"Plaine alluviale",      "mineraux":"Argile, Sable, Limon",           "confiance":88,"priorite":"NULLE",  "alteration":8, "faille_dist":6.1,"hydrothermal":5 },
        {"id":6,"nom":"Dorsale Mako",       "type":"structure", "lat":12.87,"lng":-11.78,"intensite":71,"surface":31.6,"ndvi":0.09, "band_ratio":2.64,"structure":"Série volcanique",      "mineraux":"Basalte, Épidote, Chlorite",     "confiance":82,"priorite":"MOYENNE","alteration":65,"faille_dist":1.2,"hydrothermal":62},
        {"id":7,"nom":"Bransan Ouest",      "type":"aurifere",  "lat":12.78,"lng":-12.45,"intensite":83,"surface":11.8,"ndvi":-0.06,"band_ratio":2.95,"structure":"Zone de cisaillement",  "mineraux":"Or, Scheelite, Malachite",       "confiance":89,"priorite":"HAUTE",  "alteration":80,"faille_dist":0.3,"hydrothermal":84},
    ])

@st.cache_data
def load_spectral_bands():
    return pd.DataFrame([
        {"bande":"B1 (443nm)", "aurifere":0.06,"sterile":0.09,"structure":0.07},
        {"bande":"B2 (490nm)", "aurifere":0.08,"sterile":0.12,"structure":0.09},
        {"bande":"B3 (560nm)", "aurifere":0.12,"sterile":0.18,"structure":0.14},
        {"bande":"B4 (665nm)", "aurifere":0.14,"sterile":0.20,"structure":0.16},
        {"bande":"B5 (705nm)", "aurifere":0.22,"sterile":0.35,"structure":0.28},
        {"bande":"B6 (740nm)", "aurifere":0.28,"sterile":0.42,"structure":0.35},
        {"bande":"B7 (783nm)", "aurifere":0.31,"sterile":0.46,"structure":0.38},
        {"bande":"B8 (842nm)", "aurifere":0.34,"sterile":0.50,"structure":0.41},
        {"bande":"B11 (1610nm)","aurifere":0.42,"sterile":0.28,"structure":0.38},
        {"bande":"B12 (2190nm)","aurifere":0.51,"sterile":0.19,"structure":0.44},
    ])

@st.cache_data
def load_ndvi_history():
    mois = ["Jan","Fév","Mar","Avr","Mai","Jun","Jul","Aoû","Sep","Oct","Nov","Déc"]
    return pd.DataFrame([{
        "mois": mois[i],
        "aurifere":  round(-0.05 + math.sin(i*0.6)*0.08 - 0.03, 3),
        "sterile":   round( 0.22 + math.sin(i*0.5)*0.12, 3),
        "structure": round( 0.08 + math.sin(i*0.55)*0.06, 3),
    } for i in range(12)])

ZONES = load_zones()
SPECTRAL = load_spectral_bands()
NDVI_HIST = load_ndvi_history()

TYPE_COLOR   = {"aurifere":"#f59e0b", "sterile":"#94a3b8", "structure":"#38bdf8"}
TYPE_LABEL   = {"aurifere":"Anomalie Aurifère", "sterile":"Zone Stérile", "structure":"Structure Géologique"}
PRIO_COLOR   = {"HAUTE":"#f59e0b","MOYENNE":"#38bdf8","FAIBLE":"#94a3b8","NULLE":"#475569"}
PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="#94a3b8",
    font_family="'Courier New', monospace",
    margin=dict(t=30,b=20,l=20,r=10),
    legend=dict(bgcolor="rgba(0,0,0,0)", font_size=10),
)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:14px 0 10px 0'>
      <div style='font-family:Oxanium,sans-serif;font-size:20px;font-weight:800;
                  letter-spacing:3px;color:#f59e0b;'>⬡ GEOSAT</div>
      <div style='font-size:9px;color:rgba(255,255,255,0.3);letter-spacing:2px;'>
        KÉDOUGOU — SÉNÉGAL</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Navigation
    page = st.radio(
        "NAVIGATION",
        ["🗺️  Carte & Zones", "📊  Analyses Spectrales", "🤖  Scoring IA", "📄  Export Rapport"],
        label_visibility="visible",
    )

    st.markdown("---")
    st.markdown("<div class='section-title'>FILTRES</div>", unsafe_allow_html=True)

    filtre_type = st.multiselect(
        "Type de zone",
        options=["aurifere","sterile","structure"],
        default=["aurifere","sterile","structure"],
        format_func=lambda x: TYPE_LABEL[x],
    )
    filtre_prio = st.multiselect(
        "Priorité",
        options=["HAUTE","MOYENNE","FAIBLE","NULLE"],
        default=["HAUTE","MOYENNE","FAIBLE","NULLE"],
    )
    seuil_intensite = st.slider("Intensité minimale (%)", 0, 100, 0, 5)

    st.markdown("---")
    st.markdown("<div class='section-title'>COUCHE CARTE</div>", unsafe_allow_html=True)
    map_layer = st.radio(
        "Fond de carte",
        ["Satellite (ESRI)", "OpenStreetMap", "OpenTopoMap"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:8px;color:rgba(255,255,255,0.2);letter-spacing:1px;text-align:center;'>
      SENTINEL-2 / LANDSAT-9<br>
      Acquisition: {datetime.now().strftime('%d/%m/%Y %H:%M')} UTC<br>
      © GeoSat Kédougou v2.0
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# FILTRAGE
# ─────────────────────────────────────────────────────────────
df = ZONES[
    ZONES["type"].isin(filtre_type) &
    ZONES["priorite"].isin(filtre_prio) &
    (ZONES["intensite"] >= seuil_intensite)
].copy()


# ─────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="geo-header">
  <div style='font-size:36px;'>⬡</div>
  <div>
    <p class="geo-title">GEOSAT KÉDOUGOU</p>
    <p class="geo-subtitle">
      DÉTECTION D'ANOMALIES AURIFÈRES PAR IMAGERIE SATELLITAIRE — SÉNÉGAL ORIENTAL
    </p>
  </div>
  <div style='margin-left:auto;display:flex;gap:24px;align-items:center;'>
    <div style='text-align:center'>
      <div style='font-size:9px;color:rgba(255,255,255,0.25);letter-spacing:1.5px;'>STATUT</div>
      <div style='font-size:11px;color:#4ade80;font-weight:600;'>● LIVE</div>
    </div>
    <div style='text-align:center'>
      <div style='font-size:9px;color:rgba(255,255,255,0.25);letter-spacing:1.5px;'>SOURCE</div>
      <div style='font-size:11px;color:#38bdf8;'>Sentinel-2 / Landsat-9</div>
    </div>
    <div style='text-align:center'>
      <div style='font-size:9px;color:rgba(255,255,255,0.25);letter-spacing:1.5px;'>DATE</div>
      <div style='font-size:11px;color:#e2e8f0;'>{datetime.now().strftime('%d %b %Y')}</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# KPI CARDS
# ─────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    n = len(ZONES[ZONES["type"]=="aurifere"])
    st.markdown(f"""<div class='metric-card'>
      <p class='metric-val' style='color:#f59e0b'>{n}</p>
      <p class='metric-label'>Anomalies Aurifères</p>
    </div>""", unsafe_allow_html=True)
with k2:
    n = len(ZONES[ZONES["type"]=="sterile"])
    st.markdown(f"""<div class='metric-card'>
      <p class='metric-val' style='color:#94a3b8'>{n}</p>
      <p class='metric-label'>Zones Stériles</p>
    </div>""", unsafe_allow_html=True)
with k3:
    n = len(ZONES[ZONES["type"]=="structure"])
    st.markdown(f"""<div class='metric-card'>
      <p class='metric-val' style='color:#38bdf8'>{n}</p>
      <p class='metric-label'>Structures Géol.</p>
    </div>""", unsafe_allow_html=True)
with k4:
    n = len(ZONES[ZONES["priorite"]=="HAUTE"])
    st.markdown(f"""<div class='metric-card'>
      <p class='metric-val' style='color:#f87171'>{n}</p>
      <p class='metric-label'>Haute Priorité</p>
    </div>""", unsafe_allow_html=True)
with k5:
    avg = round(ZONES[ZONES["type"]=="aurifere"]["intensite"].mean(), 1)
    st.markdown(f"""<div class='metric-card'>
      <p class='metric-val' style='color:#a78bfa'>{avg}%</p>
      <p class='metric-label'>Intensité Moy. Aurifère</p>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════
# PAGE 1 — CARTE & ZONES
# ═════════════════════════════════════════════════════════════
if "Carte" in page:

    col_map, col_detail = st.columns([3, 2], gap="medium")

    with col_map:
        st.markdown("<div class='section-title'>CARTE INTERACTIVE — RÉGION DE KÉDOUGOU</div>", unsafe_allow_html=True)

        # Folium map
        TILES = {
            "Satellite (ESRI)": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", "ESRI"),
            "OpenStreetMap": ("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", "OSM"),
            "OpenTopoMap": ("https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png", "OTM"),
        }
        tile_url, tile_attr = TILES[map_layer]

        m = folium.Map(
            location=[12.72, -12.15],
            zoom_start=10,
            tiles=tile_url,
            attr=tile_attr,
        )

        for _, z in df.iterrows():
            color = TYPE_COLOR[z["type"]]
            radius = 8 + int(z["intensite"] / 12)
            popup_html = f"""
            <div style='font-family:monospace;font-size:12px;min-width:180px;'>
              <b style='color:{color}'>{z['nom']}</b><br>
              <span style='color:#888'>{TYPE_LABEL[z['type']]}</span><br><hr style='margin:4px 0'>
              Intensité : <b>{z['intensite']}%</b><br>
              Confiance : <b>{z['confiance']}%</b><br>
              Surface   : <b>{z['surface']} km²</b><br>
              Priorité  : <b style='color:{PRIO_COLOR[z["priorite"]]}'>{z['priorite']}</b><br>
              <i style='font-size:10px;color:#666'>{z['structure']}</i>
            </div>
            """
            folium.CircleMarker(
                location=[z["lat"], z["lng"]],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.55,
                weight=2,
                popup=folium.Popup(popup_html, max_width=220),
                tooltip=f"<b>{z['nom']}</b> — {z['intensite']}%",
            ).add_to(m)

        # Legend
        legend_html = """
        <div style='position:fixed;bottom:20px;left:20px;z-index:1000;
                    background:rgba(7,17,29,0.92);border:1px solid rgba(245,158,11,0.2);
                    border-radius:8px;padding:10px 14px;font-family:monospace;font-size:11px;'>
          <div style='color:#f59e0b;font-weight:bold;margin-bottom:6px;letter-spacing:1px'>LÉGENDE</div>
          <div><span style='color:#f59e0b'>●</span> Anomalie Aurifère</div>
          <div><span style='color:#94a3b8'>●</span> Zone Stérile</div>
          <div><span style='color:#38bdf8'>●</span> Structure Géologique</div>
          <div style='margin-top:4px;font-size:9px;color:#666'>Taille ∝ Intensité</div>
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))

        st_folium(m, width=None, height=480, returned_objects=[])

    with col_detail:
        st.markdown("<div class='section-title'>ZONES DÉTECTÉES</div>", unsafe_allow_html=True)

        zone_sel_nom = st.selectbox(
            "Sélectionner une zone pour détails",
            options=df["nom"].tolist(),
            label_visibility="collapsed",
        )
        z = df[df["nom"] == zone_sel_nom].iloc[0]
        cfg_color = TYPE_COLOR[z["type"]]

        # Zone header
        st.markdown(f"""
        <div style='padding:12px 14px;border-radius:8px;
                    background:rgba(245,158,11,0.06);
                    border:1px solid rgba(245,158,11,0.2);margin-bottom:12px;'>
          <div style='font-size:8px;color:{cfg_color};letter-spacing:2px;margin-bottom:4px;'>
            {TYPE_LABEL[z["type"]].upper()}
          </div>
          <div style='font-family:Oxanium,sans-serif;font-size:17px;font-weight:700;
                      color:#f1f5f9;margin-bottom:6px;'>{z['nom']}</div>
          <span class='zone-badge badge-prio-{z["priorite"].lower()}'>● {z["priorite"]} PRIORITÉ</span>
          <span class='zone-badge' style='background:rgba(255,255,255,0.05);
                color:rgba(255,255,255,0.5);border:1px solid rgba(255,255,255,0.1);'>
            {z["surface"]} km²
          </span>
        </div>
        """, unsafe_allow_html=True)

        # Metrics row
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Intensité", f"{z['intensite']}%")
        mc2.metric("Confiance", f"{z['confiance']}%")
        mc3.metric("NDVI", f"{z['ndvi']:.2f}")

        mc4, mc5, mc6 = st.columns(3)
        mc4.metric("Altération", f"{z['alteration']}%")
        mc5.metric("Hydrothermal", f"{z['hydrothermal']}%")
        mc6.metric("Dist. Faille", f"{z['faille_dist']} km")

        # Info rows
        st.markdown("<br>", unsafe_allow_html=True)
        for label, val in [
            ("Structure géologique", z["structure"]),
            ("Ratio SWIR (B11/B12)", str(z["band_ratio"])),
            ("Coordonnées", f"{z['lat']}°N / {abs(z['lng']):.2f}°O"),
        ]:
            st.markdown(f"""
            <div class='info-row'>
              <span class='info-key'>{label}</span>
              <span class='info-value'>{val}</span>
            </div>
            """, unsafe_allow_html=True)

        # Minerals
        st.markdown("<br><div class='section-title'>MINÉRAUX DÉTECTÉS</div>", unsafe_allow_html=True)
        for mineral in z["mineraux"].split(", "):
            st.markdown(f"""
            <span class='zone-badge badge-{z["type"]}' style='margin:2px;'>{mineral}</span>
            """, unsafe_allow_html=True)

        # Radar chart
        st.markdown("<br><div class='section-title'>PROFIL MULTIDIMENSIONNEL</div>", unsafe_allow_html=True)
        categories = ["Altération","Confiance","Intensité","Hydrothermal","SWIR","Prox.Faille"]
        values = [
            z["alteration"], z["confiance"], z["intensite"], z["hydrothermal"],
            round((z["band_ratio"]/3.5)*100),
            max(0, round(100 - z["faille_dist"]*15)),
        ]
        fig_radar = go.Figure(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            fillcolor=f"rgba{tuple(list(int(cfg_color.lstrip('#')[i:i+2], 16) for i in (0,2,4))+[0.2])}",
            line=dict(color=cfg_color, width=2),
            name=z["nom"],
        ))
        fig_radar.update_layout(
            **PLOTLY_THEME,
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,100], gridcolor="rgba(255,255,255,0.07)", tickfont_size=7),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.07)", tickfont_size=9),
            ),
            height=260,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Table des zones
    st.markdown("<div class='section-title'>TABLEAU RÉCAPITULATIF</div>", unsafe_allow_html=True)
    display_df = df[["nom","type","priorite","intensite","confiance","surface","ndvi","alteration","hydrothermal","faille_dist","structure"]].copy()
    display_df.columns = ["Nom","Type","Priorité","Intensité %","Confiance %","Surface km²","NDVI","Altération %","Hydrothermal %","Dist.Faille km","Structure"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════
# PAGE 2 — ANALYSES SPECTRALES
# ═════════════════════════════════════════════════════════════
elif "Spectrales" in page:

    st.markdown("### 📊 Analyses Spectrales — Sentinel-2")

    tab1, tab2, tab3, tab4 = st.tabs([
        "  Signatures Spectrales  ",
        "  NDVI Temporel  ",
        "  Comparaison Zones  ",
        "  Corrélation  ",
    ])

    # ── Tab 1 : Spectral signatures
    with tab1:
        st.markdown("<div class='section-title'>RÉFLECTANCE SPECTRALE PAR TYPE DE ZONE — BANDES SENTINEL-2</div>", unsafe_allow_html=True)
        fig_spec = go.Figure()
        for col, color, name in [
            ("aurifere","#f59e0b","Anomalie Aurifère"),
            ("sterile","#94a3b8","Zone Stérile"),
            ("structure","#38bdf8","Structure Géologique"),
        ]:
            fig_spec.add_trace(go.Scatter(
                x=SPECTRAL["bande"], y=SPECTRAL[col],
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=2.5),
                marker=dict(size=7, color=color),
                fill="tozeroy",
                fillcolor=color.replace("#","rgba(") + ",0.08)" if False else f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.08)",
            ))
        fig_spec.update_layout(**PLOTLY_THEME, height=420,
            xaxis=dict(title="Bande Spectrale", gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title="Réflectance (ρ)", gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_spec, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.info("**SWIR élevé (B11/B12 > 2.5)** → signature typique des zones d'altération hydrothermale aurifère. Les oxydes de fer (limonite, goethite) absorbent fortement dans le visible.")
        with c2:
            st.info("**NDVI négatif** sur les zones aurifères indique sols dénudés et altérés, favorables à la détection par imagerie. Le couvert végétal masque les anomalies spectrales.")

    # ── Tab 2 : NDVI temporel
    with tab2:
        st.markdown("<div class='section-title'>ÉVOLUTION NDVI MENSUELLE — 12 MOIS</div>", unsafe_allow_html=True)
        fig_ndvi = go.Figure()
        for col, color, name in [
            ("aurifere","#f59e0b","Aurifère"),
            ("sterile","#94a3b8","Stérile"),
            ("structure","#38bdf8","Structure"),
        ]:
            fig_ndvi.add_trace(go.Scatter(
                x=NDVI_HIST["mois"], y=NDVI_HIST[col],
                mode="lines+markers", name=name,
                line=dict(color=color, width=2),
                marker=dict(size=6),
            ))
        fig_ndvi.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.2)", annotation_text="NDVI=0 (sol nu)")
        fig_ndvi.update_layout(**PLOTLY_THEME, height=380,
            xaxis=dict(title="Mois", gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title="NDVI", gridcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_ndvi, use_container_width=True)
        st.markdown("""
        <div style='font-size:10px;color:rgba(255,255,255,0.4);padding:8px;
                    border:1px solid rgba(255,255,255,0.06);border-radius:6px;'>
        ℹ️ <b>Interprétation :</b> Les zones aurifères maintiennent un NDVI proche de 0 ou négatif
        toute l'année, confirmant l'absence de couvert végétal sur les sols altérés.
        La saison sèche (Nov–Avr) est la période optimale d'acquisition satellitaire.
        </div>
        """, unsafe_allow_html=True)

    # ── Tab 3 : Comparaison zones
    with tab3:
        st.markdown("<div class='section-title'>COMPARAISON MULTI-INDICES TOUTES ZONES</div>", unsafe_allow_html=True)
        indice = st.selectbox("Indicateur à comparer", ["intensite","confiance","alteration","hydrothermal","band_ratio","faille_dist"])
        fig_bar = go.Figure()
        for _, row in ZONES.iterrows():
            fig_bar.add_trace(go.Bar(
                x=[row["nom"]], y=[row[indice]],
                name=row["nom"],
                marker_color=TYPE_COLOR[row["type"]],
                showlegend=False,
                text=str(row[indice]),
                textposition="outside",
                textfont=dict(size=10),
            ))
        fig_bar.update_layout(**PLOTLY_THEME, height=380,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title=indice.replace("_"," ").title(), gridcolor="rgba(255,255,255,0.05)"),
            bargap=0.25,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Tab 4 : Corrélation
    with tab4:
        st.markdown("<div class='section-title'>MATRICE DE CORRÉLATION — INDICES SPECTRAUX</div>", unsafe_allow_html=True)
        corr_cols = ["intensite","confiance","alteration","hydrothermal","band_ratio","ndvi","faille_dist"]
        corr_df = ZONES[corr_cols].corr()
        fig_heat = go.Figure(go.Heatmap(
            z=corr_df.values,
            x=corr_cols, y=corr_cols,
            colorscale=[[0,"#1e3a5f"],[0.5,"#07111d"],[1,"#92400e"]],
            text=[[f"{v:.2f}" for v in row] for row in corr_df.values],
            texttemplate="%{text}",
            textfont_size=10,
            colorbar=dict(tickfont=dict(color="#94a3b8", size=9)),
        ))
        fig_heat.update_layout(**PLOTLY_THEME, height=420,
            xaxis=dict(tickfont_size=10),
            yaxis=dict(tickfont_size=10),
        )
        st.plotly_chart(fig_heat, use_container_width=True)


# ═════════════════════════════════════════════════════════════
# PAGE 3 — SCORING IA
# ═════════════════════════════════════════════════════════════
elif "Scoring" in page:

    st.markdown("### 🤖 Scoring IA — Potentiel Aurifère")
    st.markdown("""
    <div style='font-size:11px;color:rgba(255,255,255,0.4);margin-bottom:16px;
                padding:10px;border:1px solid rgba(255,255,255,0.06);border-radius:6px;'>
    Le score de potentiel aurifère est calculé à partir d'un modèle pondéré combinant
    l'intensité anomalie, l'altération hydrothermale, la proximité des failles, l'indice SWIR
    et le NDVI. Plage : 0–100.
    </div>
    """, unsafe_allow_html=True)

    # Score calculation
    def compute_score(row):
        s = (
            row["intensite"]   * 0.30 +
            row["hydrothermal"]* 0.25 +
            row["alteration"]  * 0.20 +
            min(100, max(0, 100 - row["faille_dist"] * 15)) * 0.15 +
            min(100, (row["band_ratio"] / 3.5) * 100) * 0.10
        )
        return round(s, 1)

    ZONES["score_ia"] = ZONES.apply(compute_score, axis=1)
    ZONES_sorted = ZONES.sort_values("score_ia", ascending=False)

    # Score bars
    col_scores, col_scatter = st.columns([2, 3], gap="medium")

    with col_scores:
        st.markdown("<div class='section-title'>CLASSEMENT PAR SCORE</div>", unsafe_allow_html=True)
        for _, row in ZONES_sorted.iterrows():
            color = TYPE_COLOR[row["type"]]
            bar_pct = int(row["score_ia"])
            st.markdown(f"""
            <div style='margin-bottom:12px;padding:10px 12px;border-radius:6px;
                        background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);'>
              <div style='display:flex;justify-content:space-between;margin-bottom:4px;'>
                <span style='font-size:11px;color:#e2e8f0;font-weight:600;'>{row['nom']}</span>
                <span style='font-family:Share Tech Mono,monospace;font-size:13px;color:{color};'>{row['score_ia']}</span>
              </div>
              <div style='font-size:9px;color:rgba(255,255,255,0.3);margin-bottom:4px;'>
                {TYPE_LABEL[row['type']]} — {row['priorite']}
              </div>
              <div class='prog-wrap'>
                <div class='prog-bar' style='width:{bar_pct}%;background:{color};'></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    with col_scatter:
        st.markdown("<div class='section-title'>SCORE vs INDICATEURS</div>", unsafe_allow_html=True)
        fig_scatter = px.scatter(
            ZONES,
            x="alteration", y="score_ia",
            size="surface", color="type",
            color_discrete_map=TYPE_COLOR,
            hover_name="nom",
            hover_data={"intensite":True,"confiance":True,"priorite":True},
            labels={"alteration":"Altération (%)", "score_ia":"Score IA", "type":"Type"},
            size_max=40,
        )
        fig_scatter.update_layout(**PLOTLY_THEME, height=340)
        st.plotly_chart(fig_scatter, use_container_width=True)

        # Feature importance
        st.markdown("<div class='section-title'>IMPORTANCE DES INDICATEURS</div>", unsafe_allow_html=True)
        features = pd.DataFrame({
            "Indicateur": ["Intensité anomalie","Indice hydrothermal","Altération","Proximité faille","Ratio SWIR"],
            "Poids":       [0.30, 0.25, 0.20, 0.15, 0.10],
            "Couleur":     ["#f59e0b","#fb923c","#e879f9","#a78bfa","#38bdf8"],
        })
        fig_feat = go.Figure(go.Bar(
            x=features["Poids"]*100,
            y=features["Indicateur"],
            orientation="h",
            marker_color=features["Couleur"],
            text=[f"{v*100:.0f}%" for v in features["Poids"]],
            textposition="outside",
            textfont=dict(size=10, color="#94a3b8"),
        ))
        fig_feat.update_layout(**PLOTLY_THEME, height=220,
            xaxis=dict(title="Poids (%)", gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
        )
        st.plotly_chart(fig_feat, use_container_width=True)


# ═════════════════════════════════════════════════════════════
# PAGE 4 — EXPORT RAPPORT
# ═════════════════════════════════════════════════════════════
elif "Export" in page:

    st.markdown("### 📄 Export Rapport Géologique")

    col_form, col_prev = st.columns([1, 2], gap="medium")

    with col_form:
        st.markdown("<div class='section-title'>PARAMÈTRES DU RAPPORT</div>", unsafe_allow_html=True)
        zone_pdf = st.selectbox("Zone à exporter", ZONES["nom"].tolist())
        include_spectral  = st.checkbox("Inclure données spectrales", True)
        include_reco      = st.checkbox("Inclure recommandations terrain", True)
        include_mineraux  = st.checkbox("Inclure minéraux détectés", True)
        auteur = st.text_input("Auteur / Organisme", "GeoSat Kédougou")
        ref    = st.text_input("Référence rapport", f"GSK-{datetime.now().strftime('%Y%m%d')}-001")

    with col_prev:
        z = ZONES[ZONES["nom"] == zone_pdf].iloc[0]
        cfg_c = TYPE_COLOR[z["type"]]

        st.markdown(f"""
        <div style='padding:18px;border-radius:8px;background:rgba(255,255,255,0.02);
                    border:1px solid rgba(255,255,255,0.08);'>
          <div style='font-size:8px;letter-spacing:2px;color:{cfg_c};margin-bottom:6px;'>
            APERÇU RAPPORT — {TYPE_LABEL[z["type"]].upper()}
          </div>
          <div style='font-family:Oxanium,sans-serif;font-size:18px;font-weight:700;
                      color:#f1f5f9;margin-bottom:12px;'>{z["nom"]}</div>
          <div class='info-row'><span class='info-key'>Référence</span><span class='info-value'>{ref}</span></div>
          <div class='info-row'><span class='info-key'>Date</span><span class='info-value'>{datetime.now().strftime('%d/%m/%Y')}</span></div>
          <div class='info-row'><span class='info-key'>Auteur</span><span class='info-value'>{auteur}</span></div>
          <div class='info-row'><span class='info-key'>Priorité</span><span class='info-value' style='color:{PRIO_COLOR[z["priorite"]]}'>{z["priorite"]}</span></div>
          <div class='info-row'><span class='info-key'>Score IA</span><span class='info-value'>
            {round(z["intensite"]*0.30+z["hydrothermal"]*0.25+z["alteration"]*0.20+max(0,100-z["faille_dist"]*15)*0.15+(z["band_ratio"]/3.5)*100*0.10,1)}/100
          </span></div>
          <div class='info-row'><span class='info-key'>Source satellite</span><span class='info-value'>Sentinel-2 MSI / Landsat-9 OLI</span></div>
          <div class='info-row'><span class='info-key'>Sections incluses</span><span class='info-value'>
            Métriques{'+ Spectral' if include_spectral else ''}{'+ Minéraux' if include_mineraux else ''}{'+ Recommandations' if include_reco else ''}
          </span></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    def generate_pdf(z, auteur, ref, include_spectral, include_reco, include_mineraux):
        """Generate a PDF report using fpdf2."""
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=20)

        # Header
        pdf.set_fill_color(7, 17, 29)
        pdf.rect(0, 0, 210, 40, 'F')
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_text_color(245, 158, 11)
        pdf.cell(0, 12, "", ln=True)
        pdf.cell(0, 10, "GEOSAT KEDOUGOU", ln=True, align="C")
        pdf.set_font("Helvetica", size=8)
        pdf.set_text_color(150, 150, 150)
        pdf.cell(0, 6, "RAPPORT GEOLOGIQUE — DETECTION ANOMALIES AURIFERES", ln=True, align="C")
        pdf.ln(8)

        # Info table
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(241, 245, 249)
        pdf.cell(0, 8, f"Zone : {z['nom']}", ln=True)
        pdf.set_font("Helvetica", size=9)
        pdf.set_text_color(100, 116, 139)
        for label, val in [
            ("Reference", ref), ("Date", datetime.now().strftime('%d/%m/%Y %H:%M')),
            ("Auteur", auteur), ("Type", TYPE_LABEL[z["type"]]),
            ("Priorite", z["priorite"]), ("Coordonnees", f"{z['lat']}N / {abs(z['lng']):.2f}O"),
            ("Surface", f"{z['surface']} km2"), ("Structure", z["structure"]),
        ]:
            pdf.set_text_color(100,116,139); pdf.cell(55, 6, f"{label} :", border="B")
            pdf.set_text_color(200,200,200); pdf.cell(0, 6, str(val), border="B", ln=True)
        pdf.ln(5)

        # Metrics
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(245, 158, 11)
        pdf.cell(0, 8, "INDICATEURS SPECTRAUX", ln=True)
        pdf.set_font("Helvetica", size=9)
        for label, val in [
            ("Intensite anomalie", f"{z['intensite']}%"),
            ("Confiance modele IA", f"{z['confiance']}%"),
            ("Indice NDVI", str(z['ndvi'])),
            ("Ratio SWIR B11/B12", str(z['band_ratio'])),
            ("Alteration hydrothermale", f"{z['alteration']}%"),
            ("Indice hydrothermal", f"{z['hydrothermal']}%"),
            ("Distance faille principale", f"{z['faille_dist']} km"),
        ]:
            pdf.set_text_color(100,116,139); pdf.cell(75, 6, f"{label} :", border="B")
            pdf.set_text_color(200,200,200); pdf.cell(0, 6, val, border="B", ln=True)
        pdf.ln(5)

        if include_mineraux:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(245, 158, 11)
            pdf.cell(0, 8, "MINERAUX DETECTES (SPECTROSCOPIE)", ln=True)
            pdf.set_font("Helvetica", size=9)
            pdf.set_text_color(200, 200, 200)
            pdf.multi_cell(0, 6, z["mineraux"])
            pdf.ln(3)

        if include_spectral:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(245, 158, 11)
            pdf.cell(0, 8, "ANALYSE SPECTRALE — SIGNATURE TYPE", ln=True)
            pdf.set_font("Helvetica", size=8)
            pdf.set_text_color(150, 150, 150)
            msg = ("Le ratio SWIR B11/B12 indique une forte alteration hydrothermale (>2.5). "
                   "La signature spectrale confirme la presence d'oxydes de fer (limonite, goethite) "
                   "caracteristiques des zones de mineralisations auriferes.") if z["type"]=="aurifere" else \
                  "Signature spectrale non favorable. Absence de marqueurs spectraux typiques de mineralisations."
            pdf.multi_cell(0, 5, msg)
            pdf.ln(3)

        if include_reco:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(245, 158, 11)
            pdf.cell(0, 8, "RECOMMANDATIONS TERRAIN", ln=True)
            pdf.set_font("Helvetica", size=9)
            reco = [
                ("Prospection geochimique sol", "HAUTE", "1-2 mois"),
                ("Sondages mecaniques RC/DD", "HAUTE", "3-6 mois"),
                ("Cartographie structurale", "MOYENNE", "2-3 mois"),
            ] if z["type"]=="aurifere" else [
                ("Releved structuraux", "MOYENNE", "3-4 mois"),
                ("Analyse petrographique", "FAIBLE", "6 mois"),
            ]
            for action, prio, delai in reco:
                pdf.set_text_color(100,116,139); pdf.cell(90, 6, action, border="B")
                pdf.set_text_color(200,200,200); pdf.cell(40, 6, prio, border="B")
                pdf.cell(0, 6, delai, border="B", ln=True)
            pdf.ln(3)

        # Footer
        pdf.set_font("Helvetica", size=7)
        pdf.set_text_color(80, 80, 80)
        pdf.ln(10)
        pdf.multi_cell(0, 4,
            "GeoSat Kedougou — Systeme de Detection d'Anomalies Auriferes par Imagerie Satellitaire\n"
            "Source: Sentinel-2 MSI / Landsat-9 OLI | Traitement: algorithmes IA propriétaires\n"
            "Ce rapport est genere automatiquement. Toute decision requiert validation terrain.",
            align="C"
        )

        return pdf.output()

    if st.button("⬇  Générer et télécharger le rapport PDF", use_container_width=True):
        z_row = ZONES[ZONES["nom"] == zone_pdf].iloc[0]
        with st.spinner("Génération du rapport PDF..."):
            pdf_bytes = generate_pdf(z_row, auteur, ref, include_spectral, include_reco, include_mineraux)
        st.download_button(
            label="📄  Télécharger le rapport PDF",
            data=bytes(pdf_bytes),
            file_name=f"rapport_geosat_{zone_pdf.replace(' ','_').lower()}_{datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.success(f"✅ Rapport généré pour **{zone_pdf}** — Référence : `{ref}`")

    # Export Excel
    st.markdown("---")
    st.markdown("<div class='section-title'>EXPORT DONNÉES — EXCEL</div>", unsafe_allow_html=True)
    if st.button("⬇  Exporter toutes les zones (Excel)", use_container_width=True):
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            ZONES.to_excel(writer, sheet_name="Zones", index=False)
            SPECTRAL.to_excel(writer, sheet_name="Spectral", index=False)
            NDVI_HIST.to_excel(writer, sheet_name="NDVI", index=False)
        st.download_button(
            label="📊  Télécharger le fichier Excel",
            data=output.getvalue(),
            file_name=f"geosat_kedougou_{datetime.now().strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
