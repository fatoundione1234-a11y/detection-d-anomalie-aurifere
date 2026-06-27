# ============================================================
# GeoSat Kédougou — utils/satellite_api.py
# Connexion et téléchargement images satellitaires
# ============================================================

import os
import requests
from datetime import datetime, timedelta
from typing import Optional, List, Tuple
from pathlib import Path
import json

try:
    from sentinelsat import SentinelAPI
    SENTINELSAT_AVAILABLE = True
except ImportError:
    SENTINELSAT_AVAILABLE = False

try:
    import landsatxplore.api
    LANDSAT_AVAILABLE = True
except ImportError:
    LANDSAT_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
# PARAMÈTRES KÉDOUGOU
# ─────────────────────────────────────────────────────────────
KEDOUGOU_BBOX = {
    "min_lat": 12.40, "max_lat": 13.00,
    "min_lng": -12.70, "max_lng": -11.60,
}
KEDOUGOU_WKT = (
    "POLYGON((-12.70 12.40,-11.60 12.40,-11.60 13.00,-12.70 13.00,-12.70 12.40))"
)


# ─────────────────────────────────────────────────────────────
# SENTINEL-2
# ─────────────────────────────────────────────────────────────

class Sentinel2Client:
    """Client d'accès aux images Sentinel-2 via Copernicus Open Access Hub."""

    HUB_URL = "https://scihub.copernicus.eu/dhus"

    def __init__(self):
        self.user = os.getenv("SENTINEL_USER")
        self.password = os.getenv("SENTINEL_PASSWORD")
        self._api = None

    def connect(self) -> bool:
        """Établit la connexion à l'API Copernicus."""
        if not SENTINELSAT_AVAILABLE:
            raise ImportError("sentinelsat non installé. Lancez : pip install sentinelsat")
        if not self.user or not self.password:
            raise ValueError(
                "Variables SENTINEL_USER et SENTINEL_PASSWORD manquantes dans .env"
            )
        self._api = SentinelAPI(self.user, self.password, self.HUB_URL)
        return True

    def search_images(
        self,
        date_start: str = None,
        date_end: str = None,
        cloud_cover_max: int = 20,
        platform: str = "Sentinel-2",
    ) -> dict:
        """
        Recherche les images disponibles sur la région de Kédougou.

        Args:
            date_start:      Date début (format YYYY-MM-DD). Défaut: -90 jours
            date_end:        Date fin (format YYYY-MM-DD). Défaut: aujourd'hui
            cloud_cover_max: Couverture nuageuse max (%)
            platform:        Plateforme (Sentinel-2)

        Returns:
            Dict des produits trouvés
        """
        if not self._api:
            self.connect()

        date_end   = date_end   or datetime.now().strftime("%Y%m%d")
        date_start = date_start or (datetime.now() - timedelta(days=90)).strftime("%Y%m%d")

        products = self._api.query(
            area=KEDOUGOU_WKT,
            date=(date_start, date_end),
            platformname=platform,
            cloudcoverpercentage=(0, cloud_cover_max),
            producttype="S2MSI2A",  # Level-2A (surface reflectance)
        )
        return products

    def download_image(self, product_id: str, output_dir: str = "data/raw/") -> Path:
        """Télécharge une image Sentinel-2 par son ID produit."""
        if not self._api:
            self.connect()
        os.makedirs(output_dir, exist_ok=True)
        self._api.download(product_id, directory_path=output_dir)
        return Path(output_dir)

    def get_quicklook(self, product_id: str) -> bytes:
        """Télécharge l'aperçu (quicklook) d'une image sans télécharger le produit complet."""
        if not self._api:
            self.connect()
        return self._api.download_quicklook(product_id)


# ─────────────────────────────────────────────────────────────
# LANDSAT-9
# ─────────────────────────────────────────────────────────────

class Landsat9Client:
    """Client d'accès aux images Landsat-9 via USGS EarthExplorer."""

    def __init__(self):
        self.username = os.getenv("USGS_USERNAME")
        self.password = os.getenv("USGS_PASSWORD")
        self._api = None

    def connect(self) -> bool:
        """Connexion à l'API USGS."""
        if not LANDSAT_AVAILABLE:
            raise ImportError("landsatxplore non installé. Lancez : pip install landsatxplore")
        if not self.username or not self.password:
            raise ValueError("Variables USGS_USERNAME et USGS_PASSWORD manquantes dans .env")
        self._api = landsatxplore.api.API(self.username, self.password)
        return True

    def search_images(
        self,
        date_start: str = None,
        date_end: str = None,
        cloud_cover_max: int = 20,
    ) -> List[dict]:
        """Recherche les images Landsat-9 disponibles sur Kédougou."""
        if not self._api:
            self.connect()

        date_end   = date_end   or datetime.now().strftime("%Y-%m-%d")
        date_start = date_start or (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")

        scenes = self._api.search(
            dataset="landsat_ot_c2_l2",   # Collection 2 Level-2
            bbox=[
                KEDOUGOU_BBOX["min_lng"], KEDOUGOU_BBOX["min_lat"],
                KEDOUGOU_BBOX["max_lng"], KEDOUGOU_BBOX["max_lat"],
            ],
            start_date=date_start,
            end_date=date_end,
            max_cloud_cover=cloud_cover_max,
            max_results=50,
        )
        return scenes

    def disconnect(self):
        if self._api:
            self._api.logout()


# ─────────────────────────────────────────────────────────────
# SENTINEL HUB (API rapide via OGC/Process API)
# ─────────────────────────────────────────────────────────────

class SentinelHubClient:
    """
    Client Sentinel Hub pour accès rapide sans téléchargement.
    Utilise l'API Process pour récupérer des tuiles à la demande.
    """

    TOKEN_URL = "https://services.sentinel-hub.com/oauth/token"
    PROCESS_URL = "https://services.sentinel-hub.com/api/v1/process"

    def __init__(self):
        self.client_id     = os.getenv("SENTINEL_HUB_CLIENT_ID")
        self.client_secret = os.getenv("SENTINEL_HUB_CLIENT_SECRET")
        self._token = None

    def _get_token(self) -> str:
        """Récupère le token OAuth2 Sentinel Hub."""
        if not self.client_id or not self.client_secret:
            raise ValueError("Variables SENTINEL_HUB_CLIENT_ID/SECRET manquantes dans .env")
        resp = requests.post(self.TOKEN_URL, data={
            "grant_type":    "client_credentials",
            "client_id":     self.client_id,
            "client_secret": self.client_secret,
        })
        resp.raise_for_status()
        self._token = resp.json()["access_token"]
        return self._token

    def get_true_color_image(
        self,
        bbox: Tuple[float,float,float,float] = None,
        date: str = None,
        width: int = 512,
        height: int = 512,
    ) -> bytes:
        """
        Récupère une image en couleurs naturelles (RGB) via Process API.

        Args:
            bbox:   (min_lng, min_lat, max_lng, max_lat)
            date:   Date cible (YYYY-MM-DD), défaut: -30 jours
            width:  Largeur image en pixels
            height: Hauteur image en pixels

        Returns:
            Bytes de l'image PNG
        """
        if not self._token:
            self._get_token()

        bbox = bbox or (
            KEDOUGOU_BBOX["min_lng"], KEDOUGOU_BBOX["min_lat"],
            KEDOUGOU_BBOX["max_lng"], KEDOUGOU_BBOX["max_lat"],
        )
        date = date or (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

        payload = {
            "input": {
                "bounds": {"bbox": list(bbox), "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"}},
                "data": [{"type": "sentinel-2-l2a", "dataFilter": {
                    "timeRange": {"from": f"{date}T00:00:00Z", "to": f"{date}T23:59:59Z"},
                    "maxCloudCoverage": 20,
                }}],
            },
            "output": {"width": width, "height": height, "responses": [{"identifier":"default","format":{"type":"image/png"}}]},
            "evalscript": """
                //VERSION=3
                function setup() { return {input:["B04","B03","B02"], output:{bands:3}}; }
                function evaluatePixel(s) { return [2.5*s.B04, 2.5*s.B03, 2.5*s.B02]; }
            """,
        }
        resp = requests.post(
            self.PROCESS_URL,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()
        return resp.content


# ─────────────────────────────────────────────────────────────
# HELPERS PUBLICS
# ─────────────────────────────────────────────────────────────

def check_credentials() -> dict:
    """
    Vérifie quelles clés API sont configurées dans l'environnement.

    Returns:
        Dict avec statut pour chaque API
    """
    return {
        "sentinel2":     bool(os.getenv("SENTINEL_USER") and os.getenv("SENTINEL_PASSWORD")),
        "landsat":       bool(os.getenv("USGS_USERNAME") and os.getenv("USGS_PASSWORD")),
        "sentinel_hub":  bool(os.getenv("SENTINEL_HUB_CLIENT_ID")),
        "mapbox":        bool(os.getenv("MAPBOX_TOKEN")),
    }


def get_sentinel2_client() -> Sentinel2Client:
    return Sentinel2Client()

def get_landsat9_client() -> Landsat9Client:
    return Landsat9Client()

def get_sentinel_hub_client() -> SentinelHubClient:
    return SentinelHubClient()
