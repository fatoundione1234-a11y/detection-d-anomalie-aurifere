# ============================================================
# GeoSat Kédougou — tests/test_scoring.py
# Tests unitaires pour le modèle de scoring
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import pytest
from utils.scoring import compute_score, classify_priority, rank_zones, get_feature_importance


ZONE_AURIFERE = pd.Series({
    "nom":"Falémé Nord","type":"aurifere","intensite":92,"hydrothermal":91,
    "alteration":88,"faille_dist":0.4,"band_ratio":3.21,"surface":14.2,
    "ndvi":-0.12,"confiance":94,"priorite":"HAUTE","mineraux":"Limonite",
    "structure":"Cisaillement NE-SW","lat":12.85,"lng":-12.18,
})
ZONE_STERILE = pd.Series({
    "nom":"Sabodala Est","type":"sterile","intensite":28,"hydrothermal":15,
    "alteration":22,"faille_dist":4.2,"band_ratio":1.42,"surface":8.7,
    "ndvi":0.18,"confiance":78,"priorite":"FAIBLE","mineraux":"Quartz",
    "structure":"Intrusion granitique","lat":12.71,"lng":-11.97,
})
ZONES_DF = pd.DataFrame([ZONE_AURIFERE, ZONE_STERILE])


class TestComputeScore:
    def test_score_aurifere_eleve(self):
        """Zone aurifère avec bonnes métriques → score élevé (>75)."""
        score = compute_score(ZONE_AURIFERE)
        assert score > 75

    def test_score_sterile_faible(self):
        """Zone stérile → score faible (<40)."""
        score = compute_score(ZONE_STERILE)
        assert score < 40

    def test_score_plage_valide(self):
        """Score toujours entre 0 et 100."""
        for zone in [ZONE_AURIFERE, ZONE_STERILE]:
            s = compute_score(zone)
            assert 0 <= s <= 100

    def test_score_poids_personnalises(self):
        """Score recalculé correctement avec poids personnalisés."""
        weights = {"intensite":0.5,"hydrothermal":0.2,"alteration":0.15,"faille_dist":0.1,"band_ratio":0.05}
        s1 = compute_score(ZONE_AURIFERE, weights)
        s2 = compute_score(ZONE_AURIFERE)
        assert s1 != s2  # Doit différer avec des poids différents

    def test_score_faille_tres_proche(self):
        """Faille très proche → bonus de proximité maximum."""
        z = ZONE_AURIFERE.copy()
        z["faille_dist"] = 0.0
        s = compute_score(z)
        assert s > compute_score(ZONE_STERILE)


class TestClassifyPriority:
    def test_haute_priorite(self):
        assert classify_priority(85) == "HAUTE"

    def test_moyenne_priorite(self):
        assert classify_priority(65) == "MOYENNE"

    def test_faible_priorite(self):
        assert classify_priority(40) == "FAIBLE"

    def test_nulle_priorite(self):
        assert classify_priority(10) == "NULLE"

    def test_seuil_frontiere_haute(self):
        assert classify_priority(80) == "HAUTE"

    def test_seuil_frontiere_moyenne(self):
        assert classify_priority(55) == "MOYENNE"


class TestRankZones:
    def test_tri_decroissant(self):
        """Zones triées par score décroissant."""
        ranked = rank_zones(ZONES_DF)
        scores = ranked["score_ia"].tolist()
        assert scores == sorted(scores, reverse=True)

    def test_colonnes_ajoutees(self):
        """Colonnes score_ia et priorite_ia ajoutées."""
        ranked = rank_zones(ZONES_DF)
        assert "score_ia" in ranked.columns
        assert "priorite_ia" in ranked.columns

    def test_aurifere_premier(self):
        """Zone aurifère doit avoir un meilleur rang que stérile."""
        ranked = rank_zones(ZONES_DF)
        assert ranked.iloc[0]["type"] == "aurifere"

    def test_pas_de_modification_original(self):
        """Le DataFrame original ne doit pas être modifié."""
        original_cols = list(ZONES_DF.columns)
        _ = rank_zones(ZONES_DF)
        assert list(ZONES_DF.columns) == original_cols


class TestFeatureImportance:
    def test_structure_retournee(self):
        """Doit retourner un DataFrame avec les colonnes attendues."""
        fi = get_feature_importance()
        assert isinstance(fi, pd.DataFrame)
        assert "indicateur" in fi.columns
        assert "poids" in fi.columns
        assert "poids_pct" in fi.columns

    def test_somme_poids(self):
        """La somme des poids doit être ≈ 1.0."""
        fi = get_feature_importance()
        assert abs(fi["poids"].sum() - 1.0) < 0.001

    def test_somme_pct(self):
        """La somme des pourcentages doit être ≈ 100."""
        fi = get_feature_importance()
        assert abs(fi["poids_pct"].sum() - 100.0) < 0.1

    def test_tri_decroissant(self):
        """Indicateurs triés par poids décroissant."""
        fi = get_feature_importance()
        assert fi["poids"].tolist() == sorted(fi["poids"].tolist(), reverse=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
