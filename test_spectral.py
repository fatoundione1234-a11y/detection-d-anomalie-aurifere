# ============================================================
# GeoSat Kédougou — tests/test_spectral.py
# Tests unitaires pour les indices spectraux
# ============================================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pytest
from utils.spectral import (
    compute_ndvi, compute_ndwi, compute_swir_ratio,
    compute_gossan_index, compute_alteration_index,
    interpret_ndvi, interpret_swir,
)


class TestNDVI:
    def test_ndvi_vegetation_dense(self):
        """Végétation dense → NDVI proche de 1."""
        ndvi = compute_ndvi(b4=0.05, b8=0.45)
        assert 0.7 < ndvi < 1.0

    def test_ndvi_sol_denude(self):
        """Sol dénudé / altéré → NDVI négatif ou proche de 0."""
        ndvi = compute_ndvi(b4=0.20, b8=0.10)
        assert ndvi < 0.0

    def test_ndvi_plage_valide(self):
        """NDVI doit toujours être dans [-1, 1]."""
        for b4, b8 in [(0.1, 0.3), (0.4, 0.1), (0.0, 0.5), (0.5, 0.5)]:
            ndvi = compute_ndvi(b4=b4, b8=b8)
            if not np.isnan(ndvi):
                assert -1.0 <= ndvi <= 1.0

    def test_ndvi_division_zero(self):
        """B4 + B8 = 0 → NaN (pas d'erreur)."""
        ndvi = compute_ndvi(b4=0.0, b8=0.0)
        assert np.isnan(ndvi)

    def test_ndvi_array(self):
        """NDVI doit fonctionner sur des arrays numpy."""
        b4 = np.array([0.1, 0.2, 0.3])
        b8 = np.array([0.4, 0.3, 0.1])
        ndvi = compute_ndvi(b4, b8)
        assert ndvi.shape == (3,)


class TestSWIRRatio:
    def test_swir_alteration_forte(self):
        """Ratio > 2.5 → forte altération hydrothermale."""
        ratio = compute_swir_ratio(b11=0.50, b12=0.18)
        assert ratio > 2.5

    def test_swir_roche_fraiche(self):
        """Ratio < 1.5 → roche peu altérée."""
        ratio = compute_swir_ratio(b11=0.20, b12=0.20)
        assert ratio <= 1.5

    def test_swir_division_zero(self):
        """B12 = 0 → NaN."""
        ratio = compute_swir_ratio(b11=0.3, b12=0.0)
        assert np.isnan(ratio)


class TestGossanIndex:
    def test_gossan_eleve(self):
        """Gossan Index élevé sur zones d'oxydes de fer."""
        gi = compute_gossan_index(b4=0.30, b2=0.08)
        assert gi > 2.0

    def test_gossan_normal(self):
        """Valeur modérée sur roche normale."""
        gi = compute_gossan_index(b4=0.12, b2=0.10)
        assert 0.5 < gi < 2.5


class TestInterprétations:
    def test_interpret_ndvi_sol_denude(self):
        msg = interpret_ndvi(-0.10)
        assert "favorable" in msg.lower() or "dénudé" in msg.lower()

    def test_interpret_ndvi_vegetation_dense(self):
        msg = interpret_ndvi(0.70)
        assert "masque" in msg.lower() or "dense" in msg.lower()

    def test_interpret_swir_forte(self):
        msg = interpret_swir(3.2)
        assert "forte" in msg.lower() or "prioritaire" in msg.lower()

    def test_interpret_swir_faible(self):
        msg = interpret_swir(1.2)
        assert "peu" in msg.lower() or "faible" in msg.lower()


class TestAlterationIndex:
    def test_alteration_forte_zone_aurifere(self):
        """Zone aurifère typique → indice d'altération élevé."""
        idx = compute_alteration_index(b4=0.14, b8=0.10, b11=0.42, b12=0.13)
        assert idx > 60

    def test_alteration_faible_zone_sterile(self):
        """Zone stérile → indice d'altération faible."""
        idx = compute_alteration_index(b4=0.05, b8=0.40, b11=0.20, b12=0.20)
        assert idx < 40

    def test_alteration_plage(self):
        """Indice toujours entre 0 et 100."""
        for _ in range(20):
            b4  = np.random.uniform(0.01, 0.4)
            b8  = np.random.uniform(0.01, 0.6)
            b11 = np.random.uniform(0.01, 0.6)
            b12 = np.random.uniform(0.01, 0.6)
            idx = compute_alteration_index(b4, b8, b11, b12)
            assert 0 <= idx <= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
