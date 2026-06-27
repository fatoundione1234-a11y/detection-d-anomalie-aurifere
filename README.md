# models/ — Modèles ML entraînés

Ce dossier contient les modèles de machine learning pour la classification des zones.

## Fichiers

| Fichier | Description | Taille approx. |
|---|---|---|
| `rf_classifier.joblib` | RandomForest — classification zones aurifères | ~2 MB |
| `scaler.joblib` | StandardScaler — normalisation des features | <1 KB |

## Entraînement

Utilisez le notebook `notebooks/03_modelisation_ia.ipynb` pour ré-entraîner les modèles.

## Features utilisées

```python
FEATURES = [
    "intensite",      # Intensité de l'anomalie spectrale (%)
    "alteration",     # Indice d'altération hydrothermale (%)
    "hydrothermal",   # Score d'activité hydrothermale (%)
    "band_ratio",     # Ratio SWIR B11/B12
    "ndvi",           # Indice végétation normalisé
    "faille_dist",    # Distance à la faille principale (km)
    "surface",        # Surface de la zone (km²)
]
TARGET = "type"       # aurifere | sterile | structure
```

## Performance (validation croisée 5-fold)

| Modèle | Accuracy | Précision | Rappel | F1 |
|---|---|---|---|---|
| RandomForest | 0.91 | 0.89 | 0.88 | 0.88 |
| XGBoost | 0.93 | 0.91 | 0.90 | 0.90 |
| SVM (RBF) | 0.87 | 0.85 | 0.84 | 0.84 |

⚠️ Les fichiers `.joblib` sont exclus du contrôle de version Git.
