"""
Météo horaire réelle de la GDIZ (6,62° N, 2,23° E), heure locale béninoise, 2024-2025 : température, humidité et pluie
de la réanalyse ERA5, poussière désertique de CAMS. Téléchargée une fois depuis Open-Meteo (CC BY 4.0) et versionnée :
la simulation tourne hors ligne.
"""

import pathlib

import pandas as pd

FICHIER_METEO = pathlib.Path(__file__).with_name("meteo_2024_2025.csv")


def lire_meteo() -> pd.DataFrame:
    """Colonnes temperature_exterieure, humidite_exterieure, precipitation_mm_h, poussiere_exterieure, indexées par l'heure."""
    return pd.read_csv(FICHIER_METEO, index_col="time", parse_dates=["time"]).astype(float)


def au_pas(meteo_horaire: pd.DataFrame, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Météo au pas de la simulation : interpolation des grandeurs continues, pluie de l'heure répartie sur ses sous-pas."""
    continues = meteo_horaire.drop(columns="precipitation_mm_h")
    df = continues.reindex(continues.index.union(timestamps)).interpolate(method="time").ffill().bfill().reindex(timestamps)
    sous_pas_par_heure = pd.Timedelta("1h") / pd.Series(timestamps).diff().median()
    cumul_heure = meteo_horaire["precipitation_mm_h"].reindex(timestamps.ceil("h")).fillna(0.0).to_numpy()
    df["precipitation_mm"] = cumul_heure / sous_pas_par_heure
    return df
