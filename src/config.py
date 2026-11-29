"""Configuration partagée : chemins, tables, cible et registre MLflow."""

import os
from pathlib import Path

import pandas as pd

from src.simulation import TABLE_MACHINES as TABLE_MACHINES
from src.simulation import TABLE_TECHNICIENS as TABLE_TECHNICIENS
from src.simulation import TABLE_TELEMETRIE

RACINE = Path(__file__).resolve().parent.parent
DONNEES = RACINE / "data"  # tout ce qui est généré : base DuckDB, registre MLflow et ses artefacts
CHEMIN_DB: Path = DONNEES / "raw" / "gdiz_maintenance.db"
CHEMIN_INTERVENTIONS = DONNEES / "interventions.duckdb"  # écrite par l'API : séparée de la télémétrie
TABLE, TABLE_PREDICTIONS = TABLE_TELEMETRIE, "predictions"  # tables écrites par la simulation
PAS = pd.Timedelta("30min")
JOURS_PREDICTIONS = 60  # seuls les 60 derniers jours sont scorés : dernier risque et courbe de la fiche machine
CIBLE = "cible_h120_predictible"

# Registre MLflow sans serveur : une base SQLite et un dossier d'artefacts, en chemins absolus (mêmes depuis notebooks/)
URI_MLFLOW = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{DONNEES / 'mlflow.db'}")
ARTEFACTS_MLFLOW = (DONNEES / "mlruns").as_uri()
NOM_EXPERIENCE, NOM_MODELE, ALIAS_CHAMPION = "GDIZ_Predictive_Maintenance", "LGBM_Predictive_Maintenance", "champion"
