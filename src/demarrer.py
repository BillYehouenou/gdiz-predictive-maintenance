"""
Lance tout le projet et ouvre le tableau de bord : python -m src.demarrer (make demo). Données, entraînement et scoring
seulement s'ils manquent, puis l'API. Ctrl+C arrête tout.
Avec --preparer : seulement les données, l'entraînement et le scoring manquants (démarrage du conteneur Docker).
"""

import subprocess
import sys
import threading
import webbrowser

import duckdb
import mlflow

from src.config import ALIAS_CHAMPION, CHEMIN_DB, NOM_MODELE, RACINE, TABLE_PREDICTIONS, URI_MLFLOW

URL_TABLEAU_DE_BORD = "http://localhost:8000"


def _lancer(message: str, module: str) -> None:
    print(message, flush=True)
    subprocess.run([sys.executable, "-m", module], check=True, cwd=RACINE)


def _champion_existe() -> bool:
    mlflow.set_tracking_uri(URI_MLFLOW)
    try:
        mlflow.MlflowClient().get_model_version_by_alias(NOM_MODELE, ALIAS_CHAMPION)
        return True
    except Exception:
        return False


def _predictions_existent() -> bool:
    with duckdb.connect(str(CHEMIN_DB), read_only=True) as conn:
        return bool(conn.execute(f"SELECT 1 FROM duckdb_tables() WHERE table_name = '{TABLE_PREDICTIONS}'").fetchall())


def preparer() -> None:
    """Données, entraînement et scoring, chacun seulement s'il manque."""
    if not CHEMIN_DB.exists():
        _lancer("Génération des données…", "src.simulation")
    entraine = not _champion_existe()
    if entraine:
        _lancer("Entraînement du modèle…", "src.train")
    if entraine or not _predictions_existent():
        _lancer("Scoring des 60 derniers jours…", "src.modele")


def main():
    preparer()
    if "--preparer" in sys.argv:
        return
    print(f"Tableau de bord sur {URL_TABLEAU_DE_BORD} (Ctrl+C pour tout arrêter)", flush=True)
    threading.Timer(3, webbrowser.open, [URL_TABLEAU_DE_BORD]).start()
    try:
        subprocess.run([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8000"], cwd=RACINE)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
