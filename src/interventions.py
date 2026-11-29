"""
Ordres de travail, version minimale : créés depuis la fiche machine sur un arrêt du week-end, puis clôturés avec ce que
le technicien a trouvé. Le résultat de clôture est l'étiquette réelle de l'alerte (vraie panne évitée, dégradation ou
fausse alerte) : elle est enregistrée pour un futur réentraînement, mais pas encore utilisée par le modèle.
Base DuckDB à part : l'API y écrit, alors que la base de télémétrie reste en lecture seule pour elle.
"""

from datetime import timedelta
from typing import Literal, get_args

import duckdb
import pandas as pd

from src.config import CHEMIN_INTERVENTIONS
from src.metier import DUREE_INTERVENTION_PLANIFIEE_H

Resultat = Literal["defaut_confirme", "degradation", "rien"]
RESULTATS = get_args(Resultat)
CAUSES_REELLES = ("TWF", "HDF", "OSF", "PWF", "RNF")
HEURE_CRENEAU, NB_CRENEAUX = 8, 3  # arrêts du week-end : samedi et dimanche à 8 h

_SCHEMA = """
CREATE SEQUENCE IF NOT EXISTS seq_ordres_travail;
CREATE TABLE IF NOT EXISTS ordres_travail (
    id INTEGER PRIMARY KEY DEFAULT nextval('seq_ordres_travail'),
    id_machine VARCHAR NOT NULL,
    cree_le TIMESTAMP NOT NULL,
    creneau TIMESTAMP NOT NULL,
    cause_predite VARCHAR,
    technicien VARCHAR NOT NULL,
    statut VARCHAR NOT NULL DEFAULT 'planifie',
    resultat VARCHAR,
    cause_reelle VARCHAR,
    duree_h DOUBLE,
    commentaire VARCHAR
)"""


class ErreurIntervention(ValueError):
    """Demande impossible : créneau non proposé ou ordre déjà clôturé."""


class OrdreInconnu(ErreurIntervention):
    pass


def connexion() -> duckdb.DuckDBPyConnection:
    CHEMIN_INTERVENTIONS.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(CHEMIN_INTERVENTIONS))
    conn.execute(_SCHEMA)
    return conn


def creneaux(maintenant: pd.Timestamp, pris: list[pd.Timestamp] | tuple = ()) -> list[dict]:
    """Les prochains arrêts du week-end (atelier à l'arrêt : aucune production perdue), hors créneaux déjà pris."""
    jour, proposes = maintenant.normalize(), list[dict]()
    while len(proposes) < NB_CRENEAUX:
        jour += timedelta(days=1)
        debut = jour + timedelta(hours=HEURE_CRENEAU)
        if jour.dayofweek >= 5 and debut > maintenant and debut not in pris:
            fin = debut + timedelta(hours=DUREE_INTERVENTION_PLANIFIEE_H)
            proposes.append({"debut": debut, "fin": fin, "conseille": not proposes})
    return proposes


def lister(conn: duckdb.DuckDBPyConnection, statut: str | None = None, id_machine: str | None = None) -> list[dict]:
    filtres = {"statut": statut, "id_machine": id_machine}
    where = " AND ".join(f"{k} = ?" for k, v in filtres.items() if v) or "TRUE"
    df = conn.execute(
        f"SELECT * FROM ordres_travail WHERE {where} ORDER BY creneau, id", [v for v in filtres.values() if v]
    )
    return df.fetchdf().astype(object).where(lambda d: d.notna(), None).to_dict("records")


def lire(conn: duckdb.DuckDBPyConnection, id_ordre: int) -> dict:
    ordres = conn.execute("SELECT * FROM ordres_travail WHERE id = ?", [id_ordre]).fetchdf()
    if ordres.empty:
        raise OrdreInconnu(f"Ordre de travail inconnu : {id_ordre}")
    return ordres.astype(object).where(ordres.notna(), None).to_dict("records")[0]


def occupes(conn: duckdb.DuckDBPyConnection, creneau: pd.Timestamp) -> set[str]:
    """Techniciens qui ont déjà un ordre planifié sur ce créneau."""
    lignes = conn.execute("SELECT technicien FROM ordres_travail WHERE statut = 'planifie' AND creneau = ?", [creneau])
    return {t for (t,) in lignes.fetchall()}


def creer(
    conn, id_machine: str, creneau: pd.Timestamp, technicien: str, maintenant: pd.Timestamp, cause: str | None
) -> dict:
    """
    Un ordre planifié, seulement sur un des créneaux proposés pour cette machine et avec un technicien libre à cette
    heure (l'appelant vérifie qu'il est de l'équipe en poste).
    """
    pris = [o["creneau"] for o in lister(conn, "planifie", id_machine)]
    if pd.Timestamp(creneau) not in [c["debut"] for c in creneaux(maintenant, pris)]:
        raise ErreurIntervention(f"Créneau non proposé : {creneau}")
    if technicien in occupes(conn, creneau):
        raise ErreurIntervention(f"Technicien déjà occupé sur ce créneau : {technicien}")
    (id_ordre,) = conn.execute(
        """INSERT INTO ordres_travail (id_machine, cree_le, creneau, cause_predite, technicien)
           VALUES (?, ?, ?, ?, ?) RETURNING id""",
        [id_machine, maintenant, creneau, cause, technicien],
    ).fetchone()
    return lire(conn, id_ordre)


def cloturer(
    conn, id_ordre: int, resultat: Resultat, cause_reelle: str | None, duree_h: float, commentaire: str
) -> dict:
    """Compte rendu du technicien : l'étiquette réelle de l'alerte qui a déclenché l'ordre."""
    if lire(conn, id_ordre)["statut"] == "cloture":
        raise ErreurIntervention(f"Ordre de travail déjà clôturé : {id_ordre}")
    conn.execute(
        """UPDATE ordres_travail SET statut = 'cloture', resultat = ?, cause_reelle = ?, duree_h = ?, commentaire = ?
           WHERE id = ?""",
        [resultat, cause_reelle, duree_h, commentaire, id_ordre],
    )
    return lire(conn, id_ordre)
