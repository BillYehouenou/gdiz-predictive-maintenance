"""
Le métier : coûts et règles du superviseur (hypothèses de projet, lisibles et testées), puis les calculs servis au
tableau de bord depuis DuckDB : indicateurs par période, pannes, état du parc, fiche machine. La description de l'usine
(étape, gamme et économie de chaque machine) vient de la table machines, écrite par la simulation.
"""

from collections import Counter
from datetime import timedelta
from functools import lru_cache
from typing import Literal, get_args

import duckdb
import pandas as pd

from src.config import CHEMIN_DB, PAS, TABLE, TABLE_MACHINES, TABLE_PREDICTIONS, TABLE_TECHNICIENS
from src.donnees import DATE_TEST

PREFIXE_MACHINE = "GDIZ_TEX_M_"
TAUX_TECHNICIEN, COUT_MATIERE = 3_250, 800  # FCFA par heure, par mètre de tissu
# Valeur du modèle : une panne annoncée devient un arrêt planifié court, sans rebut ; une alerte coûte une inspection
DUREE_INTERVENTION_PLANIFIEE_H, COUT_INSPECTION = 2.0, TAUX_TECHNICIEN  # une heure de technicien, machine en marche
# Spécialité conseillée selon la famille de la cause probable ; un polyvalent convient à toutes
SPECIALITE_PAR_FAMILLE = {"Surchauffe": "Électrique", "Environnement / réseau": "Électrique"}
EQUIPES = {"matin": range(6, 14), "après-midi": range(14, 22), "nuit": [*range(22, 24), *range(0, 6)]}

CodePeriode = Literal["30j", "t4", "s2", "annee", "tout"]
PERIODES = get_args(CodePeriode)
CAPTEURS_FICHE = {  # colonne : libellé, unité, sens de l'alerte
    "vibration": ("Vibration max", "mm/s", "max"),
    "temperature_process": ("Temp. process max", "°C", "max"),
    "couple": ("Couple max", "Nm", "max"),
    "concentration_poussiere": ("Poussière max", "µg/m³", "max"),
    "niveau_tension": ("Tension min", "V", "min"),
    "vitesse_rotation": ("Vitesse de rotation max", "tr/min", "max"),
}


def numero_machine(id_machine: str) -> str | None:
    """« 20 » pour GDIZ_TEX_M_20 ; None si l'identifiant n'est pas celui d'une machine du parc."""
    return id_machine.removeprefix(PREFIXE_MACHINE) if id_machine.startswith(PREFIXE_MACHINE) else None


def lire_machines(conn: duckdb.DuckDBPyConnection) -> dict[str, dict]:
    """
    Table machines par id_machine, avec la criticité : part de la production perdue si la machine s'arrête
    (1 / machines de son étape), ramenée sur 10 pour l'étape la plus exposée.
    """
    machines = conn.execute(f"SELECT * FROM {TABLE_MACHINES}").fetchdf().set_index("id_machine").to_dict("index")
    par_etape = Counter(m["etape"] for m in machines.values())
    perte_max = max(1 / n for n in par_etape.values())
    for m in machines.values():
        m["criticite"] = round(1 / par_etape[m["etape"]] / perte_max * 10, 1)
    return machines


def cout_heure_arret(machine: dict) -> float:
    return machine["capacite_m_h"] * machine["marge_m"] + TAUX_TECHNICIEN


def lire_techniciens(conn: duckdb.DuckDBPyConnection) -> dict[str, dict]:
    return conn.execute(f"SELECT * FROM {TABLE_TECHNICIENS}").fetchdf().set_index("id_technicien").to_dict("index")


def techniciens_du_creneau(
    techniciens: dict[str, dict], debut: pd.Timestamp, famille: str | None, occupes: set
) -> list:
    """
    Techniciens de l'équipe en poste au début du créneau, disponibles s'ils n'ont pas déjà un ordre à cette heure ;
    le conseillé est le premier disponible de la spécialité qu'appelle la cause (un polyvalent à défaut).
    """
    specialite = SPECIALITE_PAR_FAMILLE.get(famille or "", "Mécanique")
    equipe = [
        {"id_technicien": i, **t, "disponible": i not in occupes, "conseille": False}
        for i, t in techniciens.items()
        if debut.hour in EQUIPES[t["equipe"]]
    ]
    rang = {specialite: 0, "Polyvalent": 1}
    candidats = sorted((t for t in equipe if t["disponible"]), key=lambda t: rang.get(t["specialite"], 2))
    if candidats:
        candidats[0]["conseille"] = True
    return equipe


def arret_moyen_par_type(conn: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Durée moyenne de réparation (h) des pannes de chaque type de machine, sur tout l'historique."""
    sql = f"SELECT type_machine, AVG(duree_reparation_h) FROM {TABLE} WHERE panne = 1 GROUP BY 1"
    return dict(conn.execute(sql).fetchall())


def valeur_panne_evitee(machine: dict, arret_moyen_h: float) -> float:
    """Production préservée par une panne évitée : capacité × marge × arrêt moyen d'une panne de ce type de machine."""
    return machine["capacite_m_h"] * machine["marge_m"] * arret_moyen_h


def duree_facturee_h(duree_reparation_h: float) -> float:
    """Durée comptée dans le coût : au moins un pas (une panne en toute fin de données a une durée nulle)."""
    return max(duree_reparation_h, PAS / pd.Timedelta("1h"))


def cout_panne(machine: dict, duree_h: float) -> float:
    """pièces + (production perdue + technicien) × durée réelle d'arrêt + tissu rebuté."""
    return machine["cout_pieces"] + cout_heure_arret(machine) * duree_h + machine["rebut_m"] * COUT_MATIERE


def gain_panne_evitee(machine: dict, duree_h: float) -> float:
    """Coût de la panne subie moins celui de l'intervention planifiée qui la remplace (pièces payées les deux fois)."""
    planifiee = machine["cout_pieces"] + cout_heure_arret(machine) * DUREE_INTERVENTION_PLANIFIEE_H
    return cout_panne(machine, duree_h) - planifiee


def sante(risque: float) -> int:
    return round(100 * (1 - risque) ** 4)


def statut(niveau: str, etat: str) -> str:
    """Statut affiché : une machine en réparation est en panne, quel que soit son risque."""
    return (
        "en_panne"
        if etat == "panne"
        else {"eleve": "panne_predite", "surveillance": "surveillance"}.get(niveau, "normal")
    )


# Règle ISO 20816-3, groupe 2 (15 à 300 kW), fixation rigide : bornes des zones A/B, B/C et C/D en mm/s RMS
ZONES_ISO_20816 = ((1.4, "A"), (2.8, "B"), (4.5, "C"))


def zone_vibration(vibration: float) -> str:
    """A machine neuve, B fonctionnement normal, C à corriger à la prochaine occasion, D dommages possibles."""
    return next((zone for borne, zone in ZONES_ISO_20816 if vibration < borne), "D")


MOIS_COURTS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def libelle_date(t: pd.Timestamp) -> str:
    """« 30 déc. 2025 · 23:30 » : date des données affichée dans l'en-tête."""
    return f"{t.day} {MOIS_COURTS[t.month - 1]} {t.year} · {t:%H:%M}"


def connexion() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(CHEMIN_DB), read_only=True)


def _ligne(conn: duckdb.DuckDBPyConnection, sql: str, parametres: list | None = None) -> tuple:
    ligne = conn.execute(sql, parametres or []).fetchone()
    assert ligne is not None
    return ligne


def fin_donnees(conn: duckdb.DuckDBPyConnection) -> pd.Timestamp:
    return pd.Timestamp(_ligne(conn, f"SELECT MAX(timestamp) FROM {TABLE}")[0])


def libelles_periodes(fin: pd.Timestamp) -> dict[str, str]:
    """Libellé court de chaque période pour le sélecteur, daté par l'année des dernières données."""
    a = fin.year
    return {"30j": "30 j", "t4": f"T4 {a}", "s2": f"S2 {a}", "annee": str(a), "tout": f"{a - 1}-{a}"}


def bornes_periode(code: str, fin: pd.Timestamp, debut_donnees: pd.Timestamp | None = None) -> dict:
    """Début et fin (exclue) de la période et de la précédente de même nature ; « tout » part du premier relevé."""
    fin_excl, a = fin.normalize() + timedelta(days=1), fin.year
    if code == "tout":
        debut = debut_donnees if debut_donnees is not None else pd.Timestamp(a - 1, 1, 1)
        return {"debut": debut, "fin": fin_excl, "libelle": f"{a - 1}-{a}", "precedente": None}
    debut_30j = fin_excl - timedelta(days=30)
    periodes = {  # début, début de la précédente, libellés
        "30j": (debut_30j, debut_30j - timedelta(days=30), "30 derniers jours", "30 jours précédents"),
        "t4": (pd.Timestamp(a, 10, 1), pd.Timestamp(a, 7, 1), f"T4 {a}", f"T3 {a}"),
        "s2": (pd.Timestamp(a, 7, 1), pd.Timestamp(a, 1, 1), f"S2 {a}", f"S1 {a}"),
        "annee": (pd.Timestamp(a, 1, 1), pd.Timestamp(a - 1, 1, 1), str(a), str(a - 1)),
    }
    if code not in periodes:
        raise ValueError(f"Période inconnue : {code}")
    debut, debut_prec, libelle, libelle_prec = periodes[code]
    return {
        "debut": debut,
        "fin": fin_excl,
        "libelle": libelle,
        "precedente": {"debut": debut_prec, "fin": debut, "libelle": libelle_prec},
    }


def evenements(conn: duckdb.DuckDBPyConnection, debut, fin, id_machine: str | None = None) -> pd.DataFrame:
    """Une ligne par panne : machine, gamme, date, cause, durée réelle de réparation (h), coût (FCFA)."""
    filtre = "AND id_machine = ?" if id_machine else ""
    df = conn.execute(
        f"""SELECT id_machine, type_machine AS gamme, timestamp AS date, mode_panne AS cause,
                   duree_reparation_h AS duree_h
            FROM {TABLE} WHERE panne = 1 AND timestamp >= ? AND timestamp < ? {filtre}
            ORDER BY date, id_machine""",
        [debut, fin] + ([id_machine] if id_machine else []),
    ).fetchdf()
    machines = lire_machines(conn)
    df["cout"] = [cout_panne(machines[m], duree_facturee_h(h)) for m, h in zip(df["id_machine"], df["duree_h"])]
    return df


def indicateurs(
    conn: duckdb.DuckDBPyConnection, debut, fin, id_machine: str | None = None, ev: pd.DataFrame | None = None
) -> dict:
    """
    Disponibilité (hors arrêts planifiés et délestages), MTBF (heures de marche / pannes), coût, heures de réparation
    et heures d'entretien préventif.
    """
    filtre = "AND id_machine = ?" if id_machine else ""
    marche, panne, entretien = _ligne(
        conn,
        f"""SELECT COUNT(*) FILTER (WHERE etat = 'marche'), COUNT(*) FILTER (WHERE etat = 'panne'),
                   COUNT(*) FILTER (WHERE etat = 'entretien')
            FROM {TABLE} WHERE timestamp >= ? AND timestamp < ? {filtre}""",
        [debut, fin] + ([id_machine] if id_machine else []),
    )
    ev = evenements(conn, debut, fin, id_machine) if ev is None else ev
    heures_marche = marche * PAS / pd.Timedelta("1h")
    return {
        "disponibilite": 1 - panne / (marche + panne) if marche + panne else None,
        "mtbf_h": heures_marche / len(ev) if len(ev) else None,
        "cout": float(ev["cout"].sum()),
        "heures_arret": float(ev["duree_h"].sum()),
        "heures_marche": heures_marche,
        "heures_entretien": entretien * PAS / pd.Timedelta("1h"),
        "pannes": len(ev),
    }


def tableau_parc(conn: duckdb.DuckDBPyConnection, code: str) -> dict:
    """Tout l'écran Parc pour une période : indicateurs (et période précédente), pannes par gamme et cause, coût."""
    debut_donnees, fin = (pd.Timestamp(v) for v in _ligne(conn, f"SELECT MIN(timestamp), MAX(timestamp) FROM {TABLE}"))
    b = bornes_periode(code, fin, debut_donnees)
    prec = b["precedente"]
    ev = evenements(conn, b["debut"], b["fin"])
    ev_prec = evenements(conn, prec["debut"], prec["fin"]) if prec else None
    periode_serie = (
        "W" if (b["fin"] - max(b["debut"], debut_donnees)).days <= 92 else "M"
    )  # hebdomadaire sur 3 mois ou moins

    def serie(evts: pd.DataFrame, debut, fin) -> list[dict]:
        index = pd.period_range(debut, fin - timedelta(days=1), freq=periode_serie)
        cout = evts.groupby(evts["date"].dt.to_period(periode_serie))["cout"].sum().reindex(index, fill_value=0.0)
        return [{"debut": p.start_time.date().isoformat(), "cout": float(v)} for p, v in cout.items()]

    return {
        "periode": {"code": code, "libelle": b["libelle"], "libelle_precedente": prec["libelle"] if prec else None},
        "indicateurs": indicateurs(conn, b["debut"], b["fin"], ev=ev),
        "indicateurs_precedents": indicateurs(conn, prec["debut"], prec["fin"], ev=ev_prec) if prec else None,
        "pannes_par_gamme": [
            {"gamme": g, "cause": c, "pannes": int(n)} for (g, c), n in ev.groupby(["gamme", "cause"]).size().items()
        ],
        "cout_serie": serie(ev, max(b["debut"], debut_donnees), b["fin"]),
        "cout_serie_precedente": serie(ev_prec, prec["debut"], prec["fin"]) if prec else [],
    }


def etat_parc(conn: duckdb.DuckDBPyConnection, seuil: float, id_machine: str | None = None) -> list[dict]:
    """
    Dernier relevé de chaque machine (ou d'une seule) : statut affiché, criticité, étape. Le risque est celui du
    dernier relevé en marche, seul état noté par le modèle (une machine en panne garde le risque d'avant sa panne).
    """
    filtre = "WHERE id_machine = ?" if id_machine else ""
    df = conn.execute(
        f"""WITH derniers AS (SELECT id_machine, MAX(timestamp) AS timestamp FROM {TABLE} {filtre} GROUP BY 1)
            SELECT t.id_machine, t.type_machine AS gamme, t.timestamp, t.etat,
                   p.probabilite_panne, p.niveau, p.cause_principale
            FROM derniers JOIN {TABLE} t USING (id_machine, timestamp)
            ASOF LEFT JOIN {TABLE_PREDICTIONS} p ON p.id_machine = t.id_machine AND p.timestamp <= t.timestamp
            ORDER BY t.id_machine""",
        [id_machine] if id_machine else [],
    ).fetchdf()
    fiches, machines = lire_machines(conn), []
    for r in df.itertuples():
        crit = fiches[r.id_machine]["criticite"]
        st = statut(r.niveau, r.etat)
        risque = float(r.probabilite_panne) if pd.notna(r.probabilite_panne) else 0.0
        machines.append(
            {
                "id_machine": r.id_machine,
                "numero": numero_machine(r.id_machine),
                "nom": fiches[r.id_machine]["nom_machine"],
                "gamme": r.gamme,
                "statut": st,
                "risque": risque,
                "criticite": crit,
                "etape": fiches[r.id_machine]["etape"],
                "cause": r.cause_principale if isinstance(r.cause_principale, str) else None,
                "sante": sante(risque),
            }
        )
    return machines


@lru_cache(maxsize=1)
def limites_capteurs() -> dict[str, float]:
    """99e centile du parc sur la période d'entraînement : repère « au-dessus de la normale » de chaque capteur."""
    with connexion() as conn:
        colonnes = ", ".join(
            f"QUANTILE_CONT({c}, {0.01 if s == 'min' else 0.99})" for c, (_, _, s) in CAPTEURS_FICHE.items()
        )
        valeurs = _ligne(conn, f"SELECT {colonnes} FROM {TABLE} WHERE timestamp < ?", [DATE_TEST])
    return {c: round(float(v), 1) for c, v in zip(CAPTEURS_FICHE, valeurs)}


def fiche_machine(conn: duckdb.DuckDBPyConnection, id_machine: str, seuil: float) -> dict | None:
    """Fiche de l'écran Machine (hors contributions SHAP, calculées par l'API qui détient le modèle)."""
    etat = next(iter(etat_parc(conn, seuil, id_machine)), None)
    if etat is None:
        return None
    fin = fin_donnees(conn)
    fin_excl = fin + PAS
    historique = evenements(conn, fin_excl - timedelta(days=365), fin_excl, id_machine)
    annee = indicateurs(conn, fin_excl - timedelta(days=365), fin_excl, id_machine)
    debut_30j = fin_excl - timedelta(days=30)
    agregats = ", ".join(f"{s.upper()}({c})" for c, (_, _, s) in CAPTEURS_FICHE.items())
    valeurs = _ligne(
        conn,
        f"SELECT {agregats}, SUM(panne) FROM {TABLE} WHERE id_machine = ? AND timestamp >= ?",
        [id_machine, debut_30j],
    )
    limites = limites_capteurs()
    capteurs = []
    for (colonne, (libelle, unite, sens)), valeur in zip(CAPTEURS_FICHE.items(), valeurs):
        hors_limite = valeur is not None and (valeur > limites[colonne] if sens == "max" else valeur < limites[colonne])
        capteurs.append(
            {
                "capteur": colonne,
                "libelle": libelle,
                "unite": unite,
                "valeur": valeur,
                "limite": limites[colonne],
                "sens": sens,
                "hors_limite": hors_limite,
            }
        )
    vibration = _ligne(  # dernier relevé en marche, pour la règle ISO 20816-3
        conn,
        f"""SELECT arg_max(vibration, timestamp) FROM {TABLE}
            WHERE id_machine = ? AND etat = 'marche' AND vibration IS NOT NULL""",
        [id_machine],
    )[0]
    machines = lire_machines(conn)
    return {
        **etat,
        "seuil": seuil,
        "machines_etape": sum(m["etape"] == etat["etape"] for m in machines.values()),
        "vibration": vibration,
        "zone_iso": zone_vibration(vibration) if vibration is not None else None,
        "historique": historique[["date", "cause"]].to_dict("records"),
        "douze_mois": annee,
        "capteurs_30j": capteurs,
        "pannes_30j": int(valeurs[-1] or 0),
    }


# Libellés lisibles des features du modèle (ex. vibration_max_24h -> « Vibration max 24 h », mm/s)
_MESURES = {
    "heures_depuis_changement_outil": ("Heures d'outil", "h"),
    "heures_depuis_maintenance": ("Depuis la dernière intervention", "h"),
    "vibration": ("Vibration", "mm/s"),
    "temperature_process": ("Temp. process", "°C"),
    "ecart_thermique": ("Écart thermique", "°C"),
    "couple": ("Couple", "Nm"),
    "concentration_poussiere": ("Poussière", "µg/m³"),
    "niveau_tension": ("Tension", "V"),
    "humidite": ("Humidité", "%"),
    "temperature_ambiante": ("Temp. atelier", "°C"),
    "vitesse_rotation": ("Vitesse", "tr/min"),
    "niveau_activite": ("Charge de production", ""),
    "precipitation_mm": ("Pluie", "mm"),
    "indicateur_coupure": ("Délestage", ""),
    "type_machine": ("Gamme", ""),
}
_SUFFIXES = {
    "_moyenne_24h": " moy. 24 h",
    "_max_24h": " max 24 h",
    "_ecart_type_24h": " écart-type 24 h",
    "_hausse_4h": " hausse 4 h",
}


def libelle_feature(feature: str) -> tuple[str, str]:
    for suffixe, texte in _SUFFIXES.items():
        if feature.endswith(suffixe):
            libelle, unite = _MESURES.get(feature.removesuffix(suffixe), (feature, ""))
            return libelle + texte, unite
    return _MESURES.get(feature, (feature, ""))
