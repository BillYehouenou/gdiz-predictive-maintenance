"""
Simulation de l'atelier sur 2 ans : la météo réelle devient des conditions intérieures, l'état caché de chaque machine
(usure, encrassement, roulements) pilote des risques de panne concurrents (AI4I 2020), puis les capteurs se dégradent
(dérives, valeurs figées, trous). Seuls les capteurs et les compteurs GMAO sont écrits dans DuckDB.
Usage : python -m src.simulation
"""

import hashlib
import logging
import pathlib
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --- Configuration -------------------------------------------------------------------------------------------------

TABLE_TELEMETRIE, TABLE_MACHINES, TABLE_TECHNICIENS = "telemetrie", "machines", "techniciens"
GRAINE = 42
DATE_DEBUT = pd.Timestamp("2024-01-01")  # début de la météo versionnée
DUREE_JOURS = 730  # 2 cycles Harmattan
PAS_MINUTES = 30
PAS_HEURES = PAS_MINUTES / 60
IDS_MACHINES = [f"GDIZ_TEX_M_{i:02d}" for i in range(1, 51)]
GAMMES_MACHINES = ["L", "M", "H"]  # attribuées à tour de rôle

# Chaîne de production : étape --> machine et numéros ; la criticité en découle (part de production perdue à l'arrêt)
CHAINE = {
    "Préparation": ("Cardeuse", [4, 11, 20, 37]),
    "Filature": ("Continu à filer", [1, 5, 7, 12, 16, 19, 22, 25, 28, 31, 34, 39, 43, 47]),
    "Tissage": (
        "Métier à tisser",
        [2, 3, 6, 9, 10, 13, 14, 17, 18, 21, 23, 24, 27, 29, 32, 35, 36, 38, 40, 42, 44, 45, 48, 49],
    ),
    "Finition": ("Rameuse", [8, 15, 26, 30, 33, 41, 46, 50]),
}
# Équipe de maintenance (noms fictifs) : spécialité et équipe de travail (matin 6-14 h, après-midi 14-22 h, nuit)
TECHNICIENS = [
    {"id_technicien": "TECH-01", "nom": "K. Ahouansou", "specialite": "Mécanique", "equipe": "matin"},
    {"id_technicien": "TECH-02", "nom": "A. Dossou", "specialite": "Mécanique", "equipe": "après-midi"},
    {"id_technicien": "TECH-03", "nom": "S. Hounkpatin", "specialite": "Électrique", "equipe": "matin"},
    {"id_technicien": "TECH-04", "nom": "R. Zinsou", "specialite": "Mécanique", "equipe": "nuit"},
    {"id_technicien": "TECH-05", "nom": "M. Agossou", "specialite": "Électrique", "equipe": "après-midi"},
    {"id_technicien": "TECH-06", "nom": "F. Kpadonou", "specialite": "Polyvalent", "equipe": "nuit"},
]
# Économie de chaque gamme (FCFA) : production par heure, marge par mètre, pièces par panne, tissu rebuté au crash
GAMMES = {
    "L": {"capacite_m_h": 15, "marge_m": 400, "cout_pieces": 25_000, "rebut_m": 5},
    "M": {"capacite_m_h": 20, "marge_m": 500, "cout_pieces": 50_000, "rebut_m": 8},
    "H": {"capacite_m_h": 35, "marge_m": 650, "cout_pieces": 120_000, "rebut_m": 15},
}

# Usure outil (%) : ~12 à 16 pannes par machine sur 2 ans
INCREMENT_USURE_BASE, PLAGE_USURE_INITIALE = 0.011, (10, 70)
# TWF : seuil de rupture propre à chaque machine dans [65, 99] %, risque en rampe juste avant
SEUIL_MIN_USURE, PLAGE_SEUIL_USURE, BETA_A_SEUIL_USURE, BETA_B_SEUIL_USURE = 65.0, 34.0, 4.0, 2.0
BANDE_RAMPE_USURE, EXPOSANT_RAMPE_USURE, COEFF_RISQUE_USURE = 12.0, 3.0, 0.08
# HDF : surchauffe soutenue sur 4 h au-delà de 38 °C d'écart à l'ambiant
PAS_FENETRE_SURCHAUFFE, SEUIL_SURCHAUFFE, COEFF_RISQUE_SURCHAUFFE = 8, 38.0, 0.00035
# OSF : couple élevé sur un outil ou des roulements usés
COEFF_RISQUE_SURCHARGE, TAUX_USURE_ROULEMENTS, COEFF_VIBRATION_ROULEMENTS, POIDS_ROULEMENTS_OSF = (
    0.0018,
    0.004,
    2.0,
    0.25,
)
PROBABILITE_CHOC_COUPURE = 0.04  # PWF : choc au retour du courant
RISQUE_ALEATOIRE = 0.000018  # RNF : risque résiduel sans précurseur

# Chaleur et encrassement
FACTEUR_CHALEUR_USURE, FACTEUR_CHALEUR_ENCRASSEMENT = 3.0, 1.8  # °C à 100 %
TAUX_ENCRASSEMENT, RESIDU_ENCRASSEMENT = 0.06, 10.0  # % par pas à 100 µg/m³, reste après nettoyage
LISSAGE_TEMPERATURE, FACTEUR_TEMPERATURE_FROTTEMENT = 0.55, 25.0

# Maintenance préventive : visite aléatoire, plus probable sur une machine usée
PROBABILITE_PREVENTIVE, COEFF_RISQUE_PREVENTIF = 0.00002, 0.0001
DUREE_MEDIANE_PREVENTIVE_H, DUREE_MAX_PREVENTIVE_H, REDUCTION_ROULEMENTS_PREVENTIVE = 2.0, 8.0, 0.5

# Atelier : extérieur --> intérieur (inertie ~3 h, toiture tôle, ventilation au-delà de 38 °C)
DEMI_VIE_INERTIE_PAS, SURCHAUFFE_ATELIER_BASE, SURCHAUFFE_ATELIER_ACTIVITE = 6, 4.0, 2.5
SEUIL_VENTILATION, COEFF_HUMIDITE_CHAUFFAGE = 38.0, 0.065  # -6,5 % d'humidité relative par °C
DEMI_VIE_INFILTRATION_PAS, TAUX_INFILTRATION_POUSSIERE = 4, 0.7
POUSSIERE_FIBRES_BASE, POUSSIERE_FIBRES_ACTIVITE = 12.0, 25.0  # µg/m³ de fibres textiles

# Réseau SBEE : coupures x8 aux heures de pointe, durée moyenne ~1 h
TENSION_NOMINALE, PROBABILITE_COUPURE, MULTIPLICATEUR_POINTE, PERSISTANCE_COUPURE = 220.0, 0.0006, 8, 0.55

# Défaillances capteurs : (probabilité de début, durée moyenne en pas, sigma, plage de durée)
RAFALE_NAN = (0.0024, 3.0, 0.6, (1, 24))
CAPTEUR_BLOQUE = (0.00025, 12.0, 1.0, (2, 96))
DERIVE_CAPTEUR = (0.00006, 48.0, 1.0, (12, 200))
DERIVE_MAX = 0.5  # biais final, en écarts-types du capteur

# Par gamme : L rustique sans protection, M standard, H électronique de précision avec onduleur
PARAMETRES_GAMME = {
    "L": dict(
        multiplicateur_usure=1.3,
        decalage_temperature_cible=3.0,
        bruit_vibration=0.25,
        sensibilite_poussiere=1.5,
        sensibilite_tension=0.5,
        malus_redemarrage_coupure=0.8,
        sensibilite_panne_coupure=1.0,
    ),
    "M": dict(
        multiplicateur_usure=1.0,
        decalage_temperature_cible=0.0,
        bruit_vibration=0.15,
        sensibilite_poussiere=1.0,
        sensibilite_tension=1.0,
        malus_redemarrage_coupure=0.4,
        sensibilite_panne_coupure=0.8,
    ),
    "H": dict(
        multiplicateur_usure=0.7,
        decalage_temperature_cible=-2.0,
        bruit_vibration=0.08,
        sensibilite_poussiere=0.4,
        sensibilite_tension=2.0,
        malus_redemarrage_coupure=0.2,
        sensibilite_panne_coupure=0.2,
    ),
}

# --- Météo ---------------------------------------------------------------------------------------------------------

# Météo horaire réelle de la GDIZ (6,62° N, 2,23° E), heure locale, 2024-2025 : température, humidité et pluie ERA5,
# poussière désertique CAMS. Téléchargée une fois depuis Open-Meteo (CC BY 4.0) et versionnée : tout tourne hors ligne.
FICHIER_METEO = pathlib.Path(__file__).with_name("meteo_2024_2025.csv")


def lire_meteo() -> pd.DataFrame:
    """Température, humidité, pluie (mm/h) et poussière extérieures, indexées par l'heure."""
    return pd.read_csv(FICHIER_METEO, index_col="time", parse_dates=["time"]).astype(float)


def au_pas(meteo_horaire: pd.DataFrame, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Météo au pas de la simulation : grandeurs continues interpolées, pluie de l'heure répartie sur ses sous-pas."""
    continues = meteo_horaire.drop(columns="precipitation_mm_h")
    df = (
        continues.reindex(continues.index.union(timestamps))
        .interpolate(method="time")
        .ffill()
        .bfill()
        .reindex(timestamps)
    )
    sous_pas_par_heure = pd.Timedelta("1h") / pd.Series(timestamps).diff().median()
    cumul_heure = meteo_horaire["precipitation_mm_h"].reindex(timestamps.ceil("h")).fillna(0.0).to_numpy()
    df["precipitation_mm"] = cumul_heure / sous_pas_par_heure
    return df


# --- Contexte de l'usine : chronologie partagée par toutes les machines --------------------------------------------


def horodatages(jours: int = DUREE_JOURS) -> pd.DatetimeIndex:
    return pd.date_range(start=DATE_DEBUT, periods=jours * 24 * 60 // PAS_MINUTES, freq=f"{PAS_MINUTES}min")


def niveau_activite(timestamps: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Trois équipes en 3x8, relève moins productive, arrêt le week-end."""
    heures, minutes, jours = timestamps.hour.values, timestamps.minute.values, timestamps.dayofweek.values
    activite = np.zeros(len(timestamps))
    activite = np.where((heures >= 6) & (heures < 14), 0.92, activite)
    activite = np.where((heures >= 14) & (heures < 22), 0.86, activite)
    activite = np.where((heures >= 22) | (heures < 6), 0.55, activite)
    activite = np.where((minutes < 20) & np.isin(heures, [6, 14, 22]), activite * 0.75, activite)
    activite = activite + rng.normal(0, 0.04, len(timestamps))
    return np.clip(np.where(jours >= 5, 0.0, activite), 0.0, 1.0)


def temperature_ambiante(temperature_ext: np.ndarray, activite: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Extérieur lissé par l'inertie du bâtiment + chaleur des machines ; la ventilation dissipe 70 % de l'excès."""
    inertie = pd.Series(temperature_ext).ewm(halflife=DEMI_VIE_INERTIE_PAS).mean().to_numpy()
    temperature = inertie + SURCHAUFFE_ATELIER_BASE + SURCHAUFFE_ATELIER_ACTIVITE * activite
    temperature += rng.normal(0, 0.3, len(temperature))
    trop_chaud = temperature > SEUIL_VENTILATION
    return np.where(trop_chaud, SEUIL_VENTILATION + 0.30 * (temperature - SEUIL_VENTILATION), temperature)


def humidite(humidite_ext: np.ndarray, temperature_ext: np.ndarray, temperature_amb: np.ndarray, rng) -> np.ndarray:
    """Air extérieur réchauffé à humidité absolue constante : l'humidité relative baisse."""
    valeurs = humidite_ext * np.exp(-COEFF_HUMIDITE_CHAUFFAGE * (temperature_amb - temperature_ext))
    return np.clip(valeurs + rng.normal(0, 1.5, len(valeurs)), 20, 98)


def concentration_poussiere(poussiere_ext: np.ndarray, activite: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Infiltration de la poussière désertique (Harmattan) + fibres textiles de la production."""
    infiltration = pd.Series(poussiere_ext).ewm(halflife=DEMI_VIE_INFILTRATION_PAS).mean().to_numpy()
    fibres = POUSSIERE_FIBRES_BASE + POUSSIERE_FIBRES_ACTIVITE * activite
    return (fibres + TAUX_INFILTRATION_POUSSIERE * infiltration) * rng.lognormal(0.0, 0.15, len(fibres))


def niveau_tension(activite: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return TENSION_NOMINALE + -15 * activite + rng.normal(0, 2.5, len(activite))


def indicateur_coupure(timestamps: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Délestages SBEE de durée géométrique ; réseau clément (hypothèse : alimentation dédiée GDIZ)."""
    pointe = np.isin(timestamps.hour.values, [11, 12, 13, 14, 19, 20, 21, 22])
    probabilite = np.where(pointe, PROBABILITE_COUPURE * MULTIPLICATEUR_POINTE, PROBABILITE_COUPURE)
    coupure = np.zeros(len(timestamps), dtype=int)
    debuts = np.flatnonzero(rng.random(len(timestamps)) < probabilite)
    for debut, duree in zip(debuts, rng.geometric(1 - PERSISTANCE_COUPURE, len(debuts))):
        coupure[debut : debut + duree] = 1
    return coupure


def contexte_usine(meteo_horaire: pd.DataFrame, jours: int = DUREE_JOURS) -> pd.DataFrame:
    """Conditions de l'atelier et du réseau électrique au pas de la simulation."""
    rng = np.random.default_rng(GRAINE)
    timestamps = horodatages(jours)
    meteo = au_pas(meteo_horaire, timestamps)
    temperature_ext, poussiere_ext = (
        meteo["temperature_exterieure"].to_numpy(),
        meteo["poussiere_exterieure"].to_numpy(),
    )
    activite = niveau_activite(timestamps, rng)
    temperature_amb = temperature_ambiante(temperature_ext, activite, rng)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "niveau_activite": activite,
            "temperature_ambiante": temperature_amb,
            "humidite": humidite(meteo["humidite_exterieure"].to_numpy(), temperature_ext, temperature_amb, rng),
            "precipitation_mm": meteo["precipitation_mm"].to_numpy(),
            "concentration_poussiere": concentration_poussiere(poussiere_ext, activite, rng),
            "niveau_tension": niveau_tension(activite, rng),
            "indicateur_coupure": indicateur_coupure(timestamps, rng),
        }
    )


# --- Machine : évolution pas à pas, chaque pas dépend du précédent -------------------------------------------------


MODES_PANNE = ("TWF", "HDF", "OSF", "RNF")  # risques tirés à chaque pas en marche (PWF : au retour du courant)


class Machine:
    def __init__(self, id_machine: str, gamme: str, contexte: pd.DataFrame):
        self.id_machine, self.gamme, self.timestamps = id_machine, gamme, contexte["timestamp"]
        # Un générateur par machine : aucun flux aléatoire partagé entre machines
        self.rng = np.random.default_rng(GRAINE + int(hashlib.md5(id_machine.encode()).hexdigest(), 16) % 10000)
        self.seuil_use = SEUIL_MIN_USURE + PLAGE_SEUIL_USURE * self.rng.beta(BETA_A_SEUIL_USURE, BETA_B_SEUIL_USURE)

        self.n = len(contexte)
        self.ambiante = contexte["temperature_ambiante"].values
        self.poussiere = contexte["concentration_poussiere"].values
        self.tension = contexte["niveau_tension"].values
        self.stabilite = np.exp(-np.abs(self.tension - TENSION_NOMINALE) / 18)  # 0-1, écart à la tension nominale
        self.activite = contexte["niveau_activite"].values
        self.coupures = contexte["indicateur_coupure"].values
        self.params = PARAMETRES_GAMME[gamme]

        n = self.n
        self.vitesse_rotation, self.couple, self.temperature_process, self.vibration = (np.zeros(n) for _ in range(4))
        self.panne = np.zeros(n, dtype=int)
        self.duree_reparation = np.full(n, np.nan)  # GMAO : saisie sur la ligne de panne, une fois la machine relancée
        self.mode_panne = np.full(n, "", dtype=object)
        self.etat = np.full(n, "marche", dtype=object)  # marche, arret, delestage, panne, entretien
        self.usure_outil, self.encrassement, self.usure_roulements = (np.zeros(n) for _ in range(3))  # état caché
        self.heures_outil, self.heures_maintenance = np.zeros(n), np.zeros(n)  # compteurs GMAO

        self.usure_outil[0] = self.rng.uniform(*PLAGE_USURE_INITIALE)
        usure_par_heure = INCREMENT_USURE_BASE * self.params["multiplicateur_usure"] / PAS_HEURES
        self.heures_outil[0] = self.usure_outil[0] / usure_par_heure  # cohérent avec l'usure initiale
        self.heures_maintenance[0] = self.rng.uniform(0, 720)
        self.temperature_process[0] = self.ambiante[0] + 5.0

    def _arreter(self, idx: int, alpha_refroidissement: float, etat: str):
        """Machine à l'arrêt : pas de rotation, état caché figé, refroidissement vers l'ambiant."""
        self.etat[idx] = etat
        self.vitesse_rotation[idx] = self.couple[idx] = 0.0
        self.vibration[idx] = np.abs(self.rng.normal(0, 0.01))
        for serie in (self.usure_outil, self.encrassement, self.usure_roulements, self.heures_outil):
            serie[idx] = serie[idx - 1]
        self.heures_maintenance[idx] = self.heures_maintenance[idx - 1] + PAS_HEURES
        a = alpha_refroidissement
        self.temperature_process[idx] = a * self.ambiante[idx] + (1 - a) * self.temperature_process[idx - 1]

    def _mettre_a_jour_physique(self, idx: int, redemarre_apres_coupure: bool = False):
        """Indicateurs physiques d'une machine en fonctionnement."""
        p = self.params
        stabilite = self.stabilite[idx]
        ecart_tension = max(0, TENSION_NOMINALE - self.tension[idx])
        self.heures_outil[idx] = self.heures_outil[idx - 1] + PAS_HEURES
        self.heures_maintenance[idx] = self.heures_maintenance[idx - 1] + PAS_HEURES

        vitesse_base, couple_base = 1500.0, 45.0
        self.vitesse_rotation[idx] = max(0, vitesse_base * (0.97 + 0.03 * stabilite) + self.rng.normal(0, 12))
        self.couple[idx] = max(0, couple_base * self.activite[idx] * (1.3 - 0.3 * stabilite) + self.rng.normal(0, 3))

        # Usure non plafonnée : au-delà du seuil personnel, le risque TWF continue de croître
        usure_precedente = self.usure_outil[idx - 1] + (
            p["malus_redemarrage_coupure"] if redemarre_apres_coupure else 0
        )
        facteur_poussiere = 1.0 + 0.004 * self.poussiere[idx] * p["sensibilite_poussiere"]
        facteur_tension = 1.0 + 0.6 * (1.0 - stabilite) * p["sensibilite_tension"]
        increment_usure = INCREMENT_USURE_BASE * p["multiplicateur_usure"]
        increment_usure *= facteur_poussiere * facteur_tension
        self.usure_outil[idx] = usure_precedente + increment_usure
        encrassement = TAUX_ENCRASSEMENT * (self.poussiere[idx] / 100.0) * p["sensibilite_poussiere"]
        self.encrassement[idx] = min(self.encrassement[idx - 1] + encrassement, 100.0)
        roulements = (
            TAUX_USURE_ROULEMENTS * ((self.vitesse_rotation[idx] / vitesse_base) ** 2) * p["multiplicateur_usure"]
        )
        self.usure_roulements[idx] = min(self.usure_roulements[idx - 1] + roulements, 100.0)

        # Température : frottement, tension basse, usure et encrassement (moins de dissipation)
        temperature_cible = (
            self.ambiante[idx]
            + (FACTEUR_TEMPERATURE_FROTTEMENT * (self.couple[idx] / 35.0))
            + p["decalage_temperature_cible"]
            + (ecart_tension * 0.15) * p["sensibilite_tension"]
            + FACTEUR_CHALEUR_USURE * (self.usure_outil[idx] / 100.0)
            + FACTEUR_CHALEUR_ENCRASSEMENT * (self.encrassement[idx] / 100.0)
        )
        a = LISSAGE_TEMPERATURE
        self.temperature_process[idx] = a * temperature_cible + (1 - a) * self.temperature_process[idx - 1]

        vibration = 0.4 * (self.vitesse_rotation[idx] / vitesse_base) + 0.4 * (1.0 - stabilite)
        if redemarre_apres_coupure:
            vibration += self.rng.uniform(3.0, 5.0) * p["multiplicateur_usure"]
        effet_usure = 4.5 * ((self.usure_outil[idx] / 100.0) ** 2)
        effet_roulements = COEFF_VIBRATION_ROULEMENTS * ((self.usure_roulements[idx] / 100.0) ** 2)
        bruit = self.rng.normal(0, p["bruit_vibration"])
        self.vibration[idx] = min(max(vibration + effet_usure + effet_roulements + bruit, 0.05), 15.0)

    def _calculer_risques_panne(self, idx: int) -> tuple[float, float, float, float]:
        """Risques concurrents du pas (AI4I 2020), chacun avec son précurseur ; PWF est tiré au retour du courant."""
        usure = self.usure_outil[idx]
        excedent = max(0.0, (usure - (self.seuil_use - BANDE_RAMPE_USURE)) / BANDE_RAMPE_USURE)
        twf = COEFF_RISQUE_USURE * (excedent**EXPOSANT_RAMPE_USURE) * self.params["multiplicateur_usure"]
        fenetre = min(idx, PAS_FENETRE_SURCHAUFFE)  # HDF : surchauffe soutenue sur ~4 h
        surchauffe = self.temperature_process[idx - fenetre : idx + 1] - self.ambiante[idx - fenetre : idx + 1]
        hdf = COEFF_RISQUE_SURCHAUFFE * max(0.0, float(surchauffe.sum() / len(surchauffe)) - SEUIL_SURCHAUFFE) ** 2
        terme_usure = (1.0 - POIDS_ROULEMENTS_OSF) * (usure / 100.0) ** 3 + POIDS_ROULEMENTS_OSF * (
            self.usure_roulements[idx] / 100.0
        ) ** 3
        osf = COEFF_RISQUE_SURCHARGE * (self.couple[idx] / 45.0) * terme_usure
        return twf, hdf, osf, RISQUE_ALEATOIRE  # dans l'ordre de MODES_PANNE

    def _immobiliser(self, debut: int, duree_heures: float, etat: str) -> int:
        """Arrêt de réparation ou d'entretien : refroidissement accéléré ; renvoie le premier pas de reprise."""
        fin = min(debut + 1 + int(np.ceil(duree_heures / PAS_HEURES)), self.n)
        for idx in range(debut + 1, fin):
            self._arreter(idx, alpha_refroidissement=0.70, etat=etat)
        return fin

    def _reparer(self, index_panne: int) -> int:
        """Réparation : durée log-normale (médiane ≈ 3 h, jusqu'à 48 h) ; le composant en cause est remplacé."""
        duree = float(np.clip(self.rng.lognormal(mean=np.log(3.0), sigma=1.2), 0.5, 48.0))
        self.etat[index_panne] = "panne"
        fin = self._immobiliser(index_panne, duree, "panne")
        self.duree_reparation[index_panne] = (fin - index_panne - 1) * PAS_HEURES  # tronquée à la fin des données
        if fin < self.n:
            dernier, cause = fin - 1, self.mode_panne[index_panne]
            if cause == "TWF":
                self.usure_outil[dernier] = self.heures_outil[dernier] = 0.0
            if cause == "OSF":
                self.usure_roulements[dernier] = 0.0
            self.encrassement[dernier] = min(self.encrassement[dernier], RESIDU_ENCRASSEMENT)
            self.heures_maintenance[dernier] = 0.0
        return fin

    def _probabilite_preventive(self, idx: int) -> float:
        score = max(self.usure_outil[idx], self.encrassement[idx], self.usure_roulements[idx]) / 100.0
        return PROBABILITE_PREVENTIVE + COEFF_RISQUE_PREVENTIF * score**2

    def _entretenir(self, idx: int) -> int:
        """Visite préventive, plus courte qu'une réparation : outil changé, machine nettoyée, roulements révisés."""
        duree = self.rng.lognormal(mean=np.log(DUREE_MEDIANE_PREVENTIVE_H), sigma=0.6)
        fin = self._immobiliser(idx, float(np.clip(duree, 0.5, DUREE_MAX_PREVENTIVE_H)), "entretien")
        if fin < self.n:
            dernier = fin - 1
            self.usure_outil[dernier] = self.heures_outil[dernier] = 0.0
            self.usure_roulements[dernier] *= 1.0 - REDUCTION_ROULEMENTS_PREVENTIVE
            self.encrassement[dernier] = min(self.encrassement[dernier], RESIDU_ENCRASSEMENT)
            self.heures_maintenance[dernier] = 0.0
        return fin

    def simuler(self) -> pd.DataFrame:
        fin_immobilisation = 0
        for idx in range(1, self.n):
            if idx < fin_immobilisation:
                continue
            if self.coupures[idx] == 1:  # délestage, avec un choc électrique possible au début de la coupure
                self._arreter(idx, LISSAGE_TEMPERATURE, etat="delestage")
                choc = PROBABILITE_CHOC_COUPURE * self.params["sensibilite_panne_coupure"]
                if self.coupures[idx - 1] == 0 and self.rng.random() < choc:
                    self.panne[idx], self.mode_panne[idx] = 1, "PWF"
                    fin_immobilisation = self._reparer(idx)
                continue
            if self.activite[idx] == 0.0:  # arrêt planifié du week-end
                self._arreter(idx, LISSAGE_TEMPERATURE, etat="arret")
                continue

            self._mettre_a_jour_physique(idx, redemarre_apres_coupure=self.coupures[idx - 1] == 1)
            risques = self._calculer_risques_panne(idx)
            total = sum(risques)
            if self.rng.random() < min(total, 1.0):
                self.panne[idx] = 1
                self.mode_panne[idx] = MODES_PANNE[self.rng.choice(len(MODES_PANNE), p=np.array(risques) / total)]
                fin_immobilisation = self._reparer(idx)
            elif self.rng.random() < self._probabilite_preventive(idx):
                fin_immobilisation = self._entretenir(idx)

        return pd.DataFrame(
            {
                "id_machine": self.id_machine,
                "type_machine": self.gamme,
                "timestamp": self.timestamps,
                "vitesse_rotation": self.vitesse_rotation,
                "couple": self.couple,
                "temperature_process": self.temperature_process,
                "vibration": self.vibration,
                "heures_depuis_changement_outil": self.heures_outil,
                "heures_depuis_maintenance": self.heures_maintenance,
                "panne": self.panne,
                "mode_panne": self.mode_panne,
                "duree_reparation_h": self.duree_reparation,
                "etat": self.etat,
            }
        )


# --- Défaillances des capteurs ------------------------------------------------------------------------------------

COLONNES_CAPTEURS = [
    "temperature_process",
    "vitesse_rotation",
    "couple",
    "vibration",
    "temperature_ambiante",
    "humidite",
    "concentration_poussiere",
]


def _rafales(rng, valeurs: np.ndarray, reglage: tuple, mode: str, derive_max: float = 0.0) -> np.ndarray:
    """
    Événements indépendants de durée log-normale sur la série d'un capteur : « nan » (paquets perdus), « bloque »
    (valeur figée) ou « derive » (biais silencieux).
    """
    probabilite, pas_moyens, sigma, plage = reglage
    sortie = valeurs.copy()
    for s in np.flatnonzero(rng.random(len(valeurs)) < probabilite).tolist():
        fin = min(s + int(np.ceil(np.clip(rng.lognormal(np.log(pas_moyens), sigma), *plage))), len(valeurs))
        if mode == "derive":
            sortie[s:fin] += (1.0 if rng.random() < 0.5 else -1.0) * derive_max * np.linspace(0.0, 1.0, fin - s)
        else:
            sortie[s:fin] = np.nan if mode == "nan" else valeurs[s]
    return sortie


def defaillances_capteurs(df: pd.DataFrame) -> pd.DataFrame:
    """Dérives, capteurs figés et rafales de valeurs manquantes."""
    rng = np.random.default_rng(GRAINE)
    df = df.copy()
    colonnes = [c for c in COLONNES_CAPTEURS if c in df.columns]
    donnees = df[colonnes].to_numpy(dtype=float, copy=True)
    for positions in df.groupby("id_machine", sort=False).indices.values():
        for k in range(len(colonnes)):
            v = donnees[positions, k]
            echelle = float(np.nanstd(v)) or 1.0
            v = _rafales(rng, v, DERIVE_CAPTEUR, "derive", echelle * DERIVE_MAX)
            v = _rafales(rng, v, CAPTEUR_BLOQUE, "bloque")
            donnees[positions, k] = _rafales(rng, v, RAFALE_NAN, "nan")
    df[colonnes] = donnees
    return df


# --- Génération et enregistrement ---------------------------------------------------------------------------------


def table_machines() -> pd.DataFrame:
    """Une ligne par machine : nom, étape de la chaîne, gamme et son économie (recopiée, sans jointure à faire)."""
    etapes = {n: (etape, nom) for etape, (nom, numeros) in CHAINE.items() for n in numeros}
    lignes = []
    for i, id_machine in enumerate(IDS_MACHINES):
        etape, nom = etapes[i + 1]  # GDIZ_TEX_M_01 est la machine n° 1
        gamme = GAMMES_MACHINES[i % 3]
        lignes.append(
            {"id_machine": id_machine, "nom_machine": nom, "etape": etape, "type_machine": gamme, **GAMMES[gamme]}
        )
    return pd.DataFrame(lignes)


def simuler_machine(id_machine: str, gamme: str, contexte: pd.DataFrame) -> pd.DataFrame:
    return Machine(id_machine, gamme, contexte).simuler()


def generer(chemin_db: pathlib.Path, jours: int = DUREE_JOURS, processus: int | None = None) -> pd.DataFrame:
    """
    Simule le parc et écrit télémétrie, machines et techniciens dans la base DuckDB `chemin_db`. Les machines sont
    indépendantes (un générateur aléatoire chacune) : simulées en parallèle sur `processus` (None : tous les cœurs).
    """
    contexte = contexte_usine(lire_meteo(), jours)
    gammes = [GAMMES_MACHINES[i % 3] for i in range(len(IDS_MACHINES))]
    if processus == 1:
        machines = list(map(simuler_machine, IDS_MACHINES, gammes, repeat(contexte)))
    else:
        with ProcessPoolExecutor(processus) as executeur:
            machines = list(executeur.map(simuler_machine, IDS_MACHINES, gammes, repeat(contexte)))
    df = pd.concat(machines, ignore_index=True).merge(contexte, on="timestamp", how="left", validate="many_to_one")
    df = defaillances_capteurs(df)
    ecrire(df, table_machines(), pd.DataFrame(TECHNICIENS), chemin_db)
    logger.info(f"Dataset généré : {len(IDS_MACHINES)} machines, {jours} jours, {int(df['panne'].sum())} pannes.")
    return df


def ecrire(df: pd.DataFrame, machines: pd.DataFrame, techniciens: pd.DataFrame, chemin_db: pathlib.Path):
    chemin_db.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(chemin_db)) as conn:
        conn.register("df_telemetrie", df)
        conn.register("df_machines", machines)
        conn.register("df_techniciens", techniciens)
        conn.execute(f"CREATE OR REPLACE TABLE {TABLE_MACHINES} AS SELECT * FROM df_machines")
        conn.execute(f"CREATE OR REPLACE TABLE {TABLE_TECHNICIENS} AS SELECT * FROM df_techniciens")
        conn.execute(f"CREATE OR REPLACE TABLE {TABLE_TELEMETRIE} AS SELECT * FROM df_telemetrie")
        conn.execute(f"CREATE INDEX idx_machine_time ON {TABLE_TELEMETRIE}(id_machine, timestamp)")


if __name__ == "__main__":
    from src import config  # seul lien avec l'application : le chemin de la base

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    generer(config.CHEMIN_DB)
