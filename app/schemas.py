"""Schémas d'entrée et de sortie de l'API : ils documentent /docs et vérifient ce que l'API renvoie."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from src.interventions import Resultat

Cause = Literal["TWF", "HDF", "OSF", "PWF", "RNF"]


class DonneesMachine(BaseModel):
    """Un relevé de capteurs et de compteurs GMAO ; avec id_machine, l'historique en base complète les features."""

    id_machine: str | None = Field(default=None, examples=["GDIZ_TEX_M_01"])
    temperature_ambiante: float = Field(description="°C", examples=[28.0])
    temperature_process: float = Field(description="°C", examples=[52.0])
    vitesse_rotation: float = Field(description="tr/min", examples=[1200.0])
    couple: float = Field(description="Nm", examples=[35.0])
    niveau_activite: float = Field(ge=0.0, le=1.0, description="Taux d'activité (0-1)", examples=[0.6])
    vibration: float = Field(description="mm/s", examples=[1.5])
    humidite: float = Field(description="Humidité relative (%)", examples=[60.0])
    concentration_poussiere: float = Field(description="µg/m³", examples=[120.0])
    niveau_tension: float = Field(description="Tension réseau SBEE (V)", examples=[222.0])
    precipitation_mm: float = Field(ge=0.0, description="Pluie sur le dernier pas de 30 min (mm)", examples=[0.0])
    indicateur_coupure: int = Field(ge=0, le=1, description="Délestage SBEE (0/1)", examples=[0])
    type_machine: str = Field(description="Gamme : L, M ou H", examples=["M"])
    heures_depuis_changement_outil: float = Field(
        ge=0.0, description="Heures de marche depuis le changement d'outil", examples=[2400.0]
    )
    heures_depuis_maintenance: float = Field(
        ge=0.0, description="Heures depuis la dernière intervention", examples=[600.0]
    )


class ReponsePrediction(BaseModel):
    prediction: int = Field(description="1 si le risque dépasse le seuil d'alerte")
    probabilite_panne: float = Field(description="Probabilité de panne dans les 5 jours")


class InfoModele(BaseModel):
    nom_modele: str
    version_modele: str = Field(description="Version @champion chargée en mémoire")
    seuil: float = Field(description="Seuil d'alerte enregistré avec ce modèle")


class Indicateurs(BaseModel):
    disponibilite: float | None = Field(
        description="Part du temps ouvert sans panne (hors arrêts planifiés et délestages)"
    )
    mtbf_h: float | None = Field(description="Heures de marche entre deux pannes")
    cout: float = Field(description="Coût des pannes en FCFA, durée réelle des réparations comprise")
    heures_arret: float
    heures_marche: float
    heures_entretien: float = Field(description="Entretiens préventifs : arrêts planifiés, hors week-ends")
    pannes: int


class Periode(BaseModel):
    code: str
    libelle: str
    libelle_precedente: str | None


class PannesGammeCause(BaseModel):
    gamme: str
    cause: str = Field(description="TWF usure, HDF surchauffe, OSF surcharge, PWF électrique, RNF aléatoire")
    pannes: int


class PointCout(BaseModel):
    debut: date
    cout: float


class TableauParc(BaseModel):
    periode: Periode
    indicateurs: Indicateurs
    indicateurs_precedents: Indicateurs | None
    pannes_par_gamme: list[PannesGammeCause]
    cout_serie: list[PointCout]
    cout_serie_precedente: list[PointCout]


class EtatMachine(BaseModel):
    id_machine: str
    numero: str
    nom: str = Field(description="Cardeuse, continu à filer, métier à tisser ou rameuse")
    gamme: str
    statut: Literal["normal", "surveillance", "panne_predite", "en_panne"]
    risque: float = Field(description="Probabilité de panne à 5 jours")
    criticite: float = Field(description="Part de production perdue si la machine s'arrête, sur 10")
    etape: str = Field(description="Préparation, filature, tissage ou finition")
    cause: str | None = Field(description="Famille physique dominante, si en alerte")
    sante: int


class EtatParc(BaseModel):
    fin_donnees: datetime
    seuil: float
    machines: list[EtatMachine]
    comptes: dict[str, int]


class Contribution(BaseModel):
    feature: str
    libelle: str
    unite: str
    famille: str | None
    valeur: float | str | None
    contribution: float = Field(description="Contribution SHAP vers la panne (log-odds)")


class EvenementPanne(BaseModel):
    date: datetime
    cause: str


class Capteur(BaseModel):
    capteur: str
    libelle: str
    unite: str
    valeur: float | None
    limite: float = Field(description="99e centile du parc (1er pour la tension) sur la période d'entraînement")
    sens: Literal["max", "min"] = Field(description="max : alerte au-dessus de la limite ; min : en dessous")
    hors_limite: bool


class FicheMachine(EtatMachine):
    seuil: float
    machines_etape: int = Field(description="Machines de la même étape : redondance de la chaîne")
    vibration: float | None = Field(description="Dernier relevé en marche (mm/s)")
    zone_iso: Literal["A", "B", "C", "D"] | None = Field(description="Zone ISO 20816-3 (groupe 2, fixation rigide)")
    contributions: list[Contribution]
    historique: list[EvenementPanne]
    douze_mois: Indicateurs
    capteurs_30j: list[Capteur]
    pannes_30j: int


class TechnicienCreneau(BaseModel):
    id_technicien: str
    nom: str
    specialite: Literal["Mécanique", "Électrique", "Polyvalent"]
    equipe: str
    disponible: bool = Field(description="Pas d'autre ordre planifié sur ce créneau")
    conseille: bool = Field(description="Premier disponible de la spécialité qu'appelle la cause probable")


class Creneau(BaseModel):
    debut: datetime
    fin: datetime
    conseille: bool = Field(description="Le plus proche : conseillé")
    techniciens: list[TechnicienCreneau] = Field(description="Équipe en poste au début du créneau")


class NouvelOrdre(BaseModel):
    id_machine: str = Field(examples=["GDIZ_TEX_M_20"])
    creneau: datetime = Field(description="Début d'un des créneaux proposés par /machines/{id}/creneaux")
    technicien: str = Field(examples=["TECH-01"], description="Un technicien disponible de ce créneau")


class Cloture(BaseModel):
    resultat: Resultat = Field(
        description="defaut_confirme (panne évitée), degradation (utile, en avance) ou rien (fausse alerte)"
    )
    cause_reelle: Cause | None = None
    duree_h: float = Field(ge=0, le=48, description="Durée de l'intervention (h)")
    commentaire: str = Field(default="", max_length=2000)


class OrdreTravail(BaseModel):
    id: int
    id_machine: str
    numero: str
    nom: str
    cree_le: datetime = Field(description="Date des données à la création")
    creneau: datetime
    cause_predite: str | None = Field(description="Famille dominante de l'alerte, si la machine était en alerte")
    technicien: str
    technicien_nom: str
    statut: Literal["planifie", "cloture"]
    resultat: Resultat | None
    cause_reelle: Cause | None
    duree_h: float | None
    commentaire: str | None
    production_preservee: float | None = Field(
        description="Panne évitée : capacité × marge × arrêt moyen des pannes de ce type de machine (FCFA)"
    )
