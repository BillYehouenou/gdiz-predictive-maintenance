import socket

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.simulation import DATE_DEBUT, Machine, au_pas, contexte_usine, defaillances_capteurs, generer, table_machines


@pytest.fixture
def df_capteur_factice() -> pd.DataFrame:
    n = 3000
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "id_machine": ["M1"] * n,
            "temperature_process": rng.uniform(20, 90, n),
            "vitesse_rotation": rng.uniform(0, 2000, n),
            "couple": rng.uniform(0, 80, n),
            "vibration": rng.uniform(0, 10, n),
            "temperature_ambiante": rng.uniform(20, 40, n),
            "humidite": rng.uniform(40, 100, n),
            "concentration_poussiere": rng.uniform(0, 500, n),
        }
    )


JOURS = 60


@pytest.fixture
def meteo_horaire_factice() -> pd.DataFrame:
    """Météo horaire plausible (cycle jour/nuit, épisode d'Harmattan)."""
    index = pd.date_range(DATE_DEBUT, periods=JOURS * 24, freq="h")
    heures = index.hour.to_numpy()
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "temperature_exterieure": 27 + 4 * np.sin(2 * np.pi * (heures - 9) / 24),
            "humidite_exterieure": 80 - 10 * np.sin(2 * np.pi * (heures - 9) / 24),
            "precipitation_mm_h": np.where(rng.random(len(index)) < 0.03, 4.0, 0.0),
            "poussiere_exterieure": np.where(index.day < 10, 400.0, 10.0),
        },
        index=index,
    )


def test_injecter_donnees_manquantes_produit_rafales_correlees(df_capteur_factice):
    """Les valeurs manquantes doivent former des rafales corrélées dans le temps."""
    result = defaillances_capteurs(df_capteur_factice)

    is_nan = result["vibration"].isna().to_numpy().astype(int)
    assert is_nan.sum() > 0, "aucune rafale générée sur cet essai ; augmenter la taille de l'échantillon"

    diff = np.diff(np.concatenate([[0], is_nan, [0]]))
    run_lengths = np.flatnonzero(diff == -1) - np.flatnonzero(diff == 1)

    # La majorité des rafales doivent durer plus d'un pas
    assert (run_lengths > 1).mean() > 0.5


def test_au_pas_conserve_le_cumul_de_pluie_et_interpole(meteo_horaire_factice):
    timestamps = pd.date_range(meteo_horaire_factice.index[0], meteo_horaire_factice.index[-1], freq="30min")
    meteo = au_pas(meteo_horaire_factice, timestamps)

    assert not meteo.isna().any().any()
    # Le cumul est réparti sur les sous-pas, jamais dupliqué (hors première heure, cumul antérieur au début)
    assert meteo["precipitation_mm"].sum() == pytest.approx(meteo_horaire_factice["precipitation_mm_h"].iloc[1:].sum())
    # Un demi-pas tombe entre ses deux heures voisines
    t0, t1 = meteo_horaire_factice["temperature_exterieure"].iloc[:2]
    assert meteo["temperature_exterieure"].iloc[1] == pytest.approx((t0 + t1) / 2)


def test_contexte_atelier_suit_la_meteo_reelle(meteo_horaire_factice):
    contexte = contexte_usine(meteo_horaire_factice, JOURS)

    assert len(contexte) == JOURS * 48
    # L'atelier est plus chaud que l'extérieur, donc plus sec en humidité relative
    assert contexte["temperature_ambiante"].mean() > meteo_horaire_factice["temperature_exterieure"].mean()
    assert contexte["humidite"].mean() < meteo_horaire_factice["humidite_exterieure"].mean()
    # L'épisode d'Harmattan (jours 1-9) se retrouve à l'intérieur
    harmattan = contexte["timestamp"].dt.day < 10
    assert (
        contexte.loc[harmattan, "concentration_poussiere"].mean()
        > 3 * contexte.loc[~harmattan, "concentration_poussiere"].mean()
    )


def test_etat_cache_jamais_exporte(meteo_horaire_factice):
    """Usure, encrassement et roulements pilotent les pannes mais ne se mesurent pas : jamais dans la télémétrie."""
    contexte = contexte_usine(meteo_horaire_factice, JOURS)
    df = Machine("GDIZ_TEX_M_01", "L", contexte).simuler()

    colonnes = set(df.columns) | set(contexte.columns)
    assert not colonnes & {"usure_outil", "encrassement", "usure_roulements"}
    assert {"heures_depuis_changement_outil", "heures_depuis_maintenance"} <= colonnes


def test_compteur_outil_remis_a_zero_apres_panne_usure(meteo_horaire_factice):
    contexte = contexte_usine(meteo_horaire_factice, JOURS)
    # Usure de départ juste sous le seuil personnel : une panne TWF arrive vite
    machine = Machine("GDIZ_TEX_M_01", "L", contexte)
    machine.usure_outil[0] = machine.seuil_use
    df = machine.simuler()

    index_twf = np.flatnonzero(df["mode_panne"] == "TWF")
    assert len(index_twf) > 0
    heures_apres = df["heures_depuis_changement_outil"].iloc[index_twf[0] + 1 :]
    assert heures_apres.min() == 0.0


def test_etat_suit_les_arrets(meteo_horaire_factice):
    contexte = contexte_usine(meteo_horaire_factice, JOURS)
    df = Machine("GDIZ_TEX_M_01", "L", contexte).simuler()
    assert set(df["etat"]) <= {"marche", "arret", "delestage", "panne", "entretien"}
    assert (df.loc[df["panne"] == 1, "etat"] == "panne").all()
    marche = df.iloc[1:]  # la ligne 0 est l'état initial
    assert (marche.loc[marche["etat"] == "marche", "vitesse_rotation"] > 0).all()


def test_table_machines_couvre_la_chaine_une_fois_par_machine():
    machines = table_machines()
    assert list(machines["id_machine"]) == [f"GDIZ_TEX_M_{i:02d}" for i in range(1, 51)]
    assert machines.groupby("etape").size().to_dict() == {
        "Finition": 8,
        "Filature": 14,
        "Préparation": 4,
        "Tissage": 24,
    }
    assert set(machines.columns) >= {"nom_machine", "type_machine", "capacite_m_h", "marge_m", "cout_pieces", "rebut_m"}


def test_duree_de_reparation_saisie_sur_la_ligne_de_panne(meteo_horaire_factice):
    """La durée enregistrée est le nombre de pas passés en panne après la ligne de panne."""
    contexte = contexte_usine(meteo_horaire_factice, JOURS)
    machine = Machine("GDIZ_TEX_M_01", "L", contexte)
    machine.usure_outil[0] = machine.seuil_use
    df = machine.simuler()
    pannes = np.flatnonzero(df["panne"] == 1)
    assert len(pannes) and df["duree_reparation_h"].drop(index=pannes).isna().all()
    i = pannes[0]
    apres = (df["etat"].iloc[i + 1 :] != "panne").to_numpy().argmax()
    assert df["duree_reparation_h"].iat[i] == apres * 0.5


def test_simulation_hors_ligne(monkeypatch, tmp_path):
    """Toute connexion réseau échoue : la simulation (météo versionnée comprise) écrit quand même ses deux tables."""

    def interdit(*args, **kwargs):
        raise AssertionError("connexion réseau pendant la simulation")

    for cible, nom in [(socket.socket, "connect"), (socket, "create_connection"), (socket, "getaddrinfo")]:
        monkeypatch.setattr(cible, nom, interdit)
    chemin = tmp_path / "simulation.db"
    df = generer(chemin, jours=7, processus=1)  # un seul processus : le blocage ne s'étend pas aux processus enfants
    assert len(df) == 50 * 7 * 48
    with duckdb.connect(str(chemin), read_only=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM machines").fetchone() == (50,)
        assert conn.execute("SELECT COUNT(*) FROM techniciens").fetchone() == (6,)
