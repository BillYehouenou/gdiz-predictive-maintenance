import pandas as pd
import pytest

from src import metier
from src.metier import cout_heure_arret, cout_panne, lire_machines, sante, statut, zone_vibration
from src.simulation import GAMMES


@pytest.fixture(scope="module")
def conn():
    with metier.connexion() as c:
        yield c


@pytest.mark.parametrize("code", metier.PERIODES)
def test_tableau_parc_pour_chaque_periode(conn, code):
    t = metier.tableau_parc(conn, code)
    ind = t["indicateurs"]
    assert 0.9 < ind["disponibilite"] <= 1
    assert ind["pannes"] == sum(p["pannes"] for p in t["pannes_par_gamme"])
    assert sum(p["cout"] for p in t["cout_serie"]) == pytest.approx(ind["cout"])
    assert (t["indicateurs_precedents"] is None) == (code == "tout")


def test_bornes_periode_precedente_de_meme_nature():
    b = metier.bornes_periode("t4", pd.Timestamp("2025-12-30 23:30"))
    assert (b["debut"], b["fin"]) == (pd.Timestamp("2025-10-01"), pd.Timestamp("2025-12-31"))
    assert b["precedente"]["libelle"] == "T3 2025"


def test_libelles_periodes_dates_par_les_donnees():
    libelles = metier.libelles_periodes(pd.Timestamp("2025-12-30 23:30"))
    assert list(libelles.values()) == ["30 j", "T4 2025", "S2 2025", "2025", "2024-2025"]
    assert list(libelles) == list(metier.PERIODES)


def test_evenements_duree_issue_de_l_etat(conn):
    ev = metier.evenements(conn, "2025-01-01", "2026-01-01", "GDIZ_TEX_M_20")
    assert len(ev) >= 1
    assert set(ev["cause"]) <= {"TWF", "HDF", "OSF", "PWF", "RNF"}
    machine = lire_machines(conn)["GDIZ_TEX_M_20"]
    for _, e in ev.iterrows():
        assert e["cout"] == pytest.approx(cout_panne(machine, e["duree_h"]))


def test_etat_parc(conn):
    machines = metier.etat_parc(conn, seuil=0.029)
    assert len(machines) == 50
    en_panne = [m for m in machines if m["statut"] == "en_panne"]
    assert all(m["etape"] for m in en_panne)


def test_fiche_machine(conn):
    fiche = metier.fiche_machine(conn, "GDIZ_TEX_M_20", seuil=0.029)
    assert fiche["nom"] == "Cardeuse"
    assert len(fiche["capteurs_30j"]) == 6
    assert (fiche["etape"], fiche["machines_etape"]) == ("Préparation", 4)
    assert fiche["zone_iso"] == zone_vibration(fiche["vibration"])
    assert metier.fiche_machine(conn, "INCONNUE", seuil=0.029) is None


def test_criticite_inversement_proportionnelle_a_la_redondance(conn):
    machines = lire_machines(conn)
    assert len(machines) == 50
    assert machines["GDIZ_TEX_M_20"]["criticite"] == 10.0  # 1 cardeuse sur 4
    assert machines["GDIZ_TEX_M_30"]["criticite"] == 5.0  # 1 rameuse sur 8
    assert machines["GDIZ_TEX_M_23"]["criticite"] == 1.7  # 1 métier à tisser sur 24
    assert machines["GDIZ_TEX_M_20"]["nom_machine"] == "Cardeuse"


def test_cout_panne_croit_avec_la_duree_et_la_gamme():
    bas, moyen, haut = GAMMES["L"], GAMMES["M"], GAMMES["H"]
    assert cout_panne(moyen, 3) - cout_panne(moyen, 1) == pytest.approx(2 * cout_heure_arret(moyen))
    assert cout_panne(haut, 2) > cout_panne(moyen, 2) > cout_panne(bas, 2)


def test_sante_et_statut():
    assert sante(0) == 100
    assert sante(0.298) == 24
    assert statut("eleve", "marche") == "panne_predite"
    assert statut("normal", "panne") == "en_panne"


@pytest.mark.parametrize("vibration,attendu", [(0.8, "A"), (1.4, "B"), (2.79, "B"), (3.6, "C"), (4.5, "D"), (9.0, "D")])
def test_zone_vibration_iso_20816(vibration, attendu):
    assert zone_vibration(vibration) == attendu


def test_libelle_date():
    assert metier.libelle_date(pd.Timestamp("2025-12-30 23:30")) == "30 déc. 2025 · 23:30"


def test_numero_machine():
    assert metier.numero_machine("GDIZ_TEX_M_20") == "20"
    assert metier.numero_machine("inconnue") is None


def test_techniciens_du_creneau(conn):
    techniciens = metier.lire_techniciens(conn)
    assert len(techniciens) == 6
    samedi_8h = pd.Timestamp("2026-01-03 08:00")
    equipe = metier.techniciens_du_creneau(techniciens, samedi_8h, "Surchauffe", set())
    assert {t["equipe"] for t in equipe} == {"matin"}
    assert [t["specialite"] for t in equipe if t["conseille"]] == ["Électrique"]
    occupe = metier.techniciens_du_creneau(techniciens, samedi_8h, "Surchauffe", {"TECH-03"})
    assert [t["id_technicien"] for t in occupe if t["conseille"]] == ["TECH-01"]  # le mécanicien, faute de mieux


def test_valeur_panne_evitee_sur_l_arret_moyen_du_type(conn):
    arret = metier.arret_moyen_par_type(conn)
    assert set(arret) == {"L", "M", "H"} and all(h > 0 for h in arret.values())
    machine = lire_machines(conn)["GDIZ_TEX_M_20"]
    attendu = machine["capacite_m_h"] * machine["marge_m"] * arret[machine["type_machine"]]
    assert metier.valeur_panne_evitee(machine, arret[machine["type_machine"]]) == pytest.approx(attendu)
