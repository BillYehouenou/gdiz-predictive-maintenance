import pandas as pd
import pytest

from src import interventions

MAINTENANT = pd.Timestamp("2025-12-30 23:30")  # un mardi soir


@pytest.fixture
def conn(monkeypatch, tmp_path):
    monkeypatch.setattr(interventions, "CHEMIN_INTERVENTIONS", tmp_path / "interventions.duckdb")
    with interventions.connexion() as c:
        yield c


def test_creneaux_sur_les_arrets_du_week_end():
    proposes = interventions.creneaux(MAINTENANT)
    assert [c["debut"] for c in proposes] == [
        pd.Timestamp(t) for t in ("2026-01-03 08:00", "2026-01-04 08:00", "2026-01-10 08:00")
    ]
    assert [c["conseille"] for c in proposes] == [True, False, False]
    assert proposes[0]["fin"] - proposes[0]["debut"] == pd.Timedelta("2h")
    pris = interventions.creneaux(MAINTENANT, [pd.Timestamp("2026-01-03 08:00")])
    assert pris[0]["debut"] == pd.Timestamp("2026-01-04 08:00")


def test_creer_puis_cloturer(conn):
    samedi = pd.Timestamp("2026-01-03 08:00")
    ordre = interventions.creer(conn, "GDIZ_TEX_M_20", samedi, "TECH-03", MAINTENANT, "Surchauffe")
    assert (ordre["statut"], ordre["cause_predite"], ordre["technicien"]) == ("planifie", "Surchauffe", "TECH-03")
    assert interventions.occupes(conn, samedi) == {"TECH-03"}
    with pytest.raises(interventions.ErreurIntervention):  # même créneau, même machine : déjà pris
        interventions.creer(conn, "GDIZ_TEX_M_20", samedi, "TECH-01", MAINTENANT, None)
    with pytest.raises(interventions.ErreurIntervention):  # technicien déjà occupé à cette heure
        interventions.creer(conn, "GDIZ_TEX_M_07", samedi, "TECH-03", MAINTENANT, None)
    with pytest.raises(interventions.ErreurIntervention):  # hors des créneaux proposés
        interventions.creer(conn, "GDIZ_TEX_M_20", pd.Timestamp("2026-01-02 14:00"), "TECH-01", MAINTENANT, None)

    close = interventions.cloturer(conn, ordre["id"], "defaut_confirme", "HDF", 1.5, "Filtres colmatés")
    assert (close["statut"], close["resultat"], close["cause_reelle"]) == ("cloture", "defaut_confirme", "HDF")
    assert interventions.lister(conn, "planifie") == []
    with pytest.raises(interventions.ErreurIntervention):
        interventions.cloturer(conn, ordre["id"], "rien", None, 1.0, "")
    with pytest.raises(interventions.OrdreInconnu):
        interventions.cloturer(conn, 999, "rien", None, 1.0, "")
