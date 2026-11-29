import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # le contexte exécute le lifespan, qui charge le @champion
        yield c


payload_normal = {
    "temperature_ambiante": 26.0,
    "temperature_process": 40.0,
    "vitesse_rotation": 1200.0,
    "couple": 28.0,
    "niveau_activite": 0.5,
    "vibration": 1.2,
    "humidite": 70.0,
    "concentration_poussiere": 45.0,
    "niveau_tension": 225.0,
    "precipitation_mm": 1.5,
    "indicateur_coupure": 0,
    "type_machine": "H",
    "heures_depuis_changement_outil": 800.0,
    "heures_depuis_maintenance": 200.0,
}


def test_sante(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_predire_entree_valide(client):
    r = client.post("/api/v1/predict", json=payload_normal)
    assert r.status_code == 200
    data = r.json()
    assert set(data.keys()) >= {"prediction", "probabilite_panne", "status"}
    assert data["prediction"] in [0, 1]
    assert 0.0 <= data["probabilite_panne"] <= 1.0
    assert data["status"] == "success"


@pytest.mark.parametrize("invalide", [{"temperature_ambiante": 25.0}, {**payload_normal, "niveau_activite": 1.5}])
def test_predire_entree_invalide(client, invalide):
    """Champs manquants ou contrainte violée : rejet par Pydantic."""
    assert client.post("/api/v1/predict", json=invalide).status_code == 422


def test_predire_lot_identique_aux_predictions_unitaires(client):
    """Le lot (une seule prédiction) donne exactement les résultats des appels un par un, machines connues comprises."""
    lot = [
        {**payload_normal, "id_machine": "GDIZ_TEX_M_20"},
        {**payload_normal, "id_machine": "GDIZ_TEX_M_20", "vibration": 4.0},
        {**payload_normal, "id_machine": "GDIZ_TEX_M_03"},
        payload_normal,
    ]
    unitaires = [client.post("/api/v1/predict", json=r).json() for r in lot]
    assert client.post("/api/v1/predict/batch", json=lot).json() == unitaires


def test_info_modele(client):
    r = client.get("/api/v1/info")
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data["model_version"], str)
    assert 0.0 <= data["seuil"] <= 1.0


def test_recharger_modele(client):
    r = client.post("/api/v1/reload")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "success"
    assert 0.0 <= data["seuil"] <= 1.0


def test_parc(client):
    assert client.get("/api/v1/parc", params={"periode": "30j"}).json()["periode"]["code"] == "30j"
    assert client.get("/api/v1/parc", params={"periode": "hier"}).status_code == 422


def test_etat_du_parc(client):
    etat = client.get("/api/v1/etat").json()
    assert len(etat["machines"]) == 50
    assert sum(etat["comptes"].values()) == 50


def test_fiche_machine(client):
    fiche = client.get("/api/v1/machines/GDIZ_TEX_M_20").json()
    assert fiche["nom"] == "Cardeuse"
    assert fiche["contributions"] and all(c["contribution"] > 0 for c in fiche["contributions"])
    assert client.get("/api/v1/machines/INCONNUE").status_code == 404


def test_risque_machine(client):
    r = client.get("/api/v1/machines/GDIZ_TEX_M_20/risque", params={"jours": 7})
    assert r.status_code == 200
    assert len(r.json()) == 7 * 12  # pas de 2 h
    week_end = [p for p in r.json() if p["arret"]]
    assert week_end and all(p["risque"] is None for p in week_end)
    assert client.get("/api/v1/machines/INCONNUE/risque").status_code == 404


def test_pages_servies(client):
    for chemin, script in [("/", "parc.js"), ("/machines/GDIZ_TEX_M_20", "machine.js")]:
        r = client.get(chemin)
        assert r.status_code == 200
        assert f"/static/{script}" in r.text
    assert client.get("/machines/inconnue").status_code == 404


def test_machines_redirige_vers_la_plus_a_risque(client):
    r = client.get("/machines", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"].startswith("/machines/GDIZ_TEX_M_")


def test_fichiers_statiques(client):
    for fichier in ["app.css", "commun.js", "graphiques.js", "parc.js", "machine.js", "logo.png"]:
        r = client.get(f"/static/{fichier}")
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-cache"
