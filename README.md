# GDIZ Maintenance prédictive

Anticiper les pannes de machines textiles avant qu'elles n'arrêtent la production. Un atelier textile béninois, sur 2 ans avec des données de capteurs IoT, météo et réseau SBEE. Chaque machine est évaluée toutes les 30 minutes pour répondre à une question : **va-t-elle tomber en panne dans les 5 prochains jours et pourquoi ?**


![Démonstration du tableau de bord : indicateurs du parc, plan de l'atelier, fiche machine et ordre de travail](docs/demo.gif)


## Essayer en deux commandes

Prérequis : Python 3.11+ et [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/BillYehouenou/gdiz-predictive-maintenance.git
cd gdiz-predictive-maintenance
make install   # dépendances
make demo      # données, entraînement et scoring s'ils manquent, puis le tableau de bord sur http://localhost:8000
```

## Docker

Avec Docker seulement (ni Python ni uv) : un seul conteneur prépare ce qui manque puis sert le tableau de bord.
Données et registre MLflow sont gardés dans un volume.

```bash
make docker-up    # docker compose up : rend la main quand http://localhost:8000 est prêt
make docker-down  # arrête (docker compose down -v efface aussi les données et le registre)
```


## Suivi des modèles

Le registre MLflow est une base SQLite (`data/mlflow.db`), sans serveur. Chaque entraînement est enregistré, et la
version n'est promue `@champion` que si son gain net en validation ne baisse pas. `make mlflow-ui` ouvre l'interface
MLflow sur http://localhost:5050.

*GitHub Actions* : lint et types, tests (dont une simulation sans réseau), build Docker, à chaque push et PR vers main.


## Méthodologie

Toute la documentation technique est dans [architecture.pdf](docs/architecture.pdf) : physique simulée, capteurs IoT,
GMAO, protocole de validation, modèles comparés et API.
