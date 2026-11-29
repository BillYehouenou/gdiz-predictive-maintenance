# GDIZ Maintenance prédictive

> **In English.** A predictive-maintenance portfolio project for a simulated textile plant in Benin (50 machines,
> 2 years of 30-minute sensor readings driven by real local weather and grid outages). A calibrated LightGBM model
> estimates, for every machine, the probability of a failure within the next 5 days and explains it with SHAP values;
> MLflow tracks runs and promotes a `@champion` only if the net value saved does not drop. A FastAPI dashboard turns
> alerts into work orders whose closing report is stored as a ground-truth label. Everything runs offline.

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

Le premier lancement prend une trentaine de secondes (simulation, entraînement, scoring), les suivants quelques secondes.

Tout tourne hors ligne : la météo horaire réelle de la GDIZ sur 2024-2025 est versionnée dans
`src/meteo_2024_2025.csv`. Source : [Open-Meteo](https://open-meteo.com) (réanalyse ERA5 et poussière CAMS),
licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). La police Inter est servie localement (licence OFL).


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


## Limites

- **Données simulées.** La météo et les délestages sont réels ou réalistes, mais l'usure, les pannes et les capteurs
  sortent d'une simulation calibrée à la main ; les codes de panne reprennent ceux du jeu AI4I 2020.
- **Modèle jamais confronté à de vraies données.** Ses performances mesurent sa capacité à retrouver la physique
  simulée, pas celle d'un atelier réel.
- **Pour un vrai site**, il faudrait : l'historique réel des pannes et des interventions (GMAO), des capteurs
  installés sur les machines, et un réentraînement propre à chaque site, nourri des comptes rendus de clôture que
  l'application enregistre déjà comme étiquettes.


## Méthodologie

Toute la documentation technique est dans [architecture.pdf](docs/architecture.pdf) : physique simulée, capteurs IoT,
GMAO, protocole de validation, modèles comparés et API.


## Licence

Code sous licence [MIT](LICENSE). Météo : Open-Meteo, CC BY 4.0. Police Inter : SIL Open Font License 1.1. Photos
d'illustration des machines : Unsplash ([crédits](web/static/machines/CREDITS.md)).
