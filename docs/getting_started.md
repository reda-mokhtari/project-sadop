# Guide de Démarrage - SADOP

## Introduction

Bienvenue dans le projet SADOP (Système Autonome de Diagnostic et d'Optimisation de Performance de Base de Données). Ce guide vous accompagnera pas à pas dans la mise en place et l'utilisation du système.

## Prérequis

Avant de commencer, assurez-vous d'avoir installé :

- **Python 3.10+** : [Télécharger Python](https://www.python.org/downloads/)
- **Docker & Docker Compose** : [Télécharger Docker](https://www.docker.com/products/docker-desktop)
- **Git** : [Télécharger Git](https://git-scm.com/downloads)
- **Au moins 8GB de RAM** disponible
- **Espace disque** : Minimum 10GB libre

## Installation Rapide

### Étape 1 : Cloner le Projet

```bash
git clone <repository-url>
cd sadop-project
```

### Étape 2 : Configuration de l'Environnement

1. Copiez le fichier de configuration :
```bash
cp .env.template .env
```

2. Éditez `.env` avec vos paramètres :
```bash
nano .env  # ou vim .env ou votre éditeur préféré
```

**Configuration minimale requise :**
- Si vous utilisez OpenAI : Ajoutez votre `OPENAI_API_KEY`
- Si vous utilisez un LLM local : Configurez `LOCAL_LLM_BASE_URL`

### Étape 3 : Démarrage Rapide

Exécutez le script de démarrage automatique :

```bash
./quick-start.sh
```

Ce script va :
- Créer l'environnement virtuel Python
- Installer toutes les dépendances
- Démarrer les conteneurs Docker (MySQL, Grafana, Prometheus, etc.)
- Générer des données de test
- Vérifier que tout fonctionne

## Installation Manuelle (Alternative)

Si vous préférez une installation manuelle :

### 1. Créer l'Environnement Virtuel

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

### 2. Installer les Dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Démarrer Docker

```bash
docker-compose up -d
```

### 4. Vérifier MySQL

```bash
docker-compose ps
docker-compose logs mysql
```

### 5. Générer des Données de Test

```bash
python src/data_collection/workload_generator.py
```

## Utilisation du Système

### 1. Entraînement du Modèle ML de Diagnostic

Le modèle ML prédit si une requête sera lente :

```bash
python src/ml_diagnostic/train_model.py
```

**Sorties attendues :**
- Modèle sauvegardé dans `./models/slow_query_predictor.joblib`
- Métriques d'évaluation dans `./models/evaluation_metrics.json`
- Graphiques de performance dans `./models/`

**Métriques importantes :**
- **Précision** : Pourcentage de prédictions correctes
- **Rappel** : Pourcentage de requêtes lentes détectées
- **F1-Score** : Moyenne harmonique de précision et rappel
- **AUC-ROC** : Qualité de la classification

### 2. Entraînement de l'Agent RL d'Optimisation

L'agent RL apprend à créer des index optimaux :

```bash
python src/rl_optimizer/train_agent.py
```

**Paramètres configurables** (dans `.env`) :
- `RL_ALGORITHM` : DQN, PPO, ou A2C
- `RL_TRAINING_EPISODES` : Nombre d'épisodes d'entraînement
- `RL_LEARNING_RATE` : Taux d'apprentissage

**Durée estimée :**
- 1000 épisodes : ~2-3 heures
- 5000 épisodes : ~10-12 heures

**Surveillance de l'entraînement :**
```bash
# Dans un autre terminal
tensorboard --logdir ./logs/tensorboard
```

Puis ouvrez http://localhost:6006

### 3. Démarrage de l'Interface API

Lancez le serveur FastAPI :

```bash
python src/llm_interface/app.py
```

L'API sera disponible sur :
- **API** : http://localhost:8000
- **Documentation interactive** : http://localhost:8000/docs
- **Swagger UI** : http://localhost:8000/redoc

### 4. Utilisation de l'API

#### Analyser une Requête

```bash
curl -X POST "http://localhost:8000/analyze-query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "SELECT * FROM customers WHERE city = \"Paris\"",
    "include_explain": true
  }'
```

#### Obtenir des Statistiques de la Base de Données

```bash
curl "http://localhost:8000/database-stats"
```

#### Identifier les Requêtes Lentes

```bash
curl "http://localhost:8000/slow-queries?limit=10"
```

#### Chat avec l'Assistant IA

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Quelles sont les requêtes les plus lentes dans ma base de données?"
  }'
```

## Utilisation avec Jupyter Notebooks

Des notebooks interactifs sont disponibles pour l'expérimentation :

1. Accédez à Jupyter : http://localhost:8888
2. Ouvrez le dossier `notebooks/`
3. Créez un nouveau notebook ou utilisez les exemples

**Notebooks recommandés à créer :**
- `01_data_exploration.ipynb` : Exploration des données
- `02_feature_engineering.ipynb` : Test du feature engineering
- `03_ml_experiments.ipynb` : Expérimentations ML
- `04_rl_training.ipynb` : Visualisation de l'entraînement RL

## Monitoring avec Grafana

1. Accédez à Grafana : http://localhost:3000
2. Login : `admin` / `sadop_admin`
3. Créez des dashboards personnalisés

**Métriques à surveiller :**
- Temps d'exécution des requêtes
- Nombre de requêtes lentes
- Utilisation du buffer pool InnoDB
- Nombre de connexions actives
- Performance de l'agent RL

## Workflow Complet d'Utilisation

### Scénario 1 : Diagnostic d'une Requête Lente

1. **Identifier la requête lente** :
```python
from src.data_collection.mysql_collector import MySQLDataCollector
from configs.config import config

collector = MySQLDataCollector(
    host=config.MYSQL_HOST,
    port=config.MYSQL_PORT,
    database=config.MYSQL_DATABASE,
    user=config.MYSQL_USER,
    password=config.MYSQL_PASSWORD
)

slow_queries = collector.collect_slow_queries(min_execution_time=1.0)
print(slow_queries.head())
```

2. **Analyser avec le modèle ML** :
```python
from src.ml_diagnostic.predictor import SlowQueryPredictor

predictor = SlowQueryPredictor()
predictor.load_model('./models/slow_query_predictor.joblib')

# Prédire sur de nouvelles requêtes
# ... (voir documentation API)
```

3. **Obtenir des recommandations** :
```python
explain_plan = collector.get_query_explain(query)
print(explain_plan)
```

### Scénario 2 : Optimisation Automatique avec RL

1. **Lancer l'environnement RL** :
```python
from src.rl_optimizer.environment import IndexOptimizationEnv

env = IndexOptimizationEnv(
    host=config.MYSQL_SANDBOX_HOST,
    port=config.MYSQL_SANDBOX_PORT,
    database=config.MYSQL_SANDBOX_DATABASE,
    user=config.MYSQL_SANDBOX_USER,
    password=config.MYSQL_SANDBOX_PASSWORD,
    workload_queries=my_queries
)
```

2. **Entraîner l'agent** :
```bash
python src/rl_optimizer/train_agent.py
```

3. **Déployer les index recommandés** :
- Examiner les recommandations dans `./models/index_recommendations.json`
- Tester sur l'environnement sandbox
- Appliquer sur la production après validation

### Scénario 3 : Interface en Langage Naturel

```python
from src.llm_interface.assistant import DatabaseAdminAssistant

assistant = DatabaseAdminAssistant(
    mysql_collector=collector,
    ml_predictor=predictor,
    openai_api_key=config.OPENAI_API_KEY
)

# Poser des questions en langage naturel
response = assistant.query("Quelles tables occupent le plus d'espace?")
print(response)

# Traduire langage naturel en SQL
sql = assistant.translate_nl_to_sql("Trouve les clients de Paris avec plus de 5 commandes")
print(sql)
```

## Tests et Validation

### Tests Unitaires

```bash
pytest tests/
```

### Tests d'Intégration

```bash
pytest tests/integration/ -v
```

### Couverture de Code

```bash
pytest --cov=src tests/
```

## Débogage

### Logs

Les logs sont disponibles dans :
- Application : `./logs/app.log`
- MySQL : `docker-compose logs mysql`
- API : `docker-compose logs sadop-api`

### Problèmes Courants

**1. MySQL ne démarre pas**
```bash
docker-compose down -v
docker-compose up -d mysql
```

**2. Erreur de connexion à la base de données**
- Vérifiez les credentials dans `.env`
- Assurez-vous que MySQL est démarré : `docker-compose ps`

**3. Erreur d'importation Python**
```bash
export PYTHONPATH="${PYTHONPATH}:${PWD}"
```

**4. Mémoire insuffisante**
- Augmentez la mémoire allouée à Docker
- Réduisez le nombre de données de test

## Contribution au Projet

### Répartition des Tâches (Groupe de 6)

**Personnes 1 & 2 : Ingénieurs BDD**
- [ ] Configuration et optimisation MySQL
- [ ] Scripts de génération de données
- [ ] Monitoring et extraction de métriques
- [ ] Documentation de la base de données

**Personnes 3 & 4 : Data Scientists ML**
- [ ] Feature engineering avancé
- [ ] Entraînement et optimisation des modèles ML
- [ ] Évaluation et validation
- [ ] Visualisations et rapports

**Personnes 5 & 6 : Chercheurs IA**
- [ ] Développement de l'environnement RL
- [ ] Entraînement et tuning de l'agent
- [ ] Intégration LangChain et LLM
- [ ] API et interface utilisateur

### Git Workflow

```bash
# Créer une branche pour votre fonctionnalité
git checkout -b feature/ma-fonctionnalite

# Faire vos modifications
git add .
git commit -m "Description claire des changements"

# Pousser vers GitHub
git push origin feature/ma-fonctionnalite

# Créer une Pull Request sur GitHub
```

## Ressources Supplémentaires

- [Documentation MySQL Performance Schema](https://dev.mysql.com/doc/refman/8.0/en/performance-schema.html)
- [Documentation XGBoost](https://xgboost.readthedocs.io/)
- [Documentation Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
- [Documentation LangChain](https://python.langchain.com/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

## Support

Pour toute question :
1. Consultez la documentation dans `docs/`
2. Vérifiez les issues sur GitHub
3. Contactez l'équipe ou Dr. Djerbi

## Prochaines Étapes

Maintenant que votre environnement est configuré :

1. ✅ Explorez les données générées
2. ✅ Entraînez le modèle ML de diagnostic
3. ✅ Lancez l'entraînement de l'agent RL
4. ✅ Testez l'interface en langage naturel
5. ✅ Créez des dashboards personnalisés dans Grafana
6. ✅ Documentez vos résultats et observations

Bon travail avec SADOP ! 🚀
