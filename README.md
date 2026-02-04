# SADOP - Système Autonome de Diagnostic et d'Optimisation de Performance de Base de Données

## 📋 Description du Projet

Le SADOP est un système intelligent qui utilise l'IA pour améliorer automatiquement la performance d'une base de données MySQL. Il combine plusieurs technologies d'IA avancées :

- **Machine Learning / Deep Learning** : Pour le diagnostic prédictif de performance
- **Apprentissage par Renforcement (RL)** : Pour l'optimisation automatique des index
- **IA Générative (LLM)** : Pour une interface en langage naturel

## 🎯 Objectifs Principaux

1. **Diagnostic Prédictif** : Prédire quelles requêtes seront lentes avant qu'elles ne deviennent problématiques
2. **Optimisation Automatique** : Créer et gérer des index de manière autonome via apprentissage par renforcement
3. **Interface Naturelle** : Permettre aux administrateurs d'interagir avec le système en langage naturel

## 🏗️ Architecture du Projet

```
SADOP/
├── src/
│   ├── data_collection/      # Collecte des données MySQL
│   ├── ml_diagnostic/         # Moteur ML/DL de diagnostic
│   ├── rl_optimizer/          # Agent RL d'optimisation
│   ├── llm_interface/         # Interface en langage naturel
│   └── utils/                 # Utilitaires communs
├── tests/                     # Tests unitaires et d'intégration
├── data/                      # Données brutes et traitées
├── models/                    # Modèles entraînés
├── configs/                   # Fichiers de configuration
├── notebooks/                 # Jupyter notebooks pour expérimentation
├── docker/                    # Configuration Docker
└── docs/                      # Documentation détaillée
```

## 🚀 Composants Techniques

### 1. Collecte de Données (Data Pipeline)
- Extraction des Slow Query Logs
- Analyse du Performance Schema
- Capture des plans d'exécution (EXPLAIN)
- Feature engineering avancé

### 2. Moteur de Diagnostic ML/DL (4 points)
- Classification binaire : Requête lente vs rapide
- Régression : Prédiction du temps d'exécution
- Modèles : XGBoost, LightGBM, Réseaux de neurones

### 3. Agent d'Optimisation RL (6 points)
- Algorithmes : DQN (Deep Q-Network) ou PPO (Proximal Policy Optimization)
- Actions : CREATE INDEX, DROP INDEX, NO-OP
- Récompense : Amélioration de performance - Coût de l'action

### 4. Interface LLM (4 points)
- RAG (Retrieval-Augmented Generation)
- LangChain pour orchestration
- Traduction langage naturel → SQL optimisé

## 💻 Technologies Utilisées

- **Python 3.10+**
- **MySQL** : Base de données cible
- **Scikit-learn, XGBoost, LightGBM** : Machine Learning
- **PyTorch / TensorFlow** : Deep Learning
- **Stable-Baselines3** : Apprentissage par Renforcement
- **LangChain** : Orchestration LLM
- **Docker / Docker Compose** : Conteneurisation
- **Prometheus / Grafana** : Monitoring (optionnel)

## 📦 Installation

### Prérequis
```bash
- Python 3.10+
- Docker & Docker Compose
- MySQL 8.0+
- 8GB+ RAM recommandé
```

### Installation des dépendances
```bash
# Cloner le projet
git clone <repository-url>
cd sadop-project

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt
```

### Lancement avec Docker
```bash
# Démarrer l'environnement complet
docker-compose up -d

# Vérifier que MySQL est prêt
docker-compose ps
```

## 🏃 Démarrage Rapide

### 1. Initialiser la base de données
```bash
python src/data_collection/init_database.py
```

### 2. Générer des données de test
```bash
python src/data_collection/generate_workload.py
```

### 3. Entraîner le modèle de diagnostic
```bash
python src/ml_diagnostic/train_model.py
```

### 4. Lancer l'agent RL
```bash
python src/rl_optimizer/train_agent.py
```

### 5. Démarrer l'interface LLM
```bash
python src/llm_interface/app.py
```

## 📊 Répartition des Tâches (Groupe de 6)

### Personnes 1 & 2 : Ingénieurs BDD & Administration
- Conception du schéma MySQL
- Configuration du monitoring
- Scripts d'injection de charge
- Extraction des métriques

### Personnes 3 & 4 : Data Scientists ML/DL
- Feature Engineering
- Développement du moteur de diagnostic
- Évaluation des modèles
- Optimisation des performances

### Personnes 5 & 6 : Chercheurs IA & Développement
- Développement de l'Agent RL
- Interface utilisateur/API
- Intégration IA Générative
- Connexion système complet

## 📈 Métriques d'Évaluation

### Diagnostic ML/DL
- Précision, Rappel, F1-Score (classification)
- RMSE, MAE (régression)
- Courbes ROC/AUC

### Agent RL
- Récompense cumulative moyenne
- Temps moyen d'exécution des requêtes
- Nombre d'index créés vs utilisés
- Espace disque consommé

### Interface LLM
- Précision de traduction NL → SQL
- Temps de réponse
- Satisfaction utilisateur

## 📚 Documentation

- [Guide de démarrage détaillé](docs/getting_started.md)
- [Architecture technique](docs/architecture.md)
- [Guide du Feature Engineering](docs/feature_engineering.md)
- [Configuration MySQL](docs/mysql_setup.md)
- [API Reference](docs/api_reference.md)

## 🔬 Potentiel de Recherche

Ce projet présente plusieurs aspects innovants :

1. **Apprentissage par Renforcement pour l'administration BDD** : Sujet de recherche actuel
2. **IA Générative pour l'administration système** : Application moderne des LLMs
3. **Pipeline ML/DL pour le diagnostic prédictif** : Optimisation en temps réel

## 📝 Livrable Final

- **Rapport académique détaillé** (30% de la note)
- **Code source documenté** avec GitHub
- **Démonstration live** du SADOP (70%)
- **Présentation PowerPoint** des résultats

## 🤝 Contribution

1. Fork le projet
2. Créer une branche feature (`git checkout -b feature/AmazingFeature`)
3. Commit les changements (`git commit -m 'Add some AmazingFeature'`)
4. Push vers la branche (`git push origin feature/AmazingFeature`)
5. Ouvrir une Pull Request

## 📄 Licence

Ce projet est développé dans le cadre du module APBD, M2-TI 2025-26, sous la supervision de Dr. Djerbi.

## ✉️ Contact

Pour toute question concernant le projet, contactez les membres de l'équipe ou Dr. Djerbi.

---

**Note** : Ce projet combine Administration et Programmation de BD avec les concepts modernes de l'IA (ML/DL, RL, LangChain, LLMs) pour créer un système innovant et académiquement pertinent.
