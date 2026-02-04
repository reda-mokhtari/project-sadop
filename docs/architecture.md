# Architecture Technique - SADOP

## Vue d'Ensemble

SADOP est un système distribué composé de plusieurs modules interconnectés qui travaillent ensemble pour fournir un diagnostic et une optimisation autonomes de base de données.

## Architecture Globale

```
┌─────────────────────────────────────────────────────────────────┐
│                      Interface Utilisateur                       │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐   │
│  │   FastAPI    │  │   Jupyter    │  │   Grafana           │   │
│  │   Web API    │  │   Notebooks  │  │   Dashboards        │   │
│  └──────┬───────┘  └──────────────┘  └─────────────────────┘   │
└─────────┼──────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Couche Intelligence IA                        │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐   │
│  │   LangChain  │  │  ML Predictor │  │   RL Optimizer      │   │
│  │   RAG + LLM  │  │  XGBoost/LGBM │  │   DQN/PPO Agent     │   │
│  └──────┬───────┘  └──────┬───────┘  └──────┬──────────────┘   │
└─────────┼──────────────────┼──────────────────┼─────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Couche Collecte de Données                     │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              MySQL Data Collector                         │   │
│  │  • Performance Schema  • Slow Query Log  • EXPLAIN       │   │
│  └──────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │            Feature Engineering Pipeline                   │   │
│  │  • Query Features  • Context Features  • EXPLAIN Features│   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Base de Données MySQL                       │
│  ┌──────────────┐                    ┌──────────────┐          │
│  │  Production  │                    │   Sandbox    │          │
│  │    MySQL     │                    │   MySQL      │          │
│  └──────────────┘                    └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

## Modules Détaillés

### 1. Module de Collecte de Données (`data_collection/`)

#### 1.1 MySQLDataCollector

**Responsabilités :**
- Connexion à MySQL via SQLAlchemy
- Extraction des slow query logs
- Interrogation du Performance Schema
- Capture des plans d'exécution (EXPLAIN)
- Collecte des statistiques serveur et tables

**Technologies :**
- SQLAlchemy 2.0
- mysql-connector-python
- pandas pour le traitement

**Fichiers clés :**
- `mysql_collector.py` : Collecteur principal
- `feature_engineering.py` : Extraction de features
- `workload_generator.py` : Génération de charge

#### 1.2 Feature Engineering Pipeline

**Features Extraites :**

1. **Query Features** (30+ features)
   - Longueur de la requête
   - Nombre de clauses (SELECT, JOIN, WHERE, etc.)
   - Fonctions d'agrégation utilisées
   - Présence de sous-requêtes
   - Score de complexité calculé

2. **EXPLAIN Features** (15+ features)
   - Type de jointure (ALL, index, range, etc.)
   - Utilisation d'index
   - Nombre de lignes estimées
   - Présence de filesort/temporary table

3. **Context Features** (10+ features)
   - Taille des tables impliquées
   - Ratio de cache hit du buffer pool
   - Nombre de connexions actives
   - Statistiques serveur

**Transformation :**
- Normalisation StandardScaler
- Encoding pour features catégorielles
- Gestion des valeurs manquantes

### 2. Module de Diagnostic ML (`ml_diagnostic/`)

#### 2.1 Modèles Disponibles

**Classification Binaire :**
- **XGBoost** (Recommandé)
  - Excellent pour données tabulaires
  - Gestion native des valeurs manquantes
  - Importance des features intégrée
  
- **LightGBM**
  - Plus rapide que XGBoost
  - Mémoire plus efficace
  - Idéal pour grandes datasets

- **Random Forest**
  - Robuste, peu de tuning requis
  - Bonne baseline

- **Gradient Boosting**
  - Bonne performance générale

**Régression (optionnel) :**
- Prédiction du temps d'exécution exact
- Utilise les mêmes modèles en mode régression

#### 2.2 Pipeline d'Entraînement

```
Données brutes
      ↓
Feature Engineering
      ↓
Train/Test Split (80/20)
      ↓
Normalisation
      ↓
Entraînement avec Cross-Validation (5-fold)
      ↓
Hyperparameter Tuning (GridSearchCV optionnel)
      ↓
Évaluation finale
      ↓
Sauvegarde du modèle
```

**Métriques d'Évaluation :**
- Précision, Rappel, F1-Score
- AUC-ROC
- Matrice de confusion
- Feature importance

### 3. Module RL Optimizer (`rl_optimizer/`)

#### 3.1 Environnement Gym Personnalisé

**Espace d'État (Observation Space) :**
```python
[
    Index Configuration (N bits),  # N = nombre de paires (table, colonne)
    Recent Performance (10 floats), # Temps moyens des 10 dernières exécutions
    Table Statistics (M floats)     # M = nombre de tables × 3
]
```

**Espace d'Action (Action Space) :**
```python
Discrete(N + 2) où:
  - 0 à N-1: CREATE INDEX sur paire (table, colonne)
  - N: DROP INDEX aléatoire
  - N+1: NO-OP
```

**Fonction de Récompense :**
```
R = (T_old - T_new) - C_action

où:
  T_old = Temps moyen avant action
  T_new = Temps moyen après action
  C_action = Coût de l'action (temps de création d'index, etc.)
```

#### 3.2 Algorithmes RL Implémentés

**DQN (Deep Q-Network) :**
- Bon pour espaces d'action discrets
- Replay buffer pour stabilité
- Target network pour convergence
- Paramètres par défaut optimisés

**PPO (Proximal Policy Optimization) :**
- Plus stable que DQN
- Meilleur pour tâches complexes
- Clipping pour prévenir grandes mises à jour

**A2C (Advantage Actor-Critic) :**
- Combine value et policy learning
- Plus rapide que PPO
- Bon compromis vitesse/performance

#### 3.3 Contraintes et Sécurité

- Max 5 index par table (configurable)
- Max 20 index total dans la BD (configurable)
- Sandbox isolé pour l'entraînement
- Reset complet entre épisodes

### 4. Module LLM Interface (`llm_interface/`)

#### 4.1 Architecture RAG (Retrieval-Augmented Generation)

**Composants :**

1. **Vector Store (ChromaDB)**
   - Embeddings : sentence-transformers/all-MiniLM-L6-v2
   - Documents : Best practices MySQL, guide d'optimisation
   - Recherche sémantique pour contexte pertinent

2. **LLM Backend**
   - OpenAI GPT-4 (option cloud)
   - Ollama + Llama2 (option locale)
   - Température = 0.7 pour équilibre créativité/précision

3. **LangChain Agent**
   - ReAct agent pattern
   - Tool calling pour actions spécifiques
   - Memory pour conversation contextuelle

#### 4.2 Outils Disponibles

**DiagnoseSlowQueries :**
```python
Input: Texte libre
Output: Liste top 5 requêtes lentes avec métriques
```

**GetIndexRecommendations :**
```python
Input: Texte libre
Output: Recommandations d'index basées sur RL agent
```

**ExplainQuery :**
```python
Input: Requête SQL
Output: Plan EXPLAIN analysé avec warnings
```

**GetDatabaseStats :**
```python
Input: Texte libre
Output: Statistiques globales de la BD
```

#### 4.3 Traduction NL → SQL

**Approche :**
1. Extraction du schéma de la BD
2. Prompt engineering avec contexte schéma
3. Génération SQL via LLM
4. Nettoyage et validation

**Exemple :**
```
Input: "Trouve les clients de Paris avec plus de 5 commandes"
Output: 
  SELECT c.* 
  FROM customers c
  JOIN orders o ON c.customer_id = o.customer_id
  WHERE c.city = 'Paris'
  GROUP BY c.customer_id
  HAVING COUNT(o.order_id) > 5
```

### 5. API FastAPI

#### 5.1 Endpoints

**GET /**
- Description système
- Version
- Status

**GET /health**
- Health check
- Status des composants

**POST /analyze-query**
```json
Request: {
  "query": "SELECT ...",
  "include_explain": true
}
Response: {
  "predicted_slow": bool,
  "predicted_probability": float,
  "explain_plan": {...},
  "recommendations": [...]
}
```

**GET /slow-queries**
```json
Response: {
  "queries": [...],
  "count": int
}
```

**GET /database-stats**
```json
Response: {
  "total_tables": int,
  "total_rows": int,
  "total_data_size_mb": float,
  "largest_tables": [...]
}
```

**POST /chat**
```json
Request: {
  "query": "Question en langage naturel"
}
Response: {
  "response": "Réponse de l'assistant",
  "sql_query": "SELECT ..." (optionnel)
}
```

**GET /index-recommendations**
```json
Response: {
  "recommendations": [...],
  "count": int
}
```

#### 5.2 Sécurité et Performance

- CORS configuré pour développement
- Rate limiting (à implémenter en production)
- Validation Pydantic
- Gestion d'erreurs robuste
- Logging structuré

## Flux de Données

### Scénario 1 : Diagnostic de Requête

```
User → API /analyze-query
  ↓
Feature Extractor
  ↓
ML Predictor → Probabilité slow query
  ↓
MySQL Collector → EXPLAIN plan
  ↓
Analyse et recommandations
  ↓
Response to User
```

### Scénario 2 : Optimisation RL

```
Workload Queries → RL Environment
  ↓
Agent observe État
  ↓
Agent choisit Action (CREATE/DROP/NOOP)
  ↓
MySQL Sandbox exécute action
  ↓
Mesure performance
  ↓
Calculate Reward
  ↓
Update Agent Policy
  ↓
Repeat pour N épisodes
  ↓
Best Agent → Recommendations
```

### Scénario 3 : Chat NL

```
User Question → LangChain Agent
  ↓
Vector Store → Retrieve context
  ↓
Agent decide Tool
  ↓
Execute Tool → Get Data
  ↓
LLM generate Response
  ↓
Return to User
```

## Considérations de Performance

### Optimisations Implémentées

1. **Caching**
   - EXPLAIN plans cachés par query hash
   - Features cachées pour requêtes répétées

2. **Batch Processing**
   - Génération de données par batches
   - Prédictions ML en batch

3. **Connexions Pooling**
   - SQLAlchemy connection pool
   - Connexions réutilisées

4. **Lazy Loading**
   - Modèles chargés au startup
   - Données chargées à la demande

### Scalabilité

**Horizontale :**
- API stateless → multiple instances
- Load balancer devant API
- Distributed vector store (Chroma)

**Verticale :**
- Augmenter RAM pour buffer pool
- Plus de CPU pour ML/RL training
- SSD pour MySQL

## Monitoring et Observabilité

### Métriques Collectées

**Application :**
- Temps de réponse API
- Taux d'erreur
- Nombre de requêtes
- Utilisation mémoire/CPU

**MySQL :**
- Query time distribution
- Slow query count
- Buffer pool hit ratio
- Table scan rate
- Index usage statistics

**ML/RL :**
- Model accuracy
- Prediction latency
- Training loss
- Reward progression

### Stack de Monitoring

- **Prometheus** : Collecte de métriques
- **Grafana** : Visualisation
- **MySQL Exporter** : Métriques MySQL
- **TensorBoard** : Monitoring RL training

## Sécurité

### Implémentations

1. **Credentials Management**
   - .env pour secrets
   - Pas de hardcoded passwords
   - .gitignore pour .env

2. **Database Access**
   - User dédié avec permissions limitées
   - Sandbox isolé pour RL
   - No root access from app

3. **API Security** (à améliorer en production)
   - HTTPS obligatoire
   - API keys / JWT tokens
   - Rate limiting
   - Input validation

## Technologies Utilisées

### Backend
- Python 3.10+
- FastAPI
- SQLAlchemy 2.0
- Pydantic

### Machine Learning
- scikit-learn
- XGBoost / LightGBM
- PyTorch (si DL)
- Stable-Baselines3

### IA Générative
- LangChain
- OpenAI API / Ollama
- ChromaDB
- HuggingFace Transformers

### Infrastructure
- Docker / Docker Compose
- MySQL 8.0
- Prometheus
- Grafana

### Développement
- Jupyter Lab
- pytest
- black / flake8
- Git / GitHub

## Déploiement

### Environnement de Développement
```bash
docker-compose up -d
source venv/bin/activate
python src/llm_interface/app.py
```

### Environnement de Production (recommandations)

1. **Kubernetes**
   - Pods pour API
   - StatefulSet pour MySQL
   - Services pour load balancing

2. **CI/CD**
   - GitHub Actions
   - Tests automatiques
   - Deployment automatique

3. **Backup**
   - Snapshots MySQL quotidiens
   - Backup des modèles ML/RL
   - Version control du code

## Prochaines Améliorations

1. **Features à Ajouter**
   - [ ] Query rewriting automatique
   - [ ] Multi-database support (PostgreSQL)
   - [ ] Alerting proactif
   - [ ] Dashboard temps réel

2. **Optimisations**
   - [ ] Distributed training RL
   - [ ] Model serving optimisé
   - [ ] Caching avancé

3. **Sécurité**
   - [ ] Authentication robuste
   - [ ] Audit logging
   - [ ] Encryption at rest

---

*Ce document est maintenu à jour avec l'évolution du projet.*
