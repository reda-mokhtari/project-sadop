"""
ML Diagnostic Module
Machine Learning models for predicting slow queries
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_recall_fscore_support,
                            roc_auc_score, roc_curve)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from typing import Tuple, Dict, List
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SlowQueryPredictor:
    """Predicts whether a query will be slow using ML classification"""
    
    def __init__(self, model_type: str = 'xgboost', threshold: float = 1.0):
        """
        Initialize predictor
        
        Args:
            model_type: Type of model ('xgboost', 'lightgbm', 'random_forest', 'gradient_boosting')
            threshold: Threshold in seconds for classifying as slow query
        """
        self.model_type = model_type
        self.threshold = threshold
        self.model = None
        self.feature_names = None
        self.feature_importance = None
        
        logger.info(f"Initialized SlowQueryPredictor with {model_type} model")
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'execution_time') -> Tuple:
        """
        Prepare data for training
        
        Args:
            df: DataFrame with features and target
            target_col: Name of target column
            
        Returns:
            Tuple of (X, y) where y is binary (slow=1, fast=0)
        """
        # Create binary target
        y = (df[target_col] >= self.threshold).astype(int)
        
        # Drop target and non-feature columns
        feature_cols = [col for col in df.columns if col not in [target_col, 'query_text', 'query_hash']]
        X = df[feature_cols]
        
        # Handle missing values
        X = X.fillna(0)
        
        # Store feature names
        self.feature_names = list(X.columns)
        
        logger.info(f"Prepared data: {len(X)} samples, {len(self.feature_names)} features")
        logger.info(f"Class distribution - Slow: {y.sum()}, Fast: {len(y) - y.sum()}")
        
        return X, y
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
             cv_folds: int = 5, tune_hyperparameters: bool = False) -> Dict:
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training target
            cv_folds: Number of cross-validation folds
            tune_hyperparameters: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training {self.model_type} model...")
        
        # Initialize model
        if self.model_type == 'xgboost':
            base_model = XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                n_jobs=-1
            )
            
            if tune_hyperparameters:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.3],
                    'max_depth': [3, 6, 9]
                }
        
        elif self.model_type == 'lightgbm':
            base_model = LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            
            if tune_hyperparameters:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.3],
                    'max_depth': [3, 6, 9]
                }
        
        elif self.model_type == 'random_forest':
            base_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            
            if tune_hyperparameters:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [2, 5, 10]
                }
        
        elif self.model_type == 'gradient_boosting':
            base_model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
            
            if tune_hyperparameters:
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.3],
                    'max_depth': [3, 5, 7]
                }
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Hyperparameter tuning
        if tune_hyperparameters:
            logger.info("Performing hyperparameter tuning...")
            grid_search = GridSearchCV(
                base_model, param_grid, cv=cv_folds, 
                scoring='f1', n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            self.model = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
        else:
            self.model = base_model
            self.model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train, y_train, 
                                     cv=cv_folds, scoring='f1')
        
        # Feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        metrics = {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores.tolist()
        }
        
        logger.info(f"Training completed. CV F1-Score: {metrics['cv_mean']:.4f} (+/- {metrics['cv_std']:.4f})")
        
        return metrics
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Evaluate model on test data
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
        
        logger.info("Evaluating model...")
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
        
        try:
            auc_score = roc_auc_score(y_test, y_pred_proba)
        except:
            auc_score = None
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc_score': auc_score,
            'confusion_matrix': cm.tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        logger.info(f"Evaluation Results:")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1-Score:  {f1:.4f}")
        if auc_score:
            logger.info(f"  AUC:       {auc_score:.4f}")
        
        return metrics
    
    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        
        Args:
            X: Features
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if self.model is None:
            raise ValueError("Model must be trained before prediction")
        
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)[:, 1]
        
        return predictions, probabilities
    
    def plot_feature_importance(self, top_n: int = 20, save_path: Path = None):
        """Plot feature importance"""
        if self.feature_importance is None:
            logger.warning("No feature importance available")
            return
        
        plt.figure(figsize=(10, 8))
        top_features = self.feature_importance.head(top_n)
        
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance - {self.model_type}')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Saved feature importance plot to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_confusion_matrix(self, y_test: pd.Series, y_pred: np.ndarray, save_path: Path = None):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Fast', 'Slow'],
                   yticklabels=['Fast', 'Slow'])
        plt.title(f'Confusion Matrix - {self.model_type}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Saved confusion matrix to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def save_model(self, path: Path):
        """Save model to disk"""
        if self.model is None:
            raise ValueError("No model to save")
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'threshold': self.threshold,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Saved model to {path}")
    
    def load_model(self, path: Path):
        """Load model from disk"""
        model_data = joblib.load(path)
        
        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.threshold = model_data['threshold']
        self.feature_names = model_data['feature_names']
        self.feature_importance = model_data.get('feature_importance')
        
        logger.info(f"Loaded {self.model_type} model from {path}")


if __name__ == "__main__":
    # Example usage
    logger.info("SlowQueryPredictor module loaded successfully")
