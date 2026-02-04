"""
Complete ML Training Script
Trains the slow query prediction model from collected data
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
from datetime import datetime

from src.data_collection.mysql_collector import MySQLDataCollector
from src.data_collection.feature_engineering import QueryFeatureExtractor
from src.ml_diagnostic.predictor import SlowQueryPredictor
from configs.config import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def collect_training_data(collector: MySQLDataCollector, min_samples: int = 1000) -> pd.DataFrame:
    """
    Collect training data from MySQL
    
    Args:
        collector: MySQLDataCollector instance
        min_samples: Minimum number of samples required
        
    Returns:
        DataFrame with features and target
    """
    logger.info("Collecting training data...")
    
    # Collect slow queries
    slow_queries = collector.collect_slow_queries(min_execution_time=0.1)
    
    if len(slow_queries) < min_samples:
        logger.warning(f"Only {len(slow_queries)} samples found, need at least {min_samples}")
        logger.info("Consider running workload generator to create more data")
    
    # Get table statistics and server status (for context features)
    table_stats = collector.collect_table_statistics()
    server_status = collector.collect_server_status()
    
    # Initialize feature extractor
    extractor = QueryFeatureExtractor()
    
    # Extract features for each query
    features_list = []
    
    logger.info("Extracting features...")
    for idx, row in slow_queries.iterrows():
        query = row['query_text']
        execution_time = row['avg_execution_time']
        
        # Extract query features
        query_features = extractor.extract_query_features(query)
        
        # Get EXPLAIN plan
        explain_dict = collector.get_query_explain(query)
        explain_features = extractor.extract_explain_features(explain_dict)
        
        # Extract table names (simplified)
        table_names = extractor._extract_tables(query)
        
        # Get context features
        context_features = extractor.extract_context_features(
            table_stats, server_status, table_names
        )
        
        # Combine all features
        all_features = {**query_features, **explain_features, **context_features}
        all_features['execution_time'] = execution_time
        all_features['query_hash'] = row['query_hash']
        all_features['query_text'] = query[:200]  # Truncate for storage
        
        features_list.append(all_features)
        
        if (idx + 1) % 100 == 0:
            logger.info(f"Processed {idx + 1}/{len(slow_queries)} queries")
    
    # Create DataFrame
    df = pd.DataFrame(features_list)
    
    logger.info(f"Collected {len(df)} samples with {len(df.columns)} features")
    
    # Save raw features
    output_path = config.DATA_PROCESSED_DIR / f"features_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Saved features to {output_path}")
    
    return df


def train_and_evaluate_model(df: pd.DataFrame, model_type: str = 'xgboost') -> dict:
    """
    Train and evaluate the ML model
    
    Args:
        df: DataFrame with features and target
        model_type: Type of model to train
        
    Returns:
        Dictionary with training results
    """
    logger.info(f"Training {model_type} model...")
    
    # Initialize predictor
    predictor = SlowQueryPredictor(
        model_type=model_type,
        threshold=config.SLOW_QUERY_THRESHOLD
    )
    
    # Prepare data
    X, y = predictor.prepare_data(df, target_col='execution_time')
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config.ML_TEST_SIZE,
        random_state=config.ML_RANDOM_STATE,
        stratify=y
    )
    
    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    logger.info(f"Class balance - Train: {y_train.sum()}/{len(y_train)}, Test: {y_test.sum()}/{len(y_test)}")
    
    # Train model
    train_metrics = predictor.train(
        X_train, y_train,
        cv_folds=config.ML_CV_FOLDS,
        tune_hyperparameters=False  # Set to True for better results but longer training
    )
    
    # Evaluate on test set
    eval_metrics = predictor.evaluate(X_test, y_test)
    
    # Combine metrics
    results = {
        'model_type': model_type,
        'training_samples': len(X_train),
        'test_samples': len(X_test),
        'train_metrics': train_metrics,
        'eval_metrics': eval_metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    # Plot visualizations
    logger.info("Creating visualizations...")
    
    # Feature importance
    if predictor.feature_importance is not None:
        plot_path = config.MODEL_DIR / f"feature_importance_{model_type}.png"
        predictor.plot_feature_importance(save_path=plot_path)
    
    # Confusion matrix
    y_pred = predictor.predict(X_test)[0]
    cm_path = config.MODEL_DIR / f"confusion_matrix_{model_type}.png"
    predictor.plot_confusion_matrix(y_test, y_pred, save_path=cm_path)
    
    # Save model
    model_path = config.MODEL_DIR / f"slow_query_predictor_{model_type}.joblib"
    predictor.save_model(model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Save metrics
    metrics_path = config.MODEL_DIR / f"metrics_{model_type}.json"
    with open(metrics_path, 'w') as f:
        json.dump({
            k: v for k, v in results.items() 
            if k not in ['train_metrics', 'eval_metrics']
        }, f, indent=2)
    
    detailed_metrics_path = config.MODEL_DIR / f"detailed_metrics_{model_type}.json"
    with open(detailed_metrics_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            return obj
        
        json.dump(convert_types(results), f, indent=2)
    
    logger.info(f"Metrics saved to {metrics_path}")
    
    return results


def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare multiple models
    
    Args:
        df: DataFrame with features and target
        
    Returns:
        DataFrame with comparison results
    """
    logger.info("Comparing multiple models...")
    
    models = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
    results_list = []
    
    for model_type in models:
        try:
            logger.info(f"\n{'='*60}")
            logger.info(f"Training {model_type.upper()}")
            logger.info(f"{'='*60}\n")
            
            results = train_and_evaluate_model(df, model_type)
            
            results_list.append({
                'model': model_type,
                'accuracy': results['eval_metrics']['accuracy'],
                'precision': results['eval_metrics']['precision'],
                'recall': results['eval_metrics']['recall'],
                'f1_score': results['eval_metrics']['f1_score'],
                'auc_score': results['eval_metrics']['auc_score'],
                'cv_mean': results['train_metrics']['cv_mean'],
                'cv_std': results['train_metrics']['cv_std']
            })
            
        except Exception as e:
            logger.error(f"Error training {model_type}: {e}")
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results_list)
    
    # Sort by F1 score
    comparison_df = comparison_df.sort_values('f1_score', ascending=False)
    
    # Display comparison
    logger.info("\n" + "="*80)
    logger.info("MODEL COMPARISON")
    logger.info("="*80)
    print(comparison_df.to_string(index=False))
    logger.info("="*80 + "\n")
    
    # Save comparison
    comparison_path = config.MODEL_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info(f"Comparison saved to {comparison_path}")
    
    return comparison_df


def main():
    """Main training pipeline"""
    logger.info("="*80)
    logger.info("SADOP - ML Model Training Pipeline")
    logger.info("="*80)
    
    # Initialize MySQL collector
    logger.info("Connecting to MySQL...")
    collector = MySQLDataCollector(
        host=config.MYSQL_HOST,
        port=config.MYSQL_PORT,
        database=config.MYSQL_DATABASE,
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD
    )
    
    try:
        # Collect training data
        df = collect_training_data(collector, min_samples=100)
        
        if len(df) < 100:
            logger.error("Insufficient data for training. Please generate more workload data.")
            logger.info("Run: python src/data_collection/workload_generator.py")
            return
        
        # Train and compare models
        comparison = compare_models(df)
        
        # Get best model
        best_model = comparison.iloc[0]['model']
        logger.info(f"\n🏆 Best model: {best_model.upper()}")
        logger.info(f"   F1-Score: {comparison.iloc[0]['f1_score']:.4f}")
        logger.info(f"   Accuracy: {comparison.iloc[0]['accuracy']:.4f}")
        logger.info(f"   AUC: {comparison.iloc[0]['auc_score']:.4f}")
        
        # Copy best model to default location
        best_model_path = config.MODEL_DIR / f"slow_query_predictor_{best_model}.joblib"
        default_model_path = config.MODEL_DIR / "slow_query_predictor.joblib"
        
        import shutil
        shutil.copy(best_model_path, default_model_path)
        logger.info(f"\n✓ Best model copied to {default_model_path}")
        
        logger.info("\n" + "="*80)
        logger.info("Training pipeline completed successfully!")
        logger.info("="*80)
        
    except Exception as e:
        logger.error(f"Error in training pipeline: {e}", exc_info=True)
    
    finally:
        collector.close()


if __name__ == "__main__":
    main()
