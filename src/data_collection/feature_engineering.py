"""
Feature Engineering Module
Transforms raw MySQL data into features for ML models
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder
import hashlib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryFeatureExtractor:
    """Extract features from SQL queries and execution plans"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.fitted = False
    
    def extract_query_features(self, query: str) -> Dict[str, any]:
        """
        Extract features from a SQL query text
        
        Args:
            query: SQL query string
            
        Returns:
            Dictionary of features
        """
        features = {}
        query_upper = query.upper()
        
        # Basic query characteristics
        features['query_length'] = len(query)
        features['query_word_count'] = len(query.split())
        
        # SQL clauses count
        features['num_select'] = query_upper.count('SELECT')
        features['num_from'] = query_upper.count('FROM')
        features['num_where'] = query_upper.count('WHERE')
        features['num_join'] = query_upper.count('JOIN')
        features['num_inner_join'] = query_upper.count('INNER JOIN')
        features['num_left_join'] = query_upper.count('LEFT JOIN')
        features['num_right_join'] = query_upper.count('RIGHT JOIN')
        features['num_group_by'] = query_upper.count('GROUP BY')
        features['num_order_by'] = query_upper.count('ORDER BY')
        features['num_having'] = query_upper.count('HAVING')
        features['num_limit'] = query_upper.count('LIMIT')
        features['num_distinct'] = query_upper.count('DISTINCT')
        features['num_union'] = query_upper.count('UNION')
        
        # Aggregate functions
        features['has_count'] = int('COUNT(' in query_upper)
        features['has_sum'] = int('SUM(' in query_upper)
        features['has_avg'] = int('AVG(' in query_upper)
        features['has_max'] = int('MAX(' in query_upper)
        features['has_min'] = int('MIN(' in query_upper)
        
        # Subqueries
        features['num_subqueries'] = query_upper.count('SELECT') - 1  # Subtract main SELECT
        features['has_subquery'] = int(features['num_subqueries'] > 0)
        
        # Wildcard selection
        features['uses_wildcard'] = int('SELECT *' in query_upper)
        
        # Functions and operations
        features['num_like'] = query_upper.count('LIKE')
        features['num_in'] = query_upper.count(' IN ')
        features['num_and'] = query_upper.count(' AND ')
        features['num_or'] = query_upper.count(' OR ')
        features['num_not'] = query_upper.count(' NOT ')
        
        # Calculate complexity score
        features['complexity_score'] = (
            features['num_join'] * 2 +
            features['num_subqueries'] * 3 +
            features['num_group_by'] * 2 +
            features['num_order_by'] +
            features['num_where']
        )
        
        return features
    
    def extract_explain_features(self, explain_dict: Dict) -> Dict[str, any]:
        """
        Extract features from EXPLAIN plan
        
        Args:
            explain_dict: Dictionary with EXPLAIN results
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        if not explain_dict:
            return {
                'explain_rows_total': 0,
                'explain_has_index': 0,
                'explain_has_filesort': 0,
                'explain_has_temp_table': 0,
                'explain_join_type_all': 0,
                'explain_join_type_index': 0,
                'explain_join_type_range': 0,
                'explain_join_type_ref': 0,
            }
        
        # Total estimated rows
        if 'rows' in explain_dict:
            rows = [r for r in explain_dict['rows'] if r is not None]
            features['explain_rows_total'] = sum(rows) if rows else 0
            features['explain_rows_max'] = max(rows) if rows else 0
            features['explain_rows_avg'] = np.mean(rows) if rows else 0
        
        # Index usage
        if 'key' in explain_dict:
            keys = explain_dict['key']
            features['explain_has_index'] = int(any(k is not None and k != 'NULL' for k in keys))
            features['explain_num_indexes_used'] = sum(1 for k in keys if k and k != 'NULL')
        
        # Join types
        if 'type' in explain_dict:
            types = explain_dict['type']
            features['explain_join_type_all'] = types.count('ALL')
            features['explain_join_type_index'] = types.count('index')
            features['explain_join_type_range'] = types.count('range')
            features['explain_join_type_ref'] = types.count('ref')
            features['explain_join_type_eq_ref'] = types.count('eq_ref')
            features['explain_join_type_const'] = types.count('const')
        
        # Extra information
        if 'Extra' in explain_dict:
            extra = ' '.join([str(e) for e in explain_dict['Extra'] if e])
            features['explain_has_filesort'] = int('filesort' in extra.lower())
            features['explain_has_temp_table'] = int('temporary' in extra.lower())
            features['explain_has_using_where'] = int('Using where' in extra)
            features['explain_has_using_index'] = int('Using index' in extra)
        
        return features
    
    def extract_context_features(self, 
                                 table_stats: pd.DataFrame,
                                 server_status: Dict,
                                 table_names: List[str]) -> Dict[str, any]:
        """
        Extract context features from database state
        
        Args:
            table_stats: DataFrame with table statistics
            server_status: Dictionary with server status
            table_names: List of table names used in query
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        # Table size features
        if not table_stats.empty and table_names:
            relevant_tables = table_stats[table_stats['TABLE_NAME'].isin(table_names)]
            
            if not relevant_tables.empty:
                features['total_table_rows'] = relevant_tables['TABLE_ROWS'].sum()
                features['max_table_rows'] = relevant_tables['TABLE_ROWS'].max()
                features['total_data_length'] = relevant_tables['DATA_LENGTH'].sum()
                features['total_index_length'] = relevant_tables['INDEX_LENGTH'].sum()
                features['num_tables_involved'] = len(relevant_tables)
            else:
                features['total_table_rows'] = 0
                features['max_table_rows'] = 0
                features['total_data_length'] = 0
                features['total_index_length'] = 0
                features['num_tables_involved'] = 0
        else:
            features['total_table_rows'] = 0
            features['max_table_rows'] = 0
            features['total_data_length'] = 0
            features['total_index_length'] = 0
            features['num_tables_involved'] = 0
        
        # Server status features
        if server_status:
            # Buffer pool metrics
            features['innodb_buffer_pool_reads'] = int(server_status.get('Innodb_buffer_pool_reads', 0))
            features['innodb_buffer_pool_read_requests'] = int(server_status.get('Innodb_buffer_pool_read_requests', 0))
            
            # Calculate cache hit ratio
            if features['innodb_buffer_pool_read_requests'] > 0:
                features['buffer_pool_hit_ratio'] = 1 - (
                    features['innodb_buffer_pool_reads'] / features['innodb_buffer_pool_read_requests']
                )
            else:
                features['buffer_pool_hit_ratio'] = 0
            
            # Connection metrics
            features['threads_connected'] = int(server_status.get('Threads_connected', 0))
            features['threads_running'] = int(server_status.get('Threads_running', 0))
            
            # Query metrics
            features['queries'] = int(server_status.get('Queries', 0))
            features['slow_queries'] = int(server_status.get('Slow_queries', 0))
        
        return features
    
    def combine_features(self, 
                        query: str,
                        explain_dict: Dict,
                        table_stats: pd.DataFrame,
                        server_status: Dict,
                        table_names: List[str]) -> pd.Series:
        """
        Combine all features into a single feature vector
        
        Args:
            query: SQL query string
            explain_dict: EXPLAIN plan dictionary
            table_stats: Table statistics DataFrame
            server_status: Server status dictionary
            table_names: List of table names in query
            
        Returns:
            pandas Series with all features
        """
        features = {}
        
        # Extract all feature types
        features.update(self.extract_query_features(query))
        features.update(self.extract_explain_features(explain_dict))
        features.update(self.extract_context_features(table_stats, server_status, table_names))
        
        return pd.Series(features)
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = None) -> pd.DataFrame:
        """
        Fit scalers and transform features
        
        Args:
            df: DataFrame with features
            target_col: Name of target column (to exclude from scaling)
            
        Returns:
            Transformed DataFrame
        """
        # Separate numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        # Fit and transform numeric features
        if numeric_cols:
            df[numeric_cols] = self.scaler.fit_transform(df[numeric_cols])
        
        self.fitted = True
        logger.info(f"Fitted feature scaler on {len(numeric_cols)} numeric columns")
        
        return df
    
    def transform(self, df: pd.DataFrame, target_col: str = None) -> pd.DataFrame:
        """
        Transform features using fitted scalers
        
        Args:
            df: DataFrame with features
            target_col: Name of target column (to exclude from scaling)
            
        Returns:
            Transformed DataFrame
        """
        if not self.fitted:
            raise ValueError("Feature extractor must be fitted before transform")
        
        # Separate numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        # Transform numeric features
        if numeric_cols:
            df[numeric_cols] = self.scaler.transform(df[numeric_cols])
        
        return df


if __name__ == "__main__":
    # Example usage
    extractor = QueryFeatureExtractor()
    
    # Test query
    query = """
    SELECT c.customer_id, c.first_name, c.last_name, COUNT(o.order_id) as order_count
    FROM customers c
    LEFT JOIN orders o ON c.customer_id = o.customer_id
    WHERE c.city = 'Paris'
    GROUP BY c.customer_id, c.first_name, c.last_name
    HAVING order_count > 5
    ORDER BY order_count DESC
    LIMIT 10
    """
    
    features = extractor.extract_query_features(query)
    print("Query Features:")
    for key, value in features.items():
        print(f"  {key}: {value}")
