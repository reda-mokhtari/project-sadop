"""
Data Collection Module
Handles extraction of MySQL performance data, slow query logs, and EXPLAIN plans
"""

import mysql.connector
from sqlalchemy import create_engine, text
import pandas as pd
import hashlib
import re
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MySQLDataCollector:
    """Collects performance data from MySQL database"""
    
    def __init__(self, host: str, port: int, database: str, user: str, password: str):
        """
        Initialize MySQL Data Collector
        
        Args:
            host: MySQL server host
            port: MySQL server port
            database: Database name
            user: MySQL user
            password: MySQL password
        """
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        
        # Create connection string
        self.connection_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
        self.engine = create_engine(self.connection_string)
        
        logger.info(f"Initialized MySQLDataCollector for {host}:{port}/{database}")
    
    def get_connection(self):
        """Get a direct MySQL connection"""
        return mysql.connector.connect(
            host=self.host,
            port=self.port,
            database=self.database,
            user=self.user,
            password=self.password
        )
    
    def collect_slow_queries(self, min_execution_time: float = 1.0) -> pd.DataFrame:
        """
        Collect slow queries from performance_schema
        
        Args:
            min_execution_time: Minimum execution time in seconds
            
        Returns:
            DataFrame with slow queries
        """
        query = f"""
        SELECT 
            DIGEST_TEXT as query_text,
            DIGEST as query_hash,
            COUNT_STAR as execution_count,
            AVG_TIMER_WAIT / 1000000000000 as avg_execution_time,
            MAX_TIMER_WAIT / 1000000000000 as max_execution_time,
            MIN_TIMER_WAIT / 1000000000000 as min_execution_time,
            SUM_ROWS_EXAMINED as total_rows_examined,
            SUM_ROWS_SENT as total_rows_sent,
            FIRST_SEEN,
            LAST_SEEN
        FROM performance_schema.events_statements_summary_by_digest
        WHERE SCHEMA_NAME = '{self.database}'
          AND AVG_TIMER_WAIT / 1000000000000 >= {min_execution_time}
        ORDER BY avg_execution_time DESC
        LIMIT 1000
        """
        
        try:
            df = pd.read_sql(query, self.engine)
            logger.info(f"Collected {len(df)} slow queries")
            return df
        except Exception as e:
            logger.error(f"Error collecting slow queries: {e}")
            return pd.DataFrame()
    
    def get_query_explain(self, query: str) -> Dict:
        """
        Get EXPLAIN plan for a query
        
        Args:
            query: SQL query to explain
            
        Returns:
            Dictionary with EXPLAIN results
        """
        try:
            # Clean the query
            query = query.strip()
            if not query.upper().startswith('SELECT'):
                return {}
            
            explain_query = f"EXPLAIN {query}"
            df = pd.read_sql(explain_query, self.engine)
            
            # Convert to dictionary
            explain_dict = {
                'id': df['id'].tolist() if 'id' in df.columns else [],
                'select_type': df['select_type'].tolist() if 'select_type' in df.columns else [],
                'table': df['table'].tolist() if 'table' in df.columns else [],
                'type': df['type'].tolist() if 'type' in df.columns else [],
                'possible_keys': df['possible_keys'].tolist() if 'possible_keys' in df.columns else [],
                'key': df['key'].tolist() if 'key' in df.columns else [],
                'key_len': df['key_len'].tolist() if 'key_len' in df.columns else [],
                'ref': df['ref'].tolist() if 'ref' in df.columns else [],
                'rows': df['rows'].tolist() if 'rows' in df.columns else [],
                'Extra': df['Extra'].tolist() if 'Extra' in df.columns else []
            }
            
            return explain_dict
        except Exception as e:
            logger.error(f"Error getting EXPLAIN for query: {e}")
            return {}
    
    def collect_server_status(self) -> Dict[str, any]:
        """
        Collect MySQL server status variables
        
        Returns:
            Dictionary with server status
        """
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("SHOW GLOBAL STATUS"))
                status = {row[0]: row[1] for row in result}
            
            logger.info(f"Collected {len(status)} server status variables")
            return status
        except Exception as e:
            logger.error(f"Error collecting server status: {e}")
            return {}
    
    def collect_server_variables(self) -> Dict[str, any]:
        """
        Collect MySQL server variables
        
        Returns:
            Dictionary with server variables
        """
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("SHOW VARIABLES"))
                variables = {row[0]: row[1] for row in result}
            
            logger.info(f"Collected {len(variables)} server variables")
            return variables
        except Exception as e:
            logger.error(f"Error collecting server variables: {e}")
            return {}
    
    def collect_table_statistics(self) -> pd.DataFrame:
        """
        Collect statistics about tables in the database
        
        Returns:
            DataFrame with table statistics
        """
        query = f"""
        SELECT 
            TABLE_NAME,
            ENGINE,
            TABLE_ROWS,
            AVG_ROW_LENGTH,
            DATA_LENGTH,
            INDEX_LENGTH,
            DATA_FREE,
            AUTO_INCREMENT,
            CREATE_TIME,
            UPDATE_TIME
        FROM information_schema.TABLES
        WHERE TABLE_SCHEMA = '{self.database}'
        """
        
        try:
            df = pd.read_sql(query, self.engine)
            logger.info(f"Collected statistics for {len(df)} tables")
            return df
        except Exception as e:
            logger.error(f"Error collecting table statistics: {e}")
            return pd.DataFrame()
    
    def collect_index_statistics(self) -> pd.DataFrame:
        """
        Collect statistics about indexes
        
        Returns:
            DataFrame with index statistics
        """
        query = f"""
        SELECT 
            TABLE_NAME,
            INDEX_NAME,
            NON_UNIQUE,
            SEQ_IN_INDEX,
            COLUMN_NAME,
            CARDINALITY,
            INDEX_TYPE
        FROM information_schema.STATISTICS
        WHERE TABLE_SCHEMA = '{self.database}'
        ORDER BY TABLE_NAME, INDEX_NAME, SEQ_IN_INDEX
        """
        
        try:
            df = pd.read_sql(query, self.engine)
            logger.info(f"Collected {len(df)} index statistics")
            return df
        except Exception as e:
            logger.error(f"Error collecting index statistics: {e}")
            return pd.DataFrame()
    
    def save_query_performance(self, query_text: str, execution_time: float, 
                               rows_examined: int, rows_sent: int) -> bool:
        """
        Save query performance data to the database
        
        Args:
            query_text: SQL query text
            execution_time: Execution time in seconds
            rows_examined: Number of rows examined
            rows_sent: Number of rows sent
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create query hash
            query_hash = hashlib.md5(query_text.encode()).hexdigest()
            
            # Determine query type
            query_type = self._get_query_type(query_text)
            
            # Extract tables used
            tables_used = self._extract_tables(query_text)
            
            # Check if using index (simplified - would need EXPLAIN for accuracy)
            using_index = 'WHERE' in query_text.upper()
            
            insert_query = text("""
                INSERT INTO query_performance 
                (query_hash, query_text, execution_time, rows_examined, rows_sent, 
                 query_type, tables_used, using_index)
                VALUES 
                (:query_hash, :query_text, :execution_time, :rows_examined, :rows_sent,
                 :query_type, :tables_used, :using_index)
            """)
            
            with self.engine.connect() as conn:
                conn.execute(insert_query, {
                    'query_hash': query_hash,
                    'query_text': query_text[:5000],  # Truncate if too long
                    'execution_time': execution_time,
                    'rows_examined': rows_examined,
                    'rows_sent': rows_sent,
                    'query_type': query_type,
                    'tables_used': ','.join(tables_used),
                    'using_index': using_index
                })
                conn.commit()
            
            return True
        except Exception as e:
            logger.error(f"Error saving query performance: {e}")
            return False
    
    def _get_query_type(self, query: str) -> str:
        """Extract query type (SELECT, INSERT, UPDATE, DELETE)"""
        query_upper = query.strip().upper()
        if query_upper.startswith('SELECT'):
            return 'SELECT'
        elif query_upper.startswith('INSERT'):
            return 'INSERT'
        elif query_upper.startswith('UPDATE'):
            return 'UPDATE'
        elif query_upper.startswith('DELETE'):
            return 'DELETE'
        else:
            return 'OTHER'
    
    def _extract_tables(self, query: str) -> List[str]:
        """Extract table names from query (simplified regex-based)"""
        # This is a simplified extraction - for production, use a SQL parser
        tables = []
        
        # Extract FROM clause tables
        from_pattern = r'FROM\s+([a-zA-Z0-9_]+)'
        tables.extend(re.findall(from_pattern, query, re.IGNORECASE))
        
        # Extract JOIN clause tables
        join_pattern = r'JOIN\s+([a-zA-Z0-9_]+)'
        tables.extend(re.findall(join_pattern, query, re.IGNORECASE))
        
        return list(set(tables))  # Remove duplicates
    
    def close(self):
        """Close database connection"""
        self.engine.dispose()
        logger.info("Closed database connection")


if __name__ == "__main__":
    # Example usage
    from configs.config import config
    
    collector = MySQLDataCollector(
        host=config.MYSQL_HOST,
        port=config.MYSQL_PORT,
        database=config.MYSQL_DATABASE,
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD
    )
    
    # Collect slow queries
    slow_queries = collector.collect_slow_queries()
    print(f"Found {len(slow_queries)} slow queries")
    
    # Collect table statistics
    table_stats = collector.collect_table_statistics()
    print(f"Found {len(table_stats)} tables")
    
    collector.close()
