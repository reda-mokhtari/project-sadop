"""
Reinforcement Learning Environment for Index Optimization
Implements a Gym environment for learning optimal indexing strategies
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mysql.connector
from sqlalchemy import create_engine, text
import time
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IndexOptimizationEnv(gym.Env):
    """
    Custom Gym Environment for Index Optimization
    
    State Space:
        - Current index configuration (binary vector for each table-column pair)
        - Recent query performance metrics (avg execution time of last N queries)
        - Schema characteristics (table sizes, row counts)
    
    Action Space:
        - CREATE INDEX on (table, column(s))
        - DROP INDEX
        - NO-OP (do nothing)
    
    Reward:
        - Improvement in query performance minus cost of action
        - R = Delta_Performance - Action_Cost
    """
    
    metadata = {'render.modes': ['human']}
    
    def __init__(self, 
                 host: str,
                 port: int,
                 database: str,
                 user: str,
                 password: str,
                 workload_queries: List[str],
                 max_indexes_per_table: int = 5,
                 max_total_indexes: int = 20):
        """
        Initialize the environment
        
        Args:
            host: MySQL host
            port: MySQL port
            database: Database name
            user: MySQL user
            password: MySQL password
            workload_queries: List of representative queries for testing
            max_indexes_per_table: Maximum indexes allowed per table
            max_total_indexes: Maximum total indexes in database
        """
        super(IndexOptimizationEnv, self).__init__()
        
        # Database connection
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        
        connection_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
        self.engine = create_engine(connection_string)
        
        # Workload
        self.workload_queries = workload_queries
        self.performance_history = []
        
        # Index constraints
        self.max_indexes_per_table = max_indexes_per_table
        self.max_total_indexes = max_total_indexes
        
        # Get schema information
        self._initialize_schema()
        
        # Define action and observation spaces
        self._define_spaces()
        
        # State tracking
        self.current_indexes = {}
        self.step_count = 0
        self.total_reward = 0
        
        logger.info(f"Initialized IndexOptimizationEnv with {len(self.tables)} tables")
    
    def _initialize_schema(self):
        """Get schema information from database"""
        # Get tables
        with self.engine.connect() as conn:
            result = conn.execute(text("""
                SELECT TABLE_NAME, TABLE_ROWS, DATA_LENGTH, INDEX_LENGTH
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = :database
                AND TABLE_TYPE = 'BASE TABLE'
            """), {'database': self.database})
            
            self.tables = {}
            for row in result:
                table_name = row[0]
                self.tables[table_name] = {
                    'rows': row[1] or 0,
                    'data_length': row[2] or 0,
                    'index_length': row[3] or 0
                }
            
            # Get columns for each table
            self.table_columns = {}
            for table_name in self.tables:
                result = conn.execute(text("""
                    SELECT COLUMN_NAME, DATA_TYPE
                    FROM information_schema.COLUMNS
                    WHERE TABLE_SCHEMA = :database
                    AND TABLE_NAME = :table_name
                """), {'database': self.database, 'table_name': table_name})
                
                self.table_columns[table_name] = [row[0] for row in result]
        
        # Create action mapping (table, column pairs)
        self.action_space_mapping = []
        for table_name in sorted(self.tables.keys()):
            for column in self.table_columns[table_name]:
                # Skip primary keys and already indexed columns
                if column.endswith('_id'):  # Simple heuristic
                    continue
                self.action_space_mapping.append((table_name, column))
        
        logger.info(f"Found {len(self.tables)} tables with {len(self.action_space_mapping)} possible index actions")
    
    def _define_spaces(self):
        """Define action and observation spaces"""
        # Action space: discrete actions for each possible index + DROP + NOOP
        # Action encoding:
        # 0 to N-1: CREATE INDEX on action_space_mapping[action]
        # N: DROP random index
        # N+1: NO-OP
        num_create_actions = len(self.action_space_mapping)
        self.action_space = spaces.Discrete(num_create_actions + 2)
        
        # Observation space:
        # - Binary vector for each possible index (1 = exists, 0 = doesn't exist)
        # - Recent performance metrics (last 10 query avg times)
        # - Table statistics (normalized)
        obs_dim = (
            len(self.action_space_mapping) +  # Index configuration
            10 +  # Recent query times
            len(self.tables) * 3  # Table stats (rows, data_length, index_length per table)
        )
        
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(obs_dim,), dtype=np.float32
        )
        
        logger.info(f"Action space: {self.action_space.n} actions")
        logger.info(f"Observation space: {obs_dim} dimensions")
    
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment
        
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        # Drop all custom indexes (keep only primary keys)
        self._drop_all_custom_indexes()
        
        # Reset state
        self.current_indexes = {}
        self.performance_history = []
        self.step_count = 0
        self.total_reward = 0
        
        # Get initial performance
        initial_performance = self._measure_workload_performance()
        self.performance_history.append(initial_performance)
        
        observation = self._get_observation()
        info = {'initial_performance': initial_performance}
        
        logger.info(f"Environment reset. Initial performance: {initial_performance:.4f}s")
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment
        
        Args:
            action: Action to take
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.step_count += 1
        
        # Decode action
        action_type, action_params = self._decode_action(action)
        
        # Execute action
        action_cost = self._execute_action(action_type, action_params)
        
        # Measure performance change
        new_performance = self._measure_workload_performance()
        old_performance = self.performance_history[-1] if self.performance_history else new_performance
        
        # Calculate reward
        performance_improvement = old_performance - new_performance  # Lower time is better
        reward = performance_improvement - action_cost
        
        self.performance_history.append(new_performance)
        self.total_reward += reward
        
        # Get new observation
        observation = self._get_observation()
        
        # Check if episode should terminate
        terminated = False
        truncated = self.step_count >= 100  # Max steps per episode
        
        # Info
        info = {
            'action_type': action_type,
            'action_params': action_params,
            'action_cost': action_cost,
            'old_performance': old_performance,
            'new_performance': new_performance,
            'performance_improvement': performance_improvement,
            'reward': reward,
            'total_indexes': len(self.current_indexes),
            'step': self.step_count
        }
        
        logger.debug(f"Step {self.step_count}: Action={action_type}, Reward={reward:.4f}, "
                    f"Performance={new_performance:.4f}s")
        
        return observation, reward, terminated, truncated, info
    
    def _decode_action(self, action: int) -> Tuple[str, Dict]:
        """Decode integer action to action type and parameters"""
        num_create_actions = len(self.action_space_mapping)
        
        if action < num_create_actions:
            # CREATE INDEX action
            table, column = self.action_space_mapping[action]
            return 'CREATE', {'table': table, 'column': column}
        elif action == num_create_actions:
            # DROP INDEX action
            if self.current_indexes:
                # Pick a random index to drop
                index_name = list(self.current_indexes.keys())[0]
                return 'DROP', {'index_name': index_name}
            else:
                return 'NOOP', {}
        else:
            # NO-OP action
            return 'NOOP', {}
    
    def _execute_action(self, action_type: str, params: Dict) -> float:
        """
        Execute the action and return its cost
        
        Args:
            action_type: Type of action ('CREATE', 'DROP', 'NOOP')
            params: Action parameters
            
        Returns:
            Cost of the action
        """
        cost = 0.0
        
        try:
            with self.engine.connect() as conn:
                if action_type == 'CREATE':
                    table = params['table']
                    column = params['column']
                    
                    # Check constraints
                    table_index_count = sum(1 for idx in self.current_indexes.values() 
                                          if idx['table'] == table)
                    
                    if (len(self.current_indexes) >= self.max_total_indexes or
                        table_index_count >= self.max_indexes_per_table):
                        logger.debug(f"Index limit reached, skipping CREATE INDEX")
                        return 0.1  # Small penalty for invalid action
                    
                    # Create index
                    index_name = f"idx_{table}_{column}"
                    
                    # Check if index already exists
                    if index_name in self.current_indexes:
                        return 0.05  # Small penalty for duplicate
                    
                    start_time = time.time()
                    query = text(f"CREATE INDEX {index_name} ON {table} ({column})")
                    conn.execute(query)
                    conn.commit()
                    creation_time = time.time() - start_time
                    
                    self.current_indexes[index_name] = {
                        'table': table,
                        'column': column,
                        'creation_time': creation_time
                    }
                    
                    # Cost is proportional to creation time
                    cost = creation_time * 0.1
                    
                    logger.info(f"Created index {index_name} (cost: {cost:.4f})")
                
                elif action_type == 'DROP':
                    index_name = params['index_name']
                    
                    if index_name not in self.current_indexes:
                        return 0.05  # Small penalty for invalid action
                    
                    query = text(f"DROP INDEX {index_name} ON {self.current_indexes[index_name]['table']}")
                    conn.execute(query)
                    conn.commit()
                    
                    del self.current_indexes[index_name]
                    cost = 0.01  # Small cost for dropping
                    
                    logger.info(f"Dropped index {index_name}")
                
                elif action_type == 'NOOP':
                    cost = 0.0
        
        except Exception as e:
            logger.error(f"Error executing action {action_type}: {e}")
            cost = 0.2  # Penalty for failed action
        
        return cost
    
    def _measure_workload_performance(self) -> float:
        """
        Measure average performance of the workload
        
        Returns:
            Average query execution time in seconds
        """
        execution_times = []
        
        for query in self.workload_queries[:10]:  # Use subset for speed
            try:
                with self.engine.connect() as conn:
                    start_time = time.time()
                    conn.execute(text(query))
                    execution_time = time.time() - start_time
                    execution_times.append(execution_time)
            except Exception as e:
                logger.error(f"Error measuring query: {e}")
                execution_times.append(10.0)  # Large penalty for failed queries
        
        avg_time = np.mean(execution_times) if execution_times else 10.0
        return avg_time
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation"""
        obs = []
        
        # Index configuration (binary vector)
        for table, column in self.action_space_mapping:
            index_name = f"idx_{table}_{column}"
            obs.append(1.0 if index_name in self.current_indexes else 0.0)
        
        # Recent performance (last 10 queries, normalized)
        recent_perf = self.performance_history[-10:] if self.performance_history else [0.0] * 10
        if len(recent_perf) < 10:
            recent_perf = [0.0] * (10 - len(recent_perf)) + recent_perf
        
        # Normalize to 0-1 range (assuming max time is 10s)
        recent_perf_norm = [min(p / 10.0, 1.0) for p in recent_perf]
        obs.extend(recent_perf_norm)
        
        # Table statistics (normalized)
        for table_name in sorted(self.tables.keys()):
            stats = self.tables[table_name]
            obs.extend([
                min(stats['rows'] / 1000000.0, 1.0),  # Normalize by 1M rows
                min(stats['data_length'] / 1e9, 1.0),  # Normalize by 1GB
                min(stats['index_length'] / 1e8, 1.0)  # Normalize by 100MB
            ])
        
        return np.array(obs, dtype=np.float32)
    
    def _drop_all_custom_indexes(self):
        """Drop all custom indexes (keep only primary keys)"""
        try:
            with self.engine.connect() as conn:
                # Get all indexes
                result = conn.execute(text("""
                    SELECT DISTINCT TABLE_NAME, INDEX_NAME
                    FROM information_schema.STATISTICS
                    WHERE TABLE_SCHEMA = :database
                    AND INDEX_NAME != 'PRIMARY'
                    AND INDEX_NAME LIKE 'idx_%'
                """), {'database': self.database})
                
                for row in result:
                    table_name, index_name = row
                    try:
                        conn.execute(text(f"DROP INDEX {index_name} ON {table_name}"))
                        logger.debug(f"Dropped index {index_name} from {table_name}")
                    except:
                        pass
                
                conn.commit()
        except Exception as e:
            logger.error(f"Error dropping custom indexes: {e}")
    
    def render(self, mode='human'):
        """Render the environment state"""
        if mode == 'human':
            print(f"\n=== Step {self.step_count} ===")
            print(f"Total Indexes: {len(self.current_indexes)}")
            print(f"Current Performance: {self.performance_history[-1]:.4f}s" if self.performance_history else "N/A")
            print(f"Total Reward: {self.total_reward:.4f}")
            print("Active Indexes:")
            for idx_name, idx_info in self.current_indexes.items():
                print(f"  - {idx_name}: {idx_info['table']}.{idx_info['column']}")
    
    def close(self):
        """Clean up environment"""
        self._drop_all_custom_indexes()
        self.engine.dispose()
        logger.info("Environment closed")


if __name__ == "__main__":
    # Example usage
    logger.info("IndexOptimizationEnv module loaded successfully")
