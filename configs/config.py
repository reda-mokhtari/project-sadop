"""
Configuration Module for SADOP
Loads environment variables and provides configuration management
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Main configuration class for SADOP"""
    
    # Project Paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    DATA_RAW_DIR = DATA_DIR / "raw"
    DATA_PROCESSED_DIR = DATA_DIR / "processed"
    MODEL_DIR = BASE_DIR / "models"
    LOG_DIR = BASE_DIR / "logs"
    
    # Ensure directories exist
    for directory in [DATA_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR, MODEL_DIR, LOG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    
    # MySQL Configuration - Production
    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "sadop_db")
    MYSQL_USER = os.getenv("MYSQL_USER", "sadop_user")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "sadop_password")
    
    @property
    def mysql_connection_string(self) -> str:
        """Returns MySQL connection string"""
        return f"mysql+pymysql://{self.MYSQL_USER}:{self.MYSQL_PASSWORD}@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"
    
    # MySQL Configuration - Sandbox
    MYSQL_SANDBOX_HOST = os.getenv("MYSQL_SANDBOX_HOST", "localhost")
    MYSQL_SANDBOX_PORT = int(os.getenv("MYSQL_SANDBOX_PORT", "3307"))
    MYSQL_SANDBOX_DATABASE = os.getenv("MYSQL_SANDBOX_DATABASE", "sadop_sandbox_db")
    MYSQL_SANDBOX_USER = os.getenv("MYSQL_SANDBOX_USER", "sadop_sandbox_user")
    MYSQL_SANDBOX_PASSWORD = os.getenv("MYSQL_SANDBOX_PASSWORD", "sadop_sandbox_password")
    
    @property
    def mysql_sandbox_connection_string(self) -> str:
        """Returns MySQL sandbox connection string"""
        return f"mysql+pymysql://{self.MYSQL_SANDBOX_USER}:{self.MYSQL_SANDBOX_PASSWORD}@{self.MYSQL_SANDBOX_HOST}:{self.MYSQL_SANDBOX_PORT}/{self.MYSQL_SANDBOX_DATABASE}"
    
    # Application Settings
    APP_ENV = os.getenv("APP_ENV", "development")
    APP_DEBUG = os.getenv("APP_DEBUG", "True").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # API Settings
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    API_WORKERS = int(os.getenv("API_WORKERS", "4"))
    
    # LLM Settings
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")
    OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
    
    LOCAL_LLM_BASE_URL = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434")
    LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "llama2")
    
    # LangChain Settings
    LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
    LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "sadop-project")
    
    # ChromaDB Settings
    CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/chroma")
    CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "sadop_knowledge")
    
    # Machine Learning Settings
    ML_MODEL_PATH = Path(os.getenv("ML_MODEL_PATH", "./models/"))
    ML_RANDOM_STATE = int(os.getenv("ML_RANDOM_STATE", "42"))
    ML_TEST_SIZE = float(os.getenv("ML_TEST_SIZE", "0.2"))
    ML_CV_FOLDS = int(os.getenv("ML_CV_FOLDS", "5"))
    
    # Reinforcement Learning Settings
    RL_ALGORITHM = os.getenv("RL_ALGORITHM", "DQN")
    RL_TRAINING_EPISODES = int(os.getenv("RL_TRAINING_EPISODES", "1000"))
    RL_LEARNING_RATE = float(os.getenv("RL_LEARNING_RATE", "0.0003"))
    RL_GAMMA = float(os.getenv("RL_GAMMA", "0.99"))
    RL_EXPLORATION_RATE = float(os.getenv("RL_EXPLORATION_RATE", "1.0"))
    RL_EXPLORATION_DECAY = float(os.getenv("RL_EXPLORATION_DECAY", "0.995"))
    RL_EXPLORATION_MIN = float(os.getenv("RL_EXPLORATION_MIN", "0.01"))
    RL_REPLAY_BUFFER_SIZE = int(os.getenv("RL_REPLAY_BUFFER_SIZE", "10000"))
    RL_BATCH_SIZE = int(os.getenv("RL_BATCH_SIZE", "64"))
    RL_TARGET_UPDATE_FREQ = int(os.getenv("RL_TARGET_UPDATE_FREQ", "10"))
    
    # Feature Engineering Settings
    SLOW_QUERY_THRESHOLD = float(os.getenv("SLOW_QUERY_THRESHOLD", "1.0"))
    MAX_QUERY_LENGTH = int(os.getenv("MAX_QUERY_LENGTH", "5000"))
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "128"))
    
    # Performance Thresholds
    WARNING_QUERY_TIME = float(os.getenv("WARNING_QUERY_TIME", "2.0"))
    CRITICAL_QUERY_TIME = float(os.getenv("CRITICAL_QUERY_TIME", "5.0"))
    MAX_INDEX_PER_TABLE = int(os.getenv("MAX_INDEX_PER_TABLE", "5"))
    MIN_INDEX_USAGE_RATIO = float(os.getenv("MIN_INDEX_USAGE_RATIO", "0.1"))
    
    # Data Generation Settings
    NUM_CUSTOMERS = int(os.getenv("NUM_CUSTOMERS", "10000"))
    NUM_ORDERS = int(os.getenv("NUM_ORDERS", "50000"))
    NUM_PRODUCTS = int(os.getenv("NUM_PRODUCTS", "1000"))
    NUM_REVIEWS = int(os.getenv("NUM_REVIEWS", "20000"))


# Global configuration instance
config = Config()


if __name__ == "__main__":
    # Test configuration
    print("SADOP Configuration:")
    print(f"MySQL Connection: {config.mysql_connection_string}")
    print(f"ML Model Path: {config.ML_MODEL_PATH}")
    print(f"RL Algorithm: {config.RL_ALGORITHM}")
    print(f"Environment: {config.APP_ENV}")
