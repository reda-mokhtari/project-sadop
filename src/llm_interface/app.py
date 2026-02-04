"""
FastAPI Application for SADOP
Provides REST API for the database administration system
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import logging
from pathlib import Path

from src.data_collection.mysql_collector import MySQLDataCollector
from src.data_collection.feature_engineering import QueryFeatureExtractor
from src.ml_diagnostic.predictor import SlowQueryPredictor
from src.llm_interface.assistant import DatabaseAdminAssistant
from configs.config import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="SADOP API",
    description="Autonomous Database Diagnosis and Optimization System",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
mysql_collector = None
ml_predictor = None
admin_assistant = None


# Pydantic models
class QueryAnalysisRequest(BaseModel):
    query: str
    include_explain: bool = True


class QueryAnalysisResponse(BaseModel):
    query: str
    predicted_slow: bool
    predicted_probability: float
    execution_time_estimate: Optional[float] = None
    explain_plan: Optional[Dict] = None
    recommendations: List[str]


class NaturalLanguageRequest(BaseModel):
    query: str


class NaturalLanguageResponse(BaseModel):
    response: str
    sql_query: Optional[str] = None


class DatabaseStatsResponse(BaseModel):
    total_tables: int
    total_rows: int
    total_data_size_mb: float
    total_index_size_mb: float
    largest_tables: List[Dict]


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup"""
    global mysql_collector, ml_predictor, admin_assistant
    
    logger.info("Starting SADOP API...")
    
    # Initialize MySQL collector
    mysql_collector = MySQLDataCollector(
        host=config.MYSQL_HOST,
        port=config.MYSQL_PORT,
        database=config.MYSQL_DATABASE,
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD
    )
    
    # Initialize ML predictor
    ml_predictor = SlowQueryPredictor(model_type='xgboost')
    
    # Try to load trained model
    model_path = config.ML_MODEL_PATH / "slow_query_predictor.joblib"
    if model_path.exists():
        try:
            ml_predictor.load_model(model_path)
            logger.info("Loaded trained ML model")
        except Exception as e:
            logger.warning(f"Could not load ML model: {e}")
    
    # Initialize admin assistant
    try:
        admin_assistant = DatabaseAdminAssistant(
            mysql_collector=mysql_collector,
            ml_predictor=ml_predictor,
            openai_api_key=config.OPENAI_API_KEY if config.OPENAI_API_KEY else None,
            use_local_llm=not bool(config.OPENAI_API_KEY)
        )
        logger.info("Initialized admin assistant")
    except Exception as e:
        logger.error(f"Could not initialize admin assistant: {e}")
        admin_assistant = None
    
    logger.info("SADOP API startup complete")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    global mysql_collector
    
    logger.info("Shutting down SADOP API...")
    
    if mysql_collector:
        mysql_collector.close()
    
    logger.info("SADOP API shutdown complete")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "SADOP - Autonomous Database Diagnosis and Optimization System",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "mysql_connected": mysql_collector is not None,
        "ml_model_loaded": ml_predictor is not None and ml_predictor.model is not None,
        "llm_available": admin_assistant is not None
    }


@app.post("/analyze-query", response_model=QueryAnalysisResponse)
async def analyze_query(request: QueryAnalysisRequest):
    """Analyze a SQL query for performance"""
    try:
        # Extract features
        extractor = QueryFeatureExtractor()
        features_dict = extractor.extract_query_features(request.query)
        
        # Get EXPLAIN plan if requested
        explain_plan = None
        if request.include_explain:
            explain_plan = mysql_collector.get_query_explain(request.query)
            explain_features = extractor.extract_explain_features(explain_plan)
            features_dict.update(explain_features)
        
        # Prepare features for prediction
        import pandas as pd
        features_df = pd.DataFrame([features_dict])
        
        # Make prediction
        if ml_predictor and ml_predictor.model:
            predictions, probabilities = ml_predictor.predict(features_df)
            predicted_slow = bool(predictions[0])
            predicted_probability = float(probabilities[0])
        else:
            # Fallback: simple heuristic
            predicted_slow = features_dict.get('complexity_score', 0) > 10
            predicted_probability = 0.5
        
        # Generate recommendations
        recommendations = []
        
        if features_dict.get('uses_wildcard', 0):
            recommendations.append("Avoid using SELECT * - specify only needed columns")
        
        if features_dict.get('num_join', 0) > 3:
            recommendations.append("Query has many JOINs - consider if all are necessary")
        
        if explain_plan and 'ALL' in str(explain_plan.get('type', [])):
            recommendations.append("Full table scan detected - consider adding an index")
        
        if not recommendations:
            recommendations.append("Query looks good! No major issues detected.")
        
        return QueryAnalysisResponse(
            query=request.query,
            predicted_slow=predicted_slow,
            predicted_probability=predicted_probability,
            explain_plan=explain_plan,
            recommendations=recommendations
        )
    
    except Exception as e:
        logger.error(f"Error analyzing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/slow-queries")
async def get_slow_queries(limit: int = 10):
    """Get current slow queries"""
    try:
        slow_queries = mysql_collector.collect_slow_queries(min_execution_time=1.0)
        
        if slow_queries.empty:
            return {"queries": [], "count": 0}
        
        # Convert to list of dicts
        queries_list = slow_queries.head(limit).to_dict('records')
        
        return {
            "queries": queries_list,
            "count": len(slow_queries)
        }
    
    except Exception as e:
        logger.error(f"Error getting slow queries: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/database-stats", response_model=DatabaseStatsResponse)
async def get_database_stats():
    """Get database statistics"""
    try:
        table_stats = mysql_collector.collect_table_statistics()
        
        if table_stats.empty:
            return DatabaseStatsResponse(
                total_tables=0,
                total_rows=0,
                total_data_size_mb=0,
                total_index_size_mb=0,
                largest_tables=[]
            )
        
        # Calculate totals
        total_tables = len(table_stats)
        total_rows = int(table_stats['TABLE_ROWS'].sum())
        total_data_size_mb = float(table_stats['DATA_LENGTH'].sum() / 1024 / 1024)
        total_index_size_mb = float(table_stats['INDEX_LENGTH'].sum() / 1024 / 1024)
        
        # Get largest tables
        top_tables = table_stats.nlargest(5, 'TABLE_ROWS')
        largest_tables = []
        for _, row in top_tables.iterrows():
            largest_tables.append({
                "table_name": row['TABLE_NAME'],
                "rows": int(row['TABLE_ROWS']),
                "data_size_mb": float(row['DATA_LENGTH'] / 1024 / 1024),
                "index_size_mb": float(row['INDEX_LENGTH'] / 1024 / 1024)
            })
        
        return DatabaseStatsResponse(
            total_tables=total_tables,
            total_rows=total_rows,
            total_data_size_mb=total_data_size_mb,
            total_index_size_mb=total_index_size_mb,
            largest_tables=largest_tables
        )
    
    except Exception as e:
        logger.error(f"Error getting database stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=NaturalLanguageResponse)
async def chat_with_assistant(request: NaturalLanguageRequest):
    """Chat with the database admin assistant"""
    if admin_assistant is None:
        raise HTTPException(
            status_code=503,
            detail="LLM assistant not available. Please configure OpenAI API key or local LLM."
        )
    
    try:
        # Process query with assistant
        response = admin_assistant.query(request.query)
        
        # Check if it's a SQL translation request
        sql_query = None
        if any(keyword in request.query.lower() for keyword in ['find', 'show', 'get', 'list', 'select']):
            try:
                sql_query = admin_assistant.translate_nl_to_sql(request.query)
            except:
                pass
        
        return NaturalLanguageResponse(
            response=response,
            sql_query=sql_query
        )
    
    except Exception as e:
        logger.error(f"Error in chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/index-recommendations")
async def get_index_recommendations():
    """Get AI-powered index recommendations"""
    try:
        # This would use the RL agent to generate recommendations
        # For now, return placeholder data
        recommendations = [
            {
                "table": "customers",
                "columns": ["city"],
                "reason": "Frequently used in WHERE clauses",
                "predicted_improvement": 0.25
            },
            {
                "table": "orders",
                "columns": ["status"],
                "reason": "Used in filtering queries",
                "predicted_improvement": 0.15
            },
            {
                "table": "orders",
                "columns": ["customer_id"],
                "reason": "Foreign key with many joins",
                "predicted_improvement": 0.30
            }
        ]
        
        return {
            "recommendations": recommendations,
            "count": len(recommendations)
        }
    
    except Exception as e:
        logger.error(f"Error getting index recommendations: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=True
    )
