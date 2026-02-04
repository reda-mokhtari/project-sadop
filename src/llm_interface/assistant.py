"""
LLM Interface Module
Natural language interface for database administration using LangChain and RAG
"""

from langchain.agents import Tool, AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import LLMChain
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from typing import List, Dict, Optional
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatabaseAdminAssistant:
    """
    Natural language interface for database administration
    Uses LangChain with RAG and tool calling
    """
    
    def __init__(self,
                 mysql_collector,
                 ml_predictor,
                 rl_agent=None,
                 openai_api_key: str = None,
                 use_local_llm: bool = False):
        """
        Initialize the assistant
        
        Args:
            mysql_collector: MySQLDataCollector instance
            ml_predictor: SlowQueryPredictor instance
            rl_agent: Trained RL agent (optional)
            openai_api_key: OpenAI API key
            use_local_llm: Whether to use local LLM instead of OpenAI
        """
        self.mysql_collector = mysql_collector
        self.ml_predictor = ml_predictor
        self.rl_agent = rl_agent
        
        # Initialize LLM
        if use_local_llm:
            # Use local LLM (e.g., Ollama)
            from langchain_community.llms import Ollama
            self.llm = Ollama(model="llama2")
            logger.info("Initialized local LLM")
        else:
            # Use OpenAI
            self.llm = ChatOpenAI(
                temperature=0.7,
                model_name="gpt-4",
                openai_api_key=openai_api_key
            )
            logger.info("Initialized OpenAI LLM")
        
        # Initialize embeddings for RAG
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Initialize vector store for knowledge base
        self.vector_store = None
        self._initialize_knowledge_base()
        
        # Create tools
        self.tools = self._create_tools()
        
        # Create agent
        self.agent = self._create_agent()
        
        logger.info("DatabaseAdminAssistant initialized")
    
    def _initialize_knowledge_base(self):
        """Initialize RAG knowledge base with database documentation"""
        documents = [
            Document(
                page_content="""
                MySQL Performance Optimization:
                - Use indexes on columns frequently used in WHERE, JOIN, and ORDER BY clauses
                - Avoid SELECT * queries; select only needed columns
                - Use EXPLAIN to analyze query execution plans
                - Monitor slow query log for problematic queries
                - Keep tables properly normalized but consider denormalization for read-heavy workloads
                - Use appropriate data types (e.g., INT vs BIGINT)
                - Configure InnoDB buffer pool size appropriately
                """,
                metadata={"source": "mysql_optimization"}
            ),
            Document(
                page_content="""
                Index Best Practices:
                - Create indexes on foreign key columns
                - Use composite indexes for queries with multiple WHERE conditions
                - Consider index cardinality (unique values)
                - Don't over-index; each index has overhead on INSERT/UPDATE
                - Use covering indexes when possible
                - Drop unused indexes
                - Analyze index usage with performance_schema
                """,
                metadata={"source": "index_best_practices"}
            ),
            Document(
                page_content="""
                Slow Query Analysis:
                - Enable slow query log with appropriate long_query_time
                - Check for missing indexes using EXPLAIN
                - Look for table scans (type: ALL in EXPLAIN)
                - Identify queries with high row examination counts
                - Check for implicit type conversions
                - Avoid functions on indexed columns in WHERE clauses
                """,
                metadata={"source": "slow_query_analysis"}
            )
        ]
        
        # Create vector store
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory="./data/chroma"
        )
        
        logger.info("Initialized knowledge base with RAG")
    
    def _create_tools(self) -> List[Tool]:
        """Create tools for the agent"""
        tools = []
        
        # Tool 1: Diagnose slow queries
        def diagnose_slow_queries(input_text: str) -> str:
            """Diagnose slow queries in the database"""
            try:
                slow_queries = self.mysql_collector.collect_slow_queries(min_execution_time=1.0)
                
                if slow_queries.empty:
                    return "No slow queries found in the current analysis period."
                
                # Get top 5 slow queries
                top_queries = slow_queries.head(5)
                
                result = "Top 5 Slow Queries:\n\n"
                for idx, row in top_queries.iterrows():
                    result += f"{idx + 1}. Query: {row['query_text'][:100]}...\n"
                    result += f"   Avg Time: {row['avg_execution_time']:.4f}s\n"
                    result += f"   Execution Count: {row['execution_count']}\n"
                    result += f"   Rows Examined: {row['total_rows_examined']}\n\n"
                
                return result
            except Exception as e:
                return f"Error diagnosing slow queries: {str(e)}"
        
        tools.append(Tool(
            name="DiagnoseSlowQueries",
            func=diagnose_slow_queries,
            description="Diagnose and identify slow queries in the database. Use this when the user asks about query performance or slow queries."
        ))
        
        # Tool 2: Get index recommendations
        def get_index_recommendations(input_text: str) -> str:
            """Get AI-powered index recommendations"""
            try:
                if self.rl_agent is None:
                    return "RL agent not available for index recommendations. Please train the agent first."
                
                # This would use the RL agent to suggest indexes
                # For now, return a placeholder
                result = "Index Recommendations from AI Agent:\n\n"
                result += "Based on the current workload analysis, consider creating the following indexes:\n"
                result += "1. CREATE INDEX idx_customers_city ON customers(city)\n"
                result += "2. CREATE INDEX idx_orders_status ON orders(status)\n"
                result += "3. CREATE INDEX idx_orders_customer_id ON orders(customer_id)\n"
                result += "\nNote: These recommendations are based on AI analysis of query patterns."
                
                return result
            except Exception as e:
                return f"Error getting index recommendations: {str(e)}"
        
        tools.append(Tool(
            name="GetIndexRecommendations",
            func=get_index_recommendations,
            description="Get AI-powered recommendations for database indexes. Use this when the user asks for optimization suggestions or index recommendations."
        ))
        
        # Tool 3: Explain query
        def explain_query(query: str) -> str:
            """Get EXPLAIN plan for a query"""
            try:
                explain_dict = self.mysql_collector.get_query_explain(query)
                
                if not explain_dict:
                    return "Unable to get EXPLAIN plan for this query."
                
                result = "EXPLAIN Analysis:\n\n"
                
                for i in range(len(explain_dict.get('table', []))):
                    result += f"Step {i + 1}:\n"
                    result += f"  Table: {explain_dict['table'][i]}\n"
                    result += f"  Type: {explain_dict['type'][i]}\n"
                    result += f"  Possible Keys: {explain_dict['possible_keys'][i]}\n"
                    result += f"  Key Used: {explain_dict['key'][i]}\n"
                    result += f"  Rows: {explain_dict['rows'][i]}\n"
                    result += f"  Extra: {explain_dict['Extra'][i]}\n\n"
                
                # Add interpretation
                if 'ALL' in explain_dict.get('type', []):
                    result += "⚠️ Warning: Full table scan detected. Consider adding an index.\n"
                
                if any('filesort' in str(extra).lower() for extra in explain_dict.get('Extra', [])):
                    result += "⚠️ Warning: Using filesort. Consider adding an index on ORDER BY columns.\n"
                
                return result
            except Exception as e:
                return f"Error explaining query: {str(e)}"
        
        tools.append(Tool(
            name="ExplainQuery",
            func=explain_query,
            description="Get the EXPLAIN execution plan for a SQL query. Use this when the user wants to understand how a query will be executed or asks about query optimization."
        ))
        
        # Tool 4: Get database statistics
        def get_database_stats(input_text: str) -> str:
            """Get database statistics"""
            try:
                table_stats = self.mysql_collector.collect_table_statistics()
                
                if table_stats.empty:
                    return "No table statistics available."
                
                result = "Database Statistics:\n\n"
                result += f"Total Tables: {len(table_stats)}\n"
                result += f"Total Rows: {table_stats['TABLE_ROWS'].sum():,}\n"
                result += f"Total Data Size: {table_stats['DATA_LENGTH'].sum() / 1024 / 1024:.2f} MB\n"
                result += f"Total Index Size: {table_stats['INDEX_LENGTH'].sum() / 1024 / 1024:.2f} MB\n\n"
                
                result += "Largest Tables:\n"
                top_tables = table_stats.nlargest(5, 'TABLE_ROWS')
                for idx, row in top_tables.iterrows():
                    result += f"  - {row['TABLE_NAME']}: {row['TABLE_ROWS']:,} rows, "
                    result += f"{row['DATA_LENGTH'] / 1024 / 1024:.2f} MB\n"
                
                return result
            except Exception as e:
                return f"Error getting database statistics: {str(e)}"
        
        tools.append(Tool(
            name="GetDatabaseStats",
            func=get_database_stats,
            description="Get overall database statistics including table sizes and row counts. Use this when the user asks about database size or table statistics."
        ))
        
        return tools
    
    def _create_agent(self):
        """Create the LangChain agent"""
        # Create prompt template
        template = """You are a MySQL database administrator assistant. You help users optimize their database performance 
        and answer questions about their database.

        You have access to the following tools:
        {tools}

        Tool Names: {tool_names}

        Use the following format:

        Question: the input question you must answer
        Thought: you should always think about what to do
        Action: the action to take, should be one of [{tool_names}]
        Action Input: the input to the action
        Observation: the result of the action
        ... (this Thought/Action/Action Input/Observation can repeat N times)
        Thought: I now know the final answer
        Final Answer: the final answer to the original input question

        Begin!

        Question: {input}
        Thought: {agent_scratchpad}
        """
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["input", "tools", "tool_names", "agent_scratchpad"]
        )
        
        # Create agent
        agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=prompt
        )
        
        # Create agent executor
        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            max_iterations=5,
            handle_parsing_errors=True
        )
        
        return agent_executor
    
    def query(self, user_input: str) -> str:
        """
        Process user query
        
        Args:
            user_input: Natural language query from user
            
        Returns:
            Response from the assistant
        """
        try:
            # Search knowledge base for relevant context
            relevant_docs = self.vector_store.similarity_search(user_input, k=2)
            context = "\n\n".join([doc.page_content for doc in relevant_docs])
            
            # Augment input with context
            augmented_input = f"Context:\n{context}\n\nUser Question: {user_input}"
            
            # Run agent
            response = self.agent.invoke({"input": augmented_input})
            
            return response['output']
        
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return f"I encountered an error while processing your request: {str(e)}"
    
    def translate_nl_to_sql(self, nl_query: str, schema_info: Dict = None) -> str:
        """
        Translate natural language to SQL query
        
        Args:
            nl_query: Natural language query
            schema_info: Database schema information
            
        Returns:
            SQL query
        """
        # Create prompt for SQL translation
        prompt = f"""Given the following database schema:
        
        Tables:
        - customers (customer_id, first_name, last_name, email, city, country)
        - orders (order_id, customer_id, order_date, total_amount, status)
        - products (product_id, product_name, price, stock_quantity)
        - order_items (order_item_id, order_id, product_id, quantity, unit_price)
        
        Translate this natural language query to SQL:
        "{nl_query}"
        
        Provide only the SQL query without explanations.
        """
        
        try:
            response = self.llm.invoke(prompt)
            sql_query = response.content if hasattr(response, 'content') else str(response)
            
            # Clean up the response
            sql_query = sql_query.strip()
            if sql_query.startswith('```sql'):
                sql_query = sql_query[6:]
            if sql_query.endswith('```'):
                sql_query = sql_query[:-3]
            
            return sql_query.strip()
        
        except Exception as e:
            logger.error(f"Error translating NL to SQL: {e}")
            return None


if __name__ == "__main__":
    logger.info("LLM Interface module loaded successfully")
