from typing import TypedDict, Dict, Any
import ast
import json
import sqlite3

from langchain_community.utilities import SQLDatabase
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START

from src.model_provider import get_chat_model

class QueryState(TypedDict):
    """State for the SQL query workflow."""
    question: str
    query: str
    result: str
    answer: str
    error: str
    used_rule_based_query: bool

class SQLQueryAgent:
    def __init__(self, db_path: str = "db/products.db", model: str = None):
        """Initialize the SQL Query Agent."""
        self.db_path = db_path
        self.db = SQLDatabase.from_uri(f"sqlite:///{db_path}")
        self.model = model
        self.llm = None
        self.setup_tools()
        self.setup_workflow()

    def _get_llm(self):
        if self.llm is None:
            self.llm = get_chat_model(model=self.model, temperature=1)
        return self.llm
    
    def setup_tools(self):
        """Set up SQL database tools."""
        pass
    
    def setup_workflow(self):
        """Set up the LangGraph workflow."""
        # Create workflow
        workflow = StateGraph(QueryState)
        
        # Add nodes
        workflow.add_node("analyze_question", self.analyze_question)
        workflow.add_node("generate_query", self.generate_query)
        workflow.add_node("execute_query", self.execute_query)
        workflow.add_node("generate_answer", self.generate_answer)
        
        # Add edges
        workflow.add_edge(START, "analyze_question")
        workflow.add_edge("analyze_question", "generate_query")
        workflow.add_edge("generate_query", "execute_query")
        workflow.add_edge("execute_query", "generate_answer")
        
        # Compile workflow
        self.app = workflow.compile()
    
    def analyze_question(self, state: QueryState) -> QueryState:
        """Analyze the question to understand what data is needed."""
        # The generated analysis is not consumed by later workflow steps.
        # Keep this node cheap so analytics queries do not spend LLM quota here.
        return state

    def _rule_based_query(self, question: str) -> str | None:
        question_lower = question.lower()

        if "total" in question_lower and "turnover" in question_lower and "country" in question_lower:
            return (
                "SELECT country, ROUND(SUM(turnover), 2) AS total_turnover "
                "FROM products GROUP BY country ORDER BY total_turnover DESC"
            )

        if "average" in question_lower and "turnover" in question_lower and "segment" in question_lower:
            return (
                "SELECT segment, ROUND(AVG(turnover), 2) AS average_turnover "
                "FROM products GROUP BY segment ORDER BY average_turnover DESC"
            )

        if "how many" in question_lower or "count" in question_lower:
            if "country" in question_lower:
                return "SELECT country, COUNT(*) AS product_count FROM products GROUP BY country ORDER BY product_count DESC"
            if "segment" in question_lower:
                return "SELECT segment, COUNT(*) AS product_count FROM products GROUP BY segment ORDER BY product_count DESC"
            return "SELECT COUNT(*) AS product_count FROM products"

        return None

    def _fallback_answer(self, state: QueryState) -> str:
        if state.get("error"):
            return f"I encountered an error while processing your query: {state['error']}"

        try:
            rows = ast.literal_eval(state.get("result", ""))
        except Exception:
            rows = state.get("result", "")

        if isinstance(rows, list) and rows:
            lines = [f"SQL used: `{state['query']}`", "", "Results:"]
            for row in rows:
                lines.append(f"- {row}")
            return "\n".join(lines)

        return f"SQL used: `{state['query']}`\n\nResults: {state.get('result', 'No rows returned.')}"

    def _invoke_llm(self, prompt_value):
        try:
            return self._get_llm().invoke(prompt_value)
        except Exception as e:
            print(f"LLM call failed in SQL agent: {e}")
            return None

    def _clean_query(self, query: str) -> str:
        query = query.strip()
        if query.startswith("```sql"):
            query = query[6:]
        if query.startswith("```"):
            query = query[3:]
        if query.endswith("```"):
            query = query[:-3]
        return query.strip()

    def _legacy_analyze_question(self, state: QueryState) -> QueryState:
        """Analyze the question to understand what data is needed."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a SQL expert analyzing questions about a products database.
            The database has a 'products' table with columns:
            - id (INTEGER): Product ID
            - name (TEXT): Product name It is a unique identifier for each product. Product is nothing but a game playable in a casino. name can called as a product, game or name
            - description (TEXT): Product description
            - turnover (REAL): Product turnover/revenue
            - launch_date (DATE): Product launch date
            - country (TEXT): Country where product is available
            - segment (TEXT): Market segment (Low, Medium, High)
            
            Analyze the user's question and identify:
            1. What data they're looking for
            2. Any filters needed (country, date range, segment, etc.)
            3. Any aggregations needed (sum, average, count, group by)
            4. Any sorting or limiting needed
            """),
            ("human", "{question}")
        ])
        
        self._invoke_llm(prompt.format(question=state["question"]))
        return state
    
    def generate_query(self, state: QueryState) -> QueryState:
        """Generate SQL query from the question."""
        rule_based_query = self._rule_based_query(state["question"])
        if rule_based_query:
            state["query"] = rule_based_query
            state["used_rule_based_query"] = True
            return state

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a SQL expert. Generate a SQLite query for the products table.
            
            Table schema:
            CREATE TABLE products (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                turnover REAL,
                launch_date DATE,
                country TEXT,
                segment TEXT
            )
            
            Important notes:
            - Use DATE() function for date comparisons
            - Use datetime('now') for current date
            - For date ranges, use: date >= date('now', '-7 days')
            - Always use proper SQL syntax for SQLite
            - Include appropriate GROUP BY, ORDER BY, and LIMIT clauses
            - Return ONLY the SQL query, no explanations
            """),
            ("human", "Generate a SQL query for: {question}")
        ])
        
        response = self._invoke_llm(prompt.format(question=state["question"]))
        if response is None:
            state["query"] = "SELECT * FROM products LIMIT 10"
            state["used_rule_based_query"] = True
            return state

        query = self._clean_query(response.content)
        
        state["query"] = query
        state["used_rule_based_query"] = False
        return state
    
    def execute_query(self, state: QueryState) -> QueryState:
        """Execute the SQL query."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(state["query"])
                rows = [dict(row) for row in cursor.fetchall()]

            state["result"] = json.dumps(rows)
            state["error"] = ""
        except Exception as e:
            state["error"] = str(e)
            state["result"] = ""
            
            # Try to fix common errors
            if "no such column" in str(e).lower():
                # Retry with fixed column names
                fixed_query = self.fix_query(state["query"], str(e))
                try:
                    with sqlite3.connect(self.db_path) as conn:
                        conn.row_factory = sqlite3.Row
                        cursor = conn.execute(fixed_query)
                        rows = [dict(row) for row in cursor.fetchall()]

                    state["query"] = fixed_query
                    state["result"] = json.dumps(rows)
                    state["error"] = ""
                except Exception as e2:
                    state["error"] = f"Original error: {e}\nRetry error: {e2}"
        
        return state
    
    def fix_query(self, query: str, error: str) -> str:
        """Attempt to fix common SQL errors."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Fix the SQL query based on the error. 
            Common fixes:
            - Column names are case-sensitive
            - Date comparisons need proper formatting
            - Table name is 'products' (lowercase)
            
            Return ONLY the fixed SQL query."""),
            ("human", "Query: {query}\nError: {error}")
        ])
        
        response = self._invoke_llm(prompt.format(query=query, error=error))
        if response is None:
            return query

        return self._clean_query(response.content)
    
    def generate_answer(self, state: QueryState) -> QueryState:
        """Generate natural language answer from query results."""
        if state.get("error"):
            state["answer"] = f"I encountered an error while processing your query: {state['error']}"
            return state
        if state.get("used_rule_based_query"):
            state["answer"] = self._fallback_answer(state)
            return state
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful assistant that explains SQL query results in natural language.
            Given a question, SQL query, and results, provide a clear, concise answer.
            
            Guidelines:
            - Explain what the data shows
            - Highlight key findings
            - Use proper formatting for numbers and dates
            - If the result is empty, explain that no data matches the criteria
            """),
            ("human", """Question: {question}
            SQL Query: {query}
            Results: {result}
            
            Please provide a natural language answer. Don't make the response too long, be concise and to the point.""")
        ])
        
        response = self._invoke_llm(prompt.format(
            question=state["question"],
            query=state["query"],
            result=state["result"]
        ))
        if response is None:
            state["answer"] = self._fallback_answer(state)
            return state
        
        state["answer"] = response.content
        return state
    
    def process_query(self, question: str) -> Dict[str, Any]:
        """Process a natural language query and return results."""
        initial_state = {
            "question": question,
            "query": "",
            "result": "",
            "answer": "",
            "error": "",
            "used_rule_based_query": False
        }
        
        # Run the workflow
        final_state = self.app.invoke(initial_state)
        
        # Format response
        response = {
            "question": final_state["question"],
            "sql_query": final_state["query"],
            "raw_results": final_state["result"],
            "answer": final_state["answer"]
        }
        
        if final_state.get("error"):
            response["error"] = final_state["error"]
        
        return response

