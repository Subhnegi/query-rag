from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from src.model_provider import get_structured_chat_model

class QueryClassification(BaseModel):
    query_type: Literal["analytics", "semantic", "general"]
    confidence: float
    reasoning: str

class QueryRouter:
    def __init__(self, model: str = None):
        self.model = model
        self.llm = None

    def _get_llm(self):
        if self.llm is None:
            self.llm = get_structured_chat_model(QueryClassification, model=self.model)
        return self.llm

    def _classify_with_rules(self, question: str) -> str | None:
        question_lower = question.lower()

        analytics_terms = {
            "average",
            "avg",
            "count",
            "country",
            "filter",
            "greater than",
            "how many",
            "less than",
            "segment",
            "sum",
            "total",
            "turnover",
        }
        semantic_terms = {
            "how do i play",
            "mechanic",
            "payout",
            "rule",
            "side bet",
            "wild symbol",
        }

        if any(term in question_lower for term in analytics_terms):
            return "analytics"
        if any(term in question_lower for term in semantic_terms):
            return "semantic"

        return None
        
    async def classify_query(self, question: str) -> str:
        """Classify query as analytics, semantic, or general."""
        rule_based_type = self._classify_with_rules(question)
        if rule_based_type:
            print(f"Query: {question}")
            print(f"Rule-based classification: {rule_based_type}")
            return rule_based_type
        
        classification_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query classifier for a gaming analytics platform.
            
            Classify queries into three categories:
            
            1. "analytics" - Queries about data, metrics, aggregations, or SQL-style questions
               Examples:
               - "What is the total turnover by country?"
               - "Show me products launched in 2023"
               - "Average revenue by segment"
               - "How many products are in Belgium?"
               - Questions with filters, grouping, counting, summing, etc.
            
            2. "semantic" - Queries about game rules, gameplay, features, or documentation
               Examples:
               - "How do I play Lucky 7 Slots?"
               - "What are the payout rules?"
               - "Explain the wild symbol"
               - "What side bets are available in Roulette?"
               - Questions about game mechanics or rules
            
            3. "general" - General questions not specific to data or game rules
               Examples:
               - "What makes a good game?"
               - "How do you design casino games?"
               - "What is the gaming industry like?"
               - Philosophical or open-ended questions
            
            Analyze the query and provide:
            - query_type: The classification
            - confidence: How confident you are (0.0 to 1.0)
            - reasoning: Brief explanation of your classification"""),
            ("human", "Classify this query: {question}")
        ])
        
        try:
            result = await self._get_llm().ainvoke(
                classification_prompt.format(question=question)
            )
        except Exception as e:
            print(f"LLM classification failed: {e}")
            return "general"
        
        # Log classification for debugging
        print(f"Query: {question}")
        print(f"Classification: {result.query_type} (confidence: {result.confidence})")
        print(f"Reasoning: {result.reasoning}")
        
        return result.query_type
