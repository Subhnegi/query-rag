import os
import uuid
import re
from typing import List, TypedDict, Dict, Any
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langgraph.graph import START, StateGraph
from typing_extensions import TypedDict

from src.model_provider import get_chat_model, get_chat_model_candidates, get_embeddings

class RAGService:
    def __init__(self):
        self.available = False
        self.init_error = None
        self.initialized = False

        self.llm = None
        
        # Initialize Chroma with persistent storage
        self.persist_directory = "./chroma_db"
        self.collection_name = "fdj-rag-analytics"

    def _get_llm(self):
        if self.llm is None:
            self.llm = get_chat_model(temperature=1)
        return self.llm

    def _initialize(self):
        if self.initialized:
            return

        try:
            # Gemini embeddings are required for Chroma-backed RAG.
            self.embeddings = get_embeddings()

            # Create or load the vector store
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )

            # Initialize data if needed
            self._ensure_data_loaded()

            # Create RAG app
            self.rag_app = self._create_rag_app()
            self.available = True
        except Exception as e:
            self.init_error = str(e)
            print(f"RAG service disabled: {self.init_error}")
        finally:
            self.initialized = True
    
    def _ensure_data_loaded(self):
        """Ensure data is loaded into vector store."""
        try:
            test_results = self.vector_store.similarity_search("test", k=1)
            if not test_results:
                print("RAG collection is empty. Ingesting data...")
                self._ingest_markdown_files('data/rag')
        except:
            print("RAG collection doesn't exist. Ingesting data...")
            self._ingest_markdown_files('data/rag')
    
    def _chunk_markdown(self, path):
        """Chunk markdown files by '---' separator."""
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        chunks = content.split('---\n')
        docs = []
        
        for chunk in chunks:
            lines = chunk.strip().split('\n')
            if not lines or not lines[0].startswith('# '):
                continue
            
            title = lines[0].replace('# ', '').strip()
            text = '\n'.join(lines[1:]).strip()
            
            doc = Document(
                page_content=text,
                metadata={
                    "title": title,
                    "source": path,
                    "chunk_id": f"{title.lower().replace(' ', '_')}_{uuid.uuid4()}"
                }
            )
            docs.append(doc)
        
        return docs

    def _load_local_documents(self, directory: str = "data/rag") -> List[Document]:
        """Load markdown rule chunks without embeddings for free-tier fallback."""
        documents = []
        if not os.path.exists(directory):
            return documents

        for filename in os.listdir(directory):
            if filename.endswith(".md"):
                documents.extend(self._chunk_markdown(os.path.join(directory, filename)))

        return documents

    def _tokens(self, text: str) -> set[str]:
        return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2}

    def _local_search(self, question: str, k: int = 3) -> List[Document]:
        question_tokens = self._tokens(question)
        scored_docs = []

        for doc in self._load_local_documents():
            title = doc.metadata.get("title", "")
            title_tokens = self._tokens(title)
            content_tokens = self._tokens(doc.page_content)
            score = len(question_tokens & title_tokens) * 3 + len(question_tokens & content_tokens)
            if title.lower() in question.lower():
                score += 10
            if score:
                scored_docs.append((score, doc))

        scored_docs.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored_docs[:k]]

    def _format_local_answer(self, question: str, docs: List[Document], persona: str) -> str:
        if not docs:
            return (
                "I couldn't find matching game rules in the local documentation. "
                "Try asking about a listed game such as Lucky 7 Slots, Roulette Pro, or Mega Fortune Wheel."
            )

        primary_doc = docs[0]
        title = primary_doc.metadata.get("title", "the game")
        details = primary_doc.page_content.strip()

        if persona == "marketing":
            return f"Here's how {title} works for players:\n\n{details}"

        return f"{title} rule summary from the local documentation:\n\n{details}"

    async def _synthesize_local_answer(self, question: str, docs: List[Document], persona: str) -> str | None:
        if not docs:
            return None

        persona_context = {
            "product_owner": (
                "Answer as a product owner. Be concise, factual, and mention only details "
                "supported by the supplied local documentation."
            ),
            "marketing": (
                "Answer as a marketing specialist. Make the explanation player-friendly, "
                "but mention only details supported by the supplied local documentation."
            ),
        }
        context = "\n\n".join(
            f"Game: {doc.metadata.get('title', 'Unknown')}\n{doc.page_content}"
            for doc in docs
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", persona_context.get(persona, persona_context["product_owner"])),
            (
                "human",
                "Use this local game documentation to answer the question.\n\n"
                "Documentation:\n{context}\n\n"
                "Question: {question}\n\n"
                "Answer:",
            ),
        ])

        try:
            prompt_value = prompt.format(context=context, question=question)
            last_error = None
            for provider_name, llm in get_chat_model_candidates(temperature=1):
                try:
                    response = await llm.ainvoke(prompt_value)
                    print(f"AI semantic synthesis used {provider_name}.")
                    return response.content
                except Exception as e:
                    last_error = e
                    print(f"{provider_name} semantic synthesis failed: {e}")

            if last_error:
                print(f"AI semantic synthesis failed: {last_error}")
            return None
        except Exception as e:
            print(f"AI semantic synthesis setup failed: {e}")
            return None
    
    def _ingest_markdown_files(self, directory):
        """Ingest all markdown files from directory."""
        all_documents = []
        
        # Check if directory exists
        if not os.path.exists(directory):
            print(f"Creating directory: {directory}")
            os.makedirs(directory)
            # Create sample rules.md file
            self._create_sample_rules(directory)
        
        for filename in os.listdir(directory):
            if filename.endswith('.md'):
                file_path = os.path.join(directory, filename)
                docs = self._chunk_markdown(file_path)
                all_documents.extend(docs)
                print(f"Processed {len(docs)} chunks from {filename}")
        
        if all_documents:
            ids = [doc.metadata['chunk_id'] for doc in all_documents]
            self.vector_store.add_documents(documents=all_documents, ids=ids)
            print(f"Total ingested: {len(all_documents)} documents")
    
    def _create_sample_rules(self, directory):
        """Create sample rules.md file."""
        sample_content = """# Lucky 7 Slots
- **Reels:** 3
- **Wild Symbol:** 7 expands to cover entire reel on a win
- **Max Payout:** 500× your stake
- **RTP:** 96.5%
- **Volatility:** Medium

---

# Roulette Pro
- **Wheel:** European (single-zero)
- **Side Bets:** Neighbours, Orphelins, Voisins du Zero
- **Min Bet:** $0.10
- **Max Bet:** $500
- **House Edge:** 2.7%

---

# Star Burst
- **Reels:** 5
- **Paylines:** 10 (both ways)
- **Wild Symbol:** Star (expands and triggers re-spin)
- **Max Win:** 50,000 coins
- **Features:** Win Both Ways, Expanding Wilds
"""
        
        with open(os.path.join(directory, "rules.md"), "w") as f:
            f.write(sample_content)
    
    def _create_rag_app(self):
        """Create the RAG application graph."""
        
        class State(TypedDict):
            question: str
            context: List[Document]
            answer: str
            persona: str
        
        def retrieve(state: State):
            """Retrieve relevant documents."""
            retrieved_docs = self.vector_store.similarity_search(
                state["question"],
                k=5
            )
            return {"context": retrieved_docs}
        
        def generate(state: State):
            """Generate answer with persona."""
            # Create persona-specific prompts
            persona_prompts = {
                "product_owner": """You are a technical product owner for a gaming platform. 
                Focus on system architecture, performance metrics, and technical implementation details.
                Discuss scalability, data structures, and engineering trade-offs when relevant.""",
                
                "marketing": """You are a marketing specialist for a gaming platform.
                Focus on user experience, engagement metrics, and player satisfaction.
                Use accessible language and highlight features that drive player retention and monetization."""
            }
            
            system_prompt = persona_prompts.get(state.get("persona", "product_owner"))
            
            # Build context
            enhanced_context = []
            for doc in state["context"]:
                title = doc.metadata.get("title", "Unknown")
                content = doc.page_content
                enhanced_context.append(f"Game: {title}\n{content}")
            
            full_context = "\n\n---\n\n".join(enhanced_context)
            
            prompt = PromptTemplate.from_template(
                system_prompt + """
                
                Use the following game information to answer the question.
                If the information doesn't contain the answer, say so clearly.
                
                Context:
                {context}
                
                Question: {question}
                
                Answer:"""
            )
            
            messages = prompt.invoke({
                "context": full_context,
                "question": state["question"]
            })
            
            response = self._get_llm().invoke(messages.to_string())
            return {"answer": response.content}
        
        # Build graph
        graph_builder = StateGraph(State)
        graph_builder.add_node("retrieve", retrieve)
        graph_builder.add_node("generate", generate)
        
        graph_builder.add_edge(START, "retrieve")
        graph_builder.add_edge("retrieve", "generate")
        
        return graph_builder.compile()
    
    async def query_with_persona(self, question: str, persona: str = "product_owner") -> Dict[str, Any]:
        """Query the RAG system with persona."""
        local_docs = self._local_search(question)
        if local_docs:
            ai_answer = await self._synthesize_local_answer(question, local_docs, persona)
            return {
                "question": question,
                "answer": ai_answer or self._format_local_answer(question, local_docs, persona),
                "context": local_docs,
            }

        self._initialize()
        if not self.available:
            return {
                "question": question,
                "answer": self._format_local_answer(question, local_docs, persona),
                "context": local_docs,
            }

        try:
            result = await self.rag_app.ainvoke({
                "question": question,
                "persona": persona
            })
        except Exception as e:
            print(f"RAG query failed: {e}")
            return {
                "question": question,
                "answer": self._format_local_answer(question, local_docs, persona),
                "context": local_docs,
            }
        
        return {
            "question": result["question"],
            "answer": result["answer"],
            "context": result.get("context", [])
        }
    
    def test_connection(self):
        """Test RAG service connection."""
        if not self.initialized:
            return True

        if not self.available:
            raise Exception(f"RAG service unavailable: {self.init_error}")

        try:
            test_results = self.vector_store.similarity_search("test", k=1)
            return True
        except Exception as e:
            raise Exception(f"RAG service error: {str(e)}")
