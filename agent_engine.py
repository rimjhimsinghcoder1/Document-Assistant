import os
import PyPDF2
import tempfile
import requests
import json
import re
from typing import List, Dict, Any
import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# LangChain imports
from langchain.agents import create_react_agent, AgentExecutor
from langchain.tools import Tool
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# Hugging Face imports
try:
    from transformers import pipeline
    from langchain_community.llms import HuggingFacePipeline
    HF_AVAILABLE = True
except:
    HF_AVAILABLE = False

# OpenAI direct import for fallback
from openai import OpenAI

# Load environment variables
load_dotenv()

class AgentEngine:
    def __init__(self):
        """Initialize the Agent engine with multiple LLM options"""
        
        # Initialize embedding model
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path="./data/chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize LLM (try multiple options)
        self.llm, self.llm_type = self._initialize_llm()
        
        # Initialize conversation memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Create tools
        self.tools = self._create_tools()
        
        # Create agent
        self.agent = self._create_agent()
        
        print(f"🤖 Agent Engine initialized with {self.llm_type.upper()} LLM!")
        print(f"📧 Available tools: {len(self.tools)}")
    
    def _initialize_llm(self):
        """Try different LLM options in order of preference"""
        
        # Option 1: Try Ollama (Local, Free, Fast)
        try:
            if self._test_ollama_connection():
                from langchain_community.llms import Ollama
                llm = Ollama(model="llama2", timeout=30)
                print("✅ Ollama connection successful!")
                return llm, "ollama"
        except Exception as e:
            print(f"⚠️ Ollama not available: {e}")
        
        # Option 2: Try OpenAI (Paid but powerful)
        try:
            api_key = os.getenv('OPENAI_API_KEY')
            if api_key and api_key != "your_key_here" and len(api_key) > 20:
                llm = ChatOpenAI(
                    model="gpt-3.5-turbo",
                    temperature=0.1,
                    openai_api_key=api_key,
                    timeout=30
                )
                print("✅ OpenAI connection successful!")
                return llm, "openai"
        except Exception as e:
            print(f"⚠️ OpenAI not available: {e}")
        
        # Option 3: Fallback to HuggingFace (Local, Free, Slower)
        if HF_AVAILABLE:
            try:
                hf_pipeline = pipeline(
                    "text-generation",
                    model="microsoft/DialoGPT-medium",
                    device=-1,  # CPU only
                    max_length=512
                )
                llm = HuggingFacePipeline(pipeline=hf_pipeline)
                print("✅ HuggingFace LLM loaded!")
                return llm, "huggingface"
            except Exception as e:
                print(f"⚠️ HuggingFace failed: {e}")
        
        # If all fail, create a dummy LLM for basic functionality
        print("⚠️ No LLM available, using fallback mode")
        return None, "fallback"
    
    def _test_ollama_connection(self):
        """Test if Ollama is running and has models"""
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=3)
            if response.status_code == 200:
                models = response.json().get("models", [])
                if models:
                    print(f"Found Ollama models: {[m['name'] for m in models[:3]]}")
                    return True
                else:
                    print("Ollama running but no models found")
                    return False
            return False
        except:
            return False
    
    def _create_tools(self) -> List[Tool]:
        """Create comprehensive tool suite"""
        tools = []
        
        # 1. Document Search Tool (RAG)
        document_tool = Tool(
            name="DocumentSearch",
            description="Search uploaded PDF documents for specific information. Use this when user asks about document content.",
            func=self._search_documents_tool
        )
        tools.append(document_tool)
        
        # 2. Calculator Tool
        calculator_tool = Tool(
            name="Calculator",
            description="Perform mathematical calculations. Use this for math problems like '5+3' or '25*67'.",
            func=self._calculator_tool
        )
        tools.append(calculator_tool)
        
        # 3. Wikipedia Search Tool (only if available)
        try:
            wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
            tools.append(wikipedia)
        except:
            print("⚠️ Wikipedia tool not available")
        
        # 4. General Chat Tool
        general_tool = Tool(
            name="GeneralChat",
            description="Answer general questions, have conversations, or provide information when other tools aren't suitable.",
            func=self._general_chat_tool
        )
        tools.append(general_tool)
        
        # 5. Sentiment Analysis (if HF available)
        if HF_AVAILABLE:
            sentiment_tool = Tool(
                name="SentimentAnalysis",
                description="Analyze sentiment of text (positive, negative, neutral).",
                func=self._sentiment_analysis_tool
            )
            tools.append(sentiment_tool)
        
        return tools
    
    def _create_agent(self):
        """Create the ReAct agent with custom prompt"""
        
        if self.llm is None:
            return None
        
        template = """You are RIMJHIM AI, an intelligent document assistant. You must ONLY use information from tool results.

CRITICAL RULES:
- NEVER make up names, facts, or information
- ONLY use information returned by tools
- If tools don't find specific info, say "Information not found in documents"
- Don't guess or assume anything

You have access to these tools:
{tools}

Use this exact format:

Question: the input question you must answer
Thought: I need to search for this information
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
Thought: Based on the observation, I can answer
Final Answer: [Answer based ONLY on the observation above]

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

        prompt = PromptTemplate.from_template(template)
        
        try:
            agent = create_react_agent(
                llm=self.llm,
                tools=self.tools,
                prompt=prompt
            )
            
            agent_executor = AgentExecutor(
                agent=agent,
                tools=self.tools,
                memory=self.memory,
                verbose=False,  # Change to True for debugging
                handle_parsing_errors=True,
                max_iterations=3,
                max_execution_time=30,  # 30 second timeout
                early_stopping_method="generate"
            )
            
            return agent_executor
        except Exception as e:
            print(f"Agent creation failed: {e}")
            return None
    
    # Tool Functions
    def _search_documents_tool(self, query: str) -> str:
        """Document search tool with precise responses"""
        try:
            relevant_chunks = self.search_similar_chunks(query, top_k=3)
            
            if not relevant_chunks:
                return "SEARCH_RESULT: No information found in documents about this query."
            
            # Format results clearly
            results = []
            for chunk in relevant_chunks:
                doc_name = chunk['metadata']['document_name']
                text = chunk['text'][:400].strip()
                results.append(f"Document: {doc_name}\nContent: {text}")
            
            return "SEARCH_RESULT: Found information:\n\n" + "\n\n---\n\n".join(results)
            
        except Exception as e:
            return f"SEARCH_RESULT: Error - {str(e)}"
    
    def _calculator_tool(self, expression: str) -> str:
        """Mathematical calculator tool"""
        try:
            # Clean the expression
            expression = expression.strip()
            
            # Safe evaluation with basic math operations
            allowed_names = {
                "abs": abs, "max": max, "min": min, "pow": pow, "round": round, "sum": sum,
                "pi": 3.14159265359, "e": 2.71828182846
            }
            
            # Simple pattern matching for basic operations
            if re.match(r'^[\d+\-*/.\(\)\s]+$', expression):
                result = eval(expression, {"__builtins__": {}}, allowed_names)
                return f"Result: {result}"
            else:
                return f"Invalid mathematical expression: {expression}"
            
        except Exception as e:
            return f"Calculation error: {str(e)}"
    
    def _general_chat_tool(self, prompt: str) -> str:
        """General conversation tool using available LLM"""
        try:
            if self.llm_type == "openai":
                client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200,
                    temperature=0.7
                )
                return response.choices[0].message.content
            
            elif self.llm_type == "ollama":
                response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": "llama2",
                        "prompt": prompt,
                        "stream": False
                    },
                    timeout=20
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get("response", "No response from Ollama")
                else:
                    return f"Ollama error: {response.status_code}"
            
            else:
                # Fallback response
                return f"I understand you asked: '{prompt}'. I'm a document assistant that can help with PDF analysis, calculations, and general questions."
                
        except Exception as e:
            return f"Chat error: {str(e)}"
    
    def _sentiment_analysis_tool(self, text: str) -> str:
        """Sentiment analysis using HuggingFace"""
        if not HF_AVAILABLE:
            return "Sentiment analysis not available (transformers not installed)"
        
        try:
            analyzer = pipeline("sentiment-analysis")
            result = analyzer(text)
            sentiment = result[0]['label']
            confidence = result[0]['score']
            return f"Sentiment: {sentiment} (confidence: {confidence:.2f})"
            
        except Exception as e:
            return f"Sentiment analysis error: {str(e)}"
    
    # Existing RAG methods (keep same)
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"Error reading PDF: {e}")
            return ""
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            
            chunk = {
                "text": chunk_text,
                "chunk_id": f"chunk_{i}",
                "word_count": len(chunk_words),
                "start_index": i
            }
            chunks.append(chunk)
        
        return chunks
    
    def add_document(self, file_path: str, document_name: str = None) -> bool:
        """Add document to vector database"""
        try:
            print(f"Processing document: {file_path}")
            text = self.extract_text_from_pdf(file_path)
            
            if not text.strip():
                print("No text extracted from document")
                return False
            
            chunks = self.chunk_text(text)
            print(f"Created {len(chunks)} chunks")
            
            chunk_texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_model.encode(chunk_texts).tolist()
            
            doc_name = document_name or os.path.basename(file_path)
            ids = [f"{doc_name}_{chunk['chunk_id']}" for chunk in chunks]
            metadatas = [
                {
                    "document_name": doc_name,
                    "chunk_id": chunk["chunk_id"],
                    "word_count": chunk["word_count"],
                    "file_path": file_path
                }
                for chunk in chunks
            ]
            
            self.collection.add(
                embeddings=embeddings,
                documents=chunk_texts,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"Successfully added {len(chunks)} chunks to database")
            return True
            
        except Exception as e:
            print(f"Error adding document: {e}")
            return False
    
    def search_similar_chunks(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for similar chunks"""
        try:
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            formatted_results = []
            for i in range(len(results["documents"][0])):
                result = {
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "similarity_score": 1 - results["distances"][0][i],
                }
                formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            print(f"Error searching: {e}")
            return []
    
    def _direct_answer(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Direct answer without agent (fallback)"""
        
        # Check for math questions
        if any(op in question.lower() for op in ['calculate', 'math', '+', '-', '*', '/', '=']):
            # Extract math expression
            math_match = re.search(r'[\d+\-*/.\(\)\s]+', question)
            if math_match:
                result = self._calculator_tool(math_match.group())
                return {
                    "answer": f"🔢 {result}\n\n*Direct calculation*",
                    "sources": [],
                    "chunks_used": 0,
                    "agent_used": False,
                    "llm_type": "direct"
                }
        
        # Check for document questions
        if self.collection.count() > 0:
            relevant_chunks = self.search_similar_chunks(question, top_k)
            
            if relevant_chunks:
                try:
                    context = "\n\n".join([
                        f"Source: {chunk['metadata']['document_name']}\n{chunk['text'][:300]}..."
                        for chunk in relevant_chunks
                    ])
                    
                    if self.llm_type == "openai":
                        client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
                        
                        prompt = f"""Based on this context, answer the question concisely:

Context: {context}

Question: {question}

Answer:"""

                        response = client.chat.completions.create(
                            model="gpt-3.5-turbo",
                            messages=[{"role": "user", "content": prompt}],
                            max_tokens=200,
                            temperature=0.1
                        )
                        
                        answer = response.choices[0].message.content
                        sources = list(set([chunk["metadata"]["document_name"] for chunk in relevant_chunks]))
                        
                        return {
                            "answer": f"📚 {answer}\n\n*Direct RAG response*",
                            "sources": sources,
                            "chunks_used": len(relevant_chunks),
                            "agent_used": False,
                            "llm_type": "direct"
                        }
                except:
                    pass
        
        # General fallback
        general_response = self._general_chat_tool(question)
        return {
            "answer": f"💬 {general_response}\n\n*Direct chat response*",
            "sources": [],
            "chunks_used": 0,
            "agent_used": False,
            "llm_type": self.llm_type
        }
    
    def ask_question(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Main question answering with improved error handling"""
        
        # Quick responses for simple cases
        if question.lower().strip() in ['hi', 'hello', 'hey']:
            return {
                "answer": "👋 Hello! I'm RIMJHIM AI, your intelligent document assistant. I can help with:\n• Document analysis (upload PDFs)\n• Mathematical calculations\n• General questions\n• Sentiment analysis\n\nWhat would you like to know?",
                "sources": [],
                "chunks_used": 0,
                "agent_used": False,
                "llm_type": self.llm_type
            }
        
        # Try agent first (if available)
        if self.agent is not None:
            try:
                response = self.agent.invoke({"input": question})
                answer = response.get("output", "")
                
                # Check if agent succeeded
                if answer and not any(fail_word in answer.lower() for fail_word in ["agent stopped", "iteration limit", "time limit"]):
                    answer += f"\n\n*Powered by {self.llm_type.upper()} • {len(self.tools)} tools available*"
                    
                    # Extract sources if document search was used
                    sources = []
                    if any(keyword in answer.lower() for keyword in ["document", "source", "found"]):
                        recent_chunks = self.search_similar_chunks(question, top_k=3)
                        sources = list(set([
                            chunk["metadata"]["document_name"] 
                            for chunk in recent_chunks
                        ]))
                    
                    return {
                        "answer": answer,
                        "sources": sources,
                        "chunks_used": len(sources),
                        "agent_used": True,
                        "llm_type": self.llm_type,
                        "tools_count": len(self.tools)
                    }
                else:
                    print("Agent failed, using direct approach")
                    
            except Exception as e:
                print(f"Agent error: {e}")
        
        # Fallback to direct approach
        return self._direct_answer(question, top_k)
    
    def get_database_stats(self) -> Dict:
        """Get database statistics"""
        try:
            count = self.collection.count()
            return {
                "total_chunks": count,
                "status": "Connected" if count > 0 else "Empty"
            }
        except:
            return {
                "total_chunks": 0,
                "status": "Error"
            }

# Testing
if __name__ == "__main__":
    print("Testing Agent Engine...")
    agent = AgentEngine()
    
    # Test questions
    test_questions = [
        "Hello",
        "What is 5 + 3?",
        "Tell me about AI"
    ]
    
    for q in test_questions:
        print(f"\nQ: {q}")
        result = agent.ask_question(q)
        print(f"A: {result['answer'][:150]}...")
        print(f"Agent used: {result['agent_used']}, LLM: {result['llm_type']}")