import os
import PyPDF2
import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from typing import List, Dict, Any
import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class RAGEngine:
    def __init__(self):
        """Initialize the RAG engine with all necessary components"""
        # Initialize OpenAI client
        self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        # Initialize embedding model (runs locally - no API costs!)
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize ChromaDB (vector database)
        self.chroma_client = chromadb.PersistentClient(path="./data/chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        print("RAG Engine initialized successfully!")
    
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
        """Split text into overlapping chunks for better context preservation"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            
            # Create chunk with metadata
            chunk = {
                "text": chunk_text,
                "chunk_id": f"chunk_{i}",
                "word_count": len(chunk_words),
                "start_index": i
            }
            chunks.append(chunk)
        
        return chunks
    
    def add_document(self, file_path: str, document_name: str = None) -> bool:
        """Add a document to the vector database"""
        try:
            # Extract text
            print(f"Processing document: {file_path}")
            text = self.extract_text_from_pdf(file_path)
            
            if not text.strip():
                print("No text extracted from document")
                return False
            
            # Create chunks
            chunks = self.chunk_text(text)
            print(f"Created {len(chunks)} chunks")
            
            # Generate embeddings for all chunks
            chunk_texts = [chunk["text"] for chunk in chunks]
            embeddings = self.embedding_model.encode(chunk_texts).tolist()
            
            # Prepare data for ChromaDB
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
            
            # Add to ChromaDB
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
        """Search for similar chunks using vector similarity"""
        try:
            # Generate embedding for query
            query_embedding = self.embedding_model.encode([query]).tolist()
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=query_embedding,
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Format results
            formatted_results = []
            for i in range(len(results["documents"][0])):
                result = {
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "similarity_score": 1 - results["distances"][0][i],  # Convert distance to similarity
                }
                formatted_results.append(result)
            
            return formatted_results
            
        except Exception as e:
            print(f"Error searching: {e}")
            return []
    
    def generate_answer(self, query: str, context_chunks: List[Dict]) -> str:
        """Generate answer using OpenAI with retrieved context"""
        try:
            # Prepare context from retrieved chunks
            context = "\n\n".join([
                f"Source: {chunk['metadata']['document_name']}\n{chunk['text']}"
                for chunk in context_chunks
            ])
            
            # Create prompt
            prompt = f"""You are a helpful AI assistant that answers questions based on provided context.
            
Context from documents:
{context}

Question: {query}

Instructions:
1. Answer the question based ONLY on the provided context
2. If the context doesn't contain enough information, say so
3. Include relevant source document names in your answer
4. Be concise but comprehensive

Answer:"""

            # Generate response
            response = self.openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.1
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Error generating answer: {e}")
            return "Sorry, I couldn't generate an answer due to an error."
    
    def ask_question(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        """Main method to ask a question and get an answer with sources"""
        # Search for relevant chunks
        relevant_chunks = self.search_similar_chunks(question, top_k)
        
        if not relevant_chunks:
            return {
                "answer": "No relevant information found in the documents.",
                "sources": [],
                "chunks_used": 0
            }
        
        # Generate answer
        answer = self.generate_answer(question, relevant_chunks)
        
        # Extract source information
        sources = list(set([
            chunk["metadata"]["document_name"] 
            for chunk in relevant_chunks
        ]))
        
        return {
            "answer": answer,
            "sources": sources,
            "chunks_used": len(relevant_chunks),
            "relevant_chunks": relevant_chunks  # For debugging
        }
    
    def get_database_stats(self) -> Dict:
        """Get statistics about the document database"""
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

# Example usage and testing
if __name__ == "__main__":
    # Initialize RAG engine
    rag = RAGEngine()
    
    # Test the system
    print("RAG Engine Test")
    print("=" * 50)
    
    # Add a document (you'll need to add a PDF file)
    # rag.add_document("./documents/sample.pdf", "Sample Document")
    
    # Ask a question
    # result = rag.ask_question("What is the main topic of the document?")
    # print(f"Answer: {result['answer']}")
    # print(f"Sources: {result['sources']}")