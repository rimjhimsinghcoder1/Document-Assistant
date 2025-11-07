import streamlit as st
import os
from agent_engine import AgentEngine
import tempfile
import time
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

# Page configuration with custom styling
st.set_page_config(
    page_title="RIMJHIM AI Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with Anime Tech Girl Theme
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Light Tech Background */
    .stApp {
        background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 25%, #e8f5e8 50%, #fff3e0 75%, #fce4ec 100%);
        background-size: 400% 400%;
        min-height: 100vh;
    }
    
    /* Anime Character */
    .anime-character {
        position: fixed;
        bottom: 20px;
        right: 20px;
        width: 120px;
        height: 120px;
        background: linear-gradient(135deg, #ff6b9d 0%, #c44569 100%);
        border-radius: 50%;
        z-index: 1000;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 10px 30px rgba(255, 107, 157, 0.3);
        animation: bounce 3s ease-in-out infinite;
    }
    
    .anime-character::before {
        content: '👩‍💻';
        font-size: 3rem;
        animation: wave 2s ease-in-out infinite;
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    @keyframes wave {
        0%, 100% { transform: rotate(0deg); }
        25% { transform: rotate(10deg); }
        75% { transform: rotate(-10deg); }
    }
    
    /* Main Container */
    .main .block-container {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem;
        box-shadow: 0 20px 40px rgba(0,0,0,0.1);
        border: 1px solid rgba(255, 255, 255, 0.8);
    }
    
    /* Global Styling */
    .main {
        font-family: 'Inter', sans-serif;
        color: #2c3e50;
    }
    
    /* Header Styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    
    .main-title {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-subtitle {
        color: rgba(255,255,255,0.95);
        font-size: 1.2rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Stats Cards - Same colors as your image */
    .stat-card {
        background: linear-gradient(135deg, #ff6b9d 0%, #ff8a9b 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        flex: 1;
        text-align: center;
        box-shadow: 0 8px 25px rgba(255, 107, 157, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.3);
        transition: all 0.3s ease;
        margin: 0.25rem;
    }
    
    .stat-card:hover {
        transform: translateY(-5px) scale(1.02);
        box-shadow: 0 15px 35px rgba(255, 107, 157, 0.4);
    }
    
    .stat-number {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }
    
    .stat-label {
        font-size: 0.9rem;
        opacity: 0.95;
        margin-top: 0.5rem;
        font-weight: 500;
    }
    
    /* Document Upload Section */
    .upload-section {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 5px 20px rgba(0,0,0,0.05);
        border: 2px solid #e3f2fd;
    }
    
    /* Chat Interface */
    .question-box {
        background: #f8f9fa;
        border: 2px solid #e3f2fd;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        color: #2c3e50;
    }
    
    .answer-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        border: 2px solid #e3f2fd;
        color: #2c3e50;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* File Uploader */
    .stFileUploader {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
        padding: 1rem;
        border: 2px dashed #667eea;
        color: #2c3e50;
    }
    
    .stFileUploader label {
        color: #2c3e50 !important;
        font-weight: 600;
    }
    
    /* Progress Bar */
    .stProgress .st-bo {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }
    
    /* Text Inputs */
    .stTextInput input {
        background: rgba(255, 255, 255, 0.9) !important;
        color: #2c3e50 !important;
        border: 2px solid #e3f2fd !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
    }
    
    .stTextInput input:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2) !important;
    }
    
    .stTextInput label {
        color: #2c3e50 !important;
        font-weight: 600 !important;
    }
    
    /* Sidebar sections */
    .sidebar-section {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        border: 2px solid #f3e5f5;
    }
    
    /* Metrics */
    .metric-container {
        background: rgba(255, 255, 255, 0.9);
        border: 2px solid #e8f5e8;
        border-radius: 10px;
        padding: 1rem;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        color: #2c3e50;
        border-top: 2px solid #e3f2fd;
        margin-top: 3rem;
        background: rgba(255, 255, 255, 0.9);
        border-radius: 10px;
    }
    
    .footer a {
        color: #667eea;
        text-decoration: none;
        font-weight: 600;
    }
    
    /* Section Headers */
    h1, h2, h3 {
        color: #2c3e50 !important;
        font-weight: 700 !important;
    }
    
    /* Info boxes */
    .stInfo {
        background: #e3f2fd !important;
        border: 2px solid #2196f3 !important;
        color: #1976d2 !important;
        border-radius: 8px !important;
    }
    
    .stSuccess {
        background: #e8f5e8 !important;
        border: 2px solid #4caf50 !important;
        color: #2e7d32 !important;
        border-radius: 8px !important;
    }
    
    .stWarning {
        background: #fff3e0 !important;
        border: 2px solid #ff9800 !important;
        color: #f57c00 !important;
        border-radius: 8px !important;
    }
    
    .stError {
        background: #fce4ec !important;
        border: 2px solid #e91e63 !important;
        color: #c2185b !important;
        border-radius: 8px !important;
    }
    
    /* Spinner */
    .stSpinner {
        border-color: #667eea !important;
    }
    
    /* Remove animation elements */
    * {
        animation: none !important;
        transition: transform 0.3s ease, box-shadow 0.3s ease !important;
    }
    
    /* Keep only hover effects */
    .stat-card:hover,
    .stButton > button:hover {
        animation: none !important;
    }
</style>
""", unsafe_allow_html=True)

# Add anime character
st.markdown('<div class="anime-character"></div>', unsafe_allow_html=True)

# Initialize RAG engine with caching
@st.cache_resource
def load_rag_engine():
    return AgentEngine()

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'processed_docs' not in st.session_state:
    st.session_state.processed_docs = []
if 'total_questions' not in st.session_state:
    st.session_state.total_questions = 0

try:
    rag = load_rag_engine()
    engine_status = "✅ Online"
except Exception as e:
    st.error(f"❌ Error loading RAG Engine: {e}")
    st.stop()

# Header Section
st.markdown("""
<div class="main-header">
    <h1 class="main-title">🤖 RIMJHIM AI DOCUMENT ASSISTANT</h1>
    <p class="main-subtitle">Your Intelligent Document Q&A System | Built by Rimjhim Singh</p>
</div>
""", unsafe_allow_html=True)

# Get database stats
stats = rag.get_database_stats()

# Stats Dashboard
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="stat-card">
        <p class="stat-number">{stats['total_chunks']}</p>
        <p class="stat-label">Document Chunks</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="stat-card">
        <p class="stat-number">{len(st.session_state.processed_docs)}</p>
        <p class="stat-label">Documents Processed</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="stat-card">
        <p class="stat-number">{st.session_state.total_questions}</p>
        <p class="stat-label">Questions Asked</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="stat-card">
        <p class="stat-number">{engine_status}</p>
        <p class="stat-label">System Status</p>
    </div>
    """, unsafe_allow_html=True)

# Main Content Area
col_main, col_sidebar = st.columns([2, 1])

with col_main:
    # Document Upload Section
    st.markdown("### 📄 Document Upload")
    
    uploaded_file = st.file_uploader(
        "Choose a PDF document", 
        type="pdf",
        help="Upload PDF documents to add to your knowledge base"
    )
    
    if uploaded_file:
        col_upload1, col_upload2 = st.columns([1, 1])
        
        with col_upload1:
            st.info(f"📎 **File:** {uploaded_file.name}")
            st.info(f"📊 **Size:** {uploaded_file.size / 1024:.1f} KB")
        
        with col_upload2:
            if st.button("🚀 Process Document", type="primary"):
                with st.spinner("🔄 Processing document..."):
                    # Progress bar
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    # Save and process file
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_file.read())
                        
                        # Update progress
                        progress_bar.progress(25)
                        status_text.text("📖 Extracting text...")
                        time.sleep(0.5)
                        
                        progress_bar.progress(50)
                        status_text.text("🔪 Creating chunks...")
                        time.sleep(0.5)
                        
                        progress_bar.progress(75)
                        status_text.text("🧠 Generating embeddings...")
                        time.sleep(0.5)
                        
                        # Process document
                        success = rag.add_document(tmp.name, uploaded_file.name)
                        
                        progress_bar.progress(100)
                        status_text.text("✅ Complete!")
                        time.sleep(0.5)
                        
                        # Clean up
                        progress_bar.empty()
                        status_text.empty()
                        
                    if success:
                        st.success(f"✅ **{uploaded_file.name}** processed successfully!")
                        st.session_state.processed_docs.append({
                            'name': uploaded_file.name,
                            'timestamp': datetime.now().strftime("%H:%M:%S"),
                            'size': f"{uploaded_file.size / 1024:.1f} KB"
                        })
                        st.rerun()
                    else:
                        st.error("❌ Failed to process document")
                    
                    # Clean up temp file
                    os.unlink(tmp.name)
    
    # Chat Interface
    st.markdown("### 💬 Ask Questions")
    
    with st.container():
        question = st.text_input(
            "What would you like to know about your documents?",
            placeholder="e.g., What are the main findings in the research paper?",
            key="question_input"
        )
        
        col_ask, col_clear = st.columns([3, 1])
        
        with col_ask:
            if st.button("🔍 Get Answer", type="primary", disabled=not question):
                if question:
                    with st.spinner("🤔 Thinking..."):
                        # Process question
                        result = rag.ask_question(question)
                        
                        # Add to chat history
                        chat_entry = {
                            "question": question,
                            "answer": result["answer"],
                            "sources": result["sources"],
                            "chunks_used": result["chunks_used"],
                            "timestamp": datetime.now().strftime("%H:%M:%S")
                        }
                        
                        st.session_state.chat_history.append(chat_entry)
                        st.session_state.total_questions += 1
                        
                        # Clear input
                        st.rerun()
        
        with col_clear:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()
    
    # Display Chat History
    if st.session_state.chat_history:
        st.markdown("### 💭 Conversation History")
        
        for i, entry in enumerate(reversed(st.session_state.chat_history[-5:])):  # Show last 5
            with st.container():
                # Question
                st.markdown(f"""
                <div class="question-box">
                    <strong>❓ You asked:</strong><br>
                    {entry['question']}
                    <small style="opacity: 0.7; float: right;">{entry['timestamp']}</small>
                </div>
                """, unsafe_allow_html=True)
                
                # Answer
                st.markdown(f"""
                <div class="answer-box">
                    <strong>🤖 Answer:</strong><br>
                    {entry['answer']}
                </div>
                """, unsafe_allow_html=True)
                
                # Sources
                if entry['sources']:
                    st.markdown(f"**📚 Sources:** {', '.join(entry['sources'])}")
                
                st.markdown("---")

with col_sidebar:
    st.markdown("### 📊 Analytics")
    
    # System Performance Chart
    if st.session_state.chat_history:
        # Create performance data
        response_times = [len(entry['answer']) / 50 for entry in st.session_state.chat_history]  # Mock response time
        
        fig = go.Figure(data=go.Scatter(
            y=response_times,
            mode='lines+markers',
            name='Response Time',
            line=dict(color='#667eea', width=3),
            marker=dict(size=8, color='#667eea')
        ))
        
        fig.update_layout(
            title="Response Performance",
            xaxis_title="Questions",
            yaxis_title="Response Time (s)",
            height=200,
            margin=dict(l=0, r=0, t=30, b=0),
            showlegend=False,
            plot_bgcolor='rgba(255,255,255,0.9)',
            paper_bgcolor='rgba(255,255,255,0.9)',
            font=dict(color='#2c3e50')
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Processed Documents
    st.markdown("### 📑 Recent Documents")
    if st.session_state.processed_docs:
        for doc in st.session_state.processed_docs[-3:]:  # Show last 3
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.9); padding: 0.5rem; border-radius: 8px; margin: 0.5rem 0; border: 2px solid #e3f2fd;">
                <strong>{doc['name']}</strong><br>
                <small>📅 {doc['timestamp']} | 📊 {doc['size']}</small>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No documents processed yet")
    
    # Quick Actions
    st.markdown("### ⚡ Quick Actions")
    
    if st.button("📈 View Analytics", use_container_width=True):
        st.balloons()
        st.success("Analytics feature coming soon!")
    
    if st.button("💾 Export Chat", use_container_width=True):
        if st.session_state.chat_history:
            # Create export data
            export_data = []
            for entry in st.session_state.chat_history:
                export_data.append({
                    'Question': entry['question'],
                    'Answer': entry['answer'],
                    'Sources': ', '.join(entry['sources']),
                    'Timestamp': entry['timestamp']
                })
            
            df = pd.DataFrame(export_data)
            csv = df.to_csv(index=False)
            
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        else:
            st.warning("No chat history to export")
    
    # System Info
    st.markdown("### ⚙️ System Info")
    st.markdown(f"""
    **Engine Status:** {engine_status}  
    **Model:** sentence-transformers  
    **Vector DB:** ChromaDB  
    **LLM:** OpenAI GPT-3.5  
    **Cost per Query:** ~$0.01  
    """)

# Footer
st.markdown("""
<div class="footer">
    <p>Built with ❤️ using <a href="https://streamlit.io" target="_blank">Streamlit</a> | 
    <a href="https://github.com/rimjhimsinghcoder1" target="_blank">GitHub</a> | 
    <a href="https://www.linkedin.com/in/rimjhim-ri/" target="_blank">LinkedIn</a></p>
</div>
""", unsafe_allow_html=True)

