import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from langchain_core.prompts import PromptTemplate
from langchain.callbacks.streamlit import StreamlitCallbackHandler

# Design Principles (as a Streamlit developer and Grok UI designer):
# - Follow MVC-like structure: Model (data/vectorstore), View (Streamlit UI components), Controller (logic for interactions).
# - UI Design: Clean, modern, Grok-inspired aesthetic – dark theme, intuitive chat interface, minimalistic with focus on usability.
# - Responsiveness: Use wide layout, adaptive elements.
# - User Experience: Secure API key input, easy document upload, streaming for real-time feedback to mimic Grok's responsive feel.
# - Error Handling: Graceful warnings and caching for performance.
# - Streaming: Use StreamlitCallbackHandler to stream agent thoughts, actions, and outputs for an engaging, dynamic experience.

# Model: Data handling and core logic
@st.cache_resource(show_spinner="Loading knowledge base...")
def load_vectorstore():
    """Load and process documents into vector store."""
    # Support both TXT and PDF
    def loader_func(path):
        if path.endswith('.pdf'):
            return PyPDFLoader(path)
        else:
            return TextLoader(path)
    
    loader = DirectoryLoader("docs/", glob="**/*.[tp][xd][tf]", loader_cls=loader_func, recursive=True)
    docs = loader.load()
    
    if not docs:
        st.warning("No documents found in 'docs/' folder. Upload some to get started.")
        return None
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(splits, embeddings)
    return vectorstore

# Tool definition (part of Model)
@tool
def retrieve_context(query: str) -> str:
    """Retrieve relevant documents for the query."""
    if 'vectorstore' not in st.session_state or not st.session_state.vectorstore:
        return "No knowledge base loaded. Please upload documents."
    
    # Use similarity_search_with_score to get docs and scores
    results = st.session_state.vectorstore.similarity_search_with_score(query, k=3)
    
    # Since embeddings are normalized, cosine similarity = 1 - distance/2
    relevant_docs = []
    for doc, distance in results:
        cosine_sim = 1 - (distance / 2)
        if cosine_sim > 0.5:  # Threshold for relevance; adjust as needed
            relevant_docs.append(doc)
    
    if not relevant_docs:
        return "Could not find any response based on the available context."
    
    # Include source info if available
    context = "\n\n".join([f"From {doc.metadata.get('source', 'unknown')}: {doc.page_content}" for doc in relevant_docs])
    return context

# Controller: Agent setup and execution
def setup_agent(groq_api_key):
    """Initialize the agent with Groq LLM."""
    os.environ["GROQ_API_KEY"] = groq_api_key
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    
    prompt = hub.pull("hwchase17/react")
    # Optional customization: PromptTemplate.from_template("Your custom prompt here...")
    
    tools = [retrieve_context]
    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

def run_query(agent_executor, query, container):
    """Execute the query with streaming."""
    callback = StreamlitCallbackHandler(container, expand_new_thoughts=True, collapse_completed_thoughts=True)
    response = agent_executor.invoke({"input": query}, {"callbacks": [callback]})
    return response["output"]

# View: UI rendering
def render_sidebar():
    """Sidebar for settings and uploads."""
    with st.sidebar:
        st.markdown("### Settings")
        st.session_state.groq_api_key = st.text_input(
            "Groq API Key", 
            type="password", 
            value=st.session_state.get('groq_api_key', ''),
            help="Enter your Groq API key (free tier available)."
        )
        
        st.markdown("### Upload Documents")
        uploaded_files = st.file_uploader("Upload TXT or PDF files", accept_multiple_files=True, type=['txt', 'pdf'])
        if uploaded_files:
            os.makedirs("docs", exist_ok=True)
            for file in uploaded_files:
                with open(os.path.join("docs", file.name), "wb") as f:
                    f.write(file.getbuffer())
            st.session_state.vectorstore = load_vectorstore()  # Reload after upload
            st.success("Documents uploaded and processed!")
        
        if st.button("Reload Knowledge Base"):
            st.session_state.vectorstore = load_vectorstore()
        
        st.markdown("---")
        st.markdown("**Powered by Groq & LangChain**")
        st.markdown("Grok-inspired UI: Fast, intuitive, streaming responses.")

def render_main():
    """Main chat interface."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    query = st.chat_input("Ask about your documents...")
    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)
        
        with st.chat_message("assistant"):
            message_container = st.container()
            if "groq_api_key" in st.session_state and st.session_state.groq_api_key:
                agent_executor = setup_agent(st.session_state.groq_api_key)
                final_output = run_query(agent_executor, query, message_container)
                message_container.markdown("**Final Answer:**\n" + final_output)
                st.session_state.messages.append({"role": "assistant", "content": final_output})
            else:
                error_msg = "Please enter your Groq API key in the sidebar."
                message_container.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Main app entry
if __name__ == "__main__":
    # Apply Grok-like dark theme via custom CSS
    st.markdown("""
        <style>
            .stApp {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            .stTextInput > div > div > input {
                background-color: #2d2d2d;
                color: #ffffff;
            }
            .stButton > button {
                background-color: #007bff;
                color: white;
            }
            .stAlert {
                background-color: #343a40;
            }
            /* Chat bubbles */
            [data-testid="stMarkdownContainer"] {
                color: #ffffff;
            }
        </style>
    """, unsafe_allow_html=True)
    
    render_sidebar()
    
    st.title("Agentic RAG Explorer")
    st.markdown("Query your documents with an intelligent agent. Upload files, ask questions, and watch the reasoning stream in real-time.")
    
    # Load vectorstore if not present
    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = load_vectorstore()
    
    if 'groq_api_key' not in st.session_state:
        st.session_state.groq_api_key = ""
    
    render_main()