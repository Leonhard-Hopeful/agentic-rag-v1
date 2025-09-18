[agentic_rag_student_guide_notebook_walkthrough.md](https://github.com/user-attachments/files/22406434/agentic_rag_student_guide_notebook_walkthrough.md)
# Agentic RAG — Focused Code Walkthrough

**Purpose:** This document concentrates strictly on the code

---

## Brief intro
A compact, developer-focused walkthrough of an Agentic RAG Streamlit app using LangChain and Groq. Run cells in order.

---

### Cell 1 — Imports
*Explanation:* All required imports. Run first to surface missing-package errors.

```python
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
```

---

### Cell 2 — Design comments (non-executable)
*Explanation:* Short comments describing MVC pattern and UI goals.

```python
# MVC: Model=vectorstore, Controller=agent logic, View=Streamlit UI
# Dark Grok-inspired theme, streaming callback for agent thoughts
```

---

### Cell 3 — load_vectorstore()
*Explanation:* Loads `docs/`, splits text, computes embeddings, builds FAISS.

```python
@st.cache_resource(show_spinner="Loading knowledge base...")
def load_vectorstore():
    def loader_func(path):
        if path.endswith('.pdf'):
            return PyPDFLoader(path)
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
```

---

### Cell 4 — retrieve_context tool
*Explanation:* Tool for the agent to fetch top-k documents; applies a cosine-sim threshold.

```python
@tool
def retrieve_context(query: str) -> str:
    if 'vectorstore' not in st.session_state or not st.session_state.vectorstore:
        return "No knowledge base loaded. Please upload documents."

    results = st.session_state.vectorstore.similarity_search_with_score(query, k=3)
    relevant_docs = []
    for doc, distance in results:
        cosine_sim = 1 - (distance / 2)
        if cosine_sim > 0.7:
            relevant_docs.append(doc)
    if not relevant_docs:
        return "Could not find any response based on the available context."

    context = "

".join([f"From {doc.metadata.get('source', 'unknown')}: {doc.page_content}" for doc in relevant_docs])
    return context
```

---

### Cell 5 — setup_agent(groq_api_key)
*Explanation:* Instantiate ChatGroq LLM, create ReAct prompt template, register tools, return AgentExecutor.

```python
def setup_agent(groq_api_key):
    os.environ["GROQ_API_KEY"] = groq_api_key
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

    react_prompt_template = """
You are an intelligent agent specialized in Retrieval-Augmented Generation (RAG) for document-based queries.
You have access to the following tools:

{tools}

Guidelines:
- Use retrieve_context only when document evidence is needed.
- If no tool is necessary, provide the final answer directly.

Use this format:
Question: {input}
Thought: {agent_scratchpad}
Action: one of [{tool_names}]
Action Input: <string>
Observation: <result>
Thought: I now know the final answer
Final Answer: <answer>
"""
    prompt = PromptTemplate.from_template(react_prompt_template)
    tools = [retrieve_context]
    agent = create_react_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)
```

---

### Cell 6 — run_query()
*Explanation:* Invoke agent with StreamlitCallbackHandler to stream reasoning into `container`.

```python
def run_query(agent_executor, query, container):
    callback = StreamlitCallbackHandler(container, expand_new_thoughts=True, collapse_completed_thoughts=True)
    response = agent_executor.invoke({"input": query}, {"callbacks": [callback]})
    return response.get("output", "")
```

---

### Cell 7 — render_sidebar()
*Explanation:* Sidebar for API key input, file upload, and reload button. Uploads persist to `docs/`.

```python
def render_sidebar():
    with st.sidebar:
        st.markdown("### Settings")
        st.session_state.groq_api_key = st.text_input("Groq API Key", type="password", value=st.session_state.get('groq_api_key',''))

        st.markdown("### Upload Documents")
        uploaded_files = st.file_uploader("Upload TXT or PDF files", accept_multiple_files=True, type=['txt','pdf'])
        if uploaded_files:
            os.makedirs("docs", exist_ok=True)
            for file in uploaded_files:
                with open(os.path.join("docs", file.name), "wb") as f:
                    f.write(file.getbuffer())
            st.session_state.vectorstore = load_vectorstore()
            st.success("Documents uploaded and processed!")

        if st.button("Reload Knowledge Base"):
            st.session_state.vectorstore = load_vectorstore()
```

---

### Cell 8 — render_suggested_questions()
*Explanation:* Small UI helper that injects suggested queries into the main flow.

```python
def render_suggested_questions():
    common_questions = [
        "What is agentic RAG?",
        "How does it differ from basic RAG?",
        "Give an example of agentic RAG.",
        "What are the benefits of using RAG?",
        "How to build a simple RAG system?",
        "Explain ReAct agents."
    ]
    st.markdown("### Suggested Questions")
    cols = st.columns(3)
    for i, question in enumerate(common_questions):
        with cols[i % 3]:
            if st.button(question, key=f"suggest_{i}"):
                process_query(question)
    st.markdown("""<style>div.element-container button{animation:fadeIn 1s;}@keyframes fadeIn{from{opacity:0}to{opacity:1}}</style>""", unsafe_allow_html=True)
```

---

### Cell 9 — process_query()
*Explanation:* Adds user message, runs agent if key present, streams response; otherwise shows error.

```python
def process_query(query):
    st.session_state.messages.append({"role":"user","content":query})
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        container = st.container()
        if st.session_state.get('groq_api_key'):
            agent_executor = setup_agent(st.session_state.groq_api_key)
            final_output = run_query(agent_executor, query, container)
            container.markdown("**Final Answer:**
" + final_output)
            st.session_state.messages.append({"role":"assistant","content":final_output})
        else:
            msg = "Please enter your Groq API key in the sidebar."
            container.error(msg)
            st.session_state.messages.append({"role":"assistant","content":msg})
```

---

### Cell 10 — render_main()
*Explanation:* Renders conversation history, suggested questions, and chat input.

```python
def render_main():
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.markdown(message['content'])
    render_suggested_questions()
    query = st.chat_input("Ask about your documents...")
    if query:
        process_query(query)
```

---

### Cell 11 — main entry (theme + app start)
*Explanation:* Apply CSS theme, load vectorstore once, set defaults, and call UI renderers.

```python
if __name__ == "__main__":
    st.markdown("""
    <style>
    .stApp{background-color:#1e1e1e;color:#fff}
    .stButton>button{background-color:#007bff;color:#fff}
    </style>
    """, unsafe_allow_html=True)

    render_sidebar()
    st.markdown("<h1 style=\"text-align:center\">Agentic RAG Explorer</h1>", unsafe_allow_html=True)

    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = load_vectorstore()
    if 'groq_api_key' not in st.session_state:
        st.session_state.groq_api_key = ""
    render_main()
```

---

### Full script (single-file)
*Explanation:* Run this as `app.py` with `streamlit run app.py`. Below is the continuous script ready to copy/paste.

```python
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
#   - Enhancements: Gradient text for title (now centered with equal margins via text-align and margin auto).
#   - Send Icon: Customized the send icon in st.chat_input using CSS to adjust size, color, or position (e.g., larger icon, themed color).
# - Responsiveness: Use wide layout, adaptive elements like columns for grid.
# - User Experience: Secure API key input, easy document upload, streaming for real-time feedback.
#   - Autofill: When suggested question clicked, directly process as query.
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
        if cosine_sim > 0.7:  # Threshold for relevance; adjust as needed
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
    
    # Custom ReAct system prompt (crafted as an expert in system prompts)
    # This prompt encourages step-by-step reasoning, tool usage only when necessary,
    # handling of no-context cases, and concise, accurate responses.
    # Included required {tools} and {tool_names} placeholders for compatibility with create_react_agent.
    # Fixed to avoid "Action: None" by instructing to proceed directly to Final Answer if no tool needed.
    react_prompt_template = """
You are an intelligent agent specialized in Retrieval-Augmented Generation (RAG) for document-based queries.
Your goal is to answer user questions accurately using retrieved context from documents when relevant.

You have access to the following tools:

{tools}

Guidelines:
- Always think step-by-step before acting.
- Use the retrieve_context tool ONLY if the query requires specific information from the documents.
- If you can answer the query without retrieving context (e.g., general knowledge questions), proceed directly to "Thought: I now know the final answer" and provide the Final Answer.
- Do NOT output "Action: None" or any invalid action. Only use Action for actual tool calls.
- If the observation from the tool indicates "Could not find any response based on the available context." or similar, reflect that in your final answer and suggest the user upload relevant documents.
- Do not hallucinate; base answers on retrieved context or general knowledge if no context is found.
- Keep responses concise, factual, and directly addressing the query.

Use this exact format for your responses:

Question: the input question you must answer
Thought: you should always think about what to do next
Action: the action to take, should be one of [{tool_names}]
Action Input: input to the action (a string query for retrieval)
Observation: the result of the action
... (Thought/Action/Action Input/Observation can repeat as needed)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}
"""
    prompt = PromptTemplate.from_template(react_prompt_template)
    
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

def render_suggested_questions():
    """Render animated grid of common questions that trigger query when clicked."""
    common_questions = [
        "What is agentic RAG?",
        "How does it differ from basic RAG?",
        "Give an example of agentic RAG.",
        "What are the benefits of using RAG?",
        "How to build a simple RAG system?",
        "Explain ReAct agents."
    ]
    
    st.markdown("### Suggested Questions")
    cols = st.columns(3)
    for i, question in enumerate(common_questions):
        with cols[i % 3]:
            if st.button(question, key=f"suggest_{i}"):
                process_query(question)
    
    # CSS for animation: fade-in and hover scale
    st.markdown("""
        <style>
            div.element-container button {
                background-color: #2d2d2d;
                color: #ffffff;
                border: 1px solid #007bff;
                border-radius: 8px;
                padding: 10px;
                margin: 5px 0;
                width: 100%;
                animation: fadeIn 1s ease-in-out;
                transition: transform 0.3s;
            }
            div.element-container button:hover {
                transform: scale(1.05);
            }
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }
        </style>
    """, unsafe_allow_html=True)

def process_query(query):
    """Process and run the query."""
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

def render_main():
    """Main chat interface."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    render_suggested_questions()
    
    query = st.chat_input("Ask about your documents...")
    if query:
        process_query(query)

# Main app entry
if __name__ == "__main__":
    # Apply Grok-like dark theme via custom CSS, including send icon adjustment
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
            /* Adjust send icon in chat input: larger size, themed color */
            div[data-testid="column"] button[kind="primary"] svg {
                width: 24px !important;  /* Larger icon */
                height: 24px !important;
                margin-left: 1rem;
            }
        </style>
    """, unsafe_allow_html=True)
    
    render_sidebar()
    
    # Gradient title (centered with equal margins)
    st.markdown("""
        <h1 style="background: -webkit-linear-gradient(45deg, #007bff, #00ff00); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-align: center; margin: 0 auto;">
            Agentic RAG Explorer
        </h1>
    """, unsafe_allow_html=True)
    st.markdown("Query your documents with an intelligent agent. Upload files, ask questions, and watch the reasoning stream in real-time.")
    
    # Load vectorstore if not present
    if 'vectorstore' not in st.session_state:
        st.session_state.vectorstore = load_vectorstore()
    
    if 'groq_api_key' not in st.session_state:
        st.session_state.groq_api_key = ""
    
    render_main()
```

---

**

