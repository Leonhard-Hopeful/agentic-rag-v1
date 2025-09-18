import os
from langchain_groq import ChatGroq
from langchain_community.document_loaders import DirectoryLoader, TextLoader  # Or PyPDFLoader for PDFs
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from langchain_core.prompts import PromptTemplate

# Set your Groq API key
  # Replace with your actual key

# Step 1: Load and split documents
loader = DirectoryLoader("docs/", glob="**/*.txt", loader_cls=TextLoader)  # Loads all .txt in /docs/
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

# Step 2: Embed and store in vector DB (local, free)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")  # Fast, free embedding model
vectorstore = FAISS.from_documents(splits, embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})  # Top 3 chunks

# Step 3: Define retrieval tool for the agent
@tool
def retrieve_context(query: str) -> str:
    """Retrieve relevant documents for the query."""
    relevant_docs = retriever.get_relevant_documents(query)
    return "\n\n".join([doc.page_content for doc in relevant_docs])

# Step 4: Initialize Groq LLM (free tier model: llama3.1-8b-instant)
llm = ChatGroq(model="deepseek-r1-distill-llama-70b", temperature=0)  # Low temp for factual responses

# Step 5: Agent prompt (ReAct style: Reason, Act, Observe)
prompt = hub.pull("hwchase17/react")  # Pulls a standard ReAct prompt from LangChain hub
# Customize if needed: PromptTemplate.from_template("...")

# Step 6: Create the agent
tools = [retrieve_context]
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

# Step 7: Run a query
if __name__ == "__main__":
    query = "What is agentic RAG and how does it differ from basic RAG?"
    response = agent_executor.invoke({"input": query})
    print("Agent Response:", response["output"])