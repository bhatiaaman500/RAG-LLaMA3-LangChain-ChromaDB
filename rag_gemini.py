import os
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from time import time

# 1. ADD YOUR KEYS
GEMINI_API_KEY = "your_groq_api_key_here"  # paste your key here
PDF_PATH = "C:\\Users\\HP\\Downloads\\OJ_L_202401689_EN_TXT.pdf"

# 2. SETUP LLM
print("Setting up Groq LLM...")
llm = ChatGroq(
    api_key="your_groq_api_key_here",
    model_name="llama-3.1-8b-instant",
    temperature=0.5,
)

# 3. TEST WITHOUT RAG FIRST
print("Testing Gemini without RAG...")
response = llm.invoke("What is the EU AI Act in simple terms?")
print(f"Answer: {response.content}\n")

# 4. LOAD PDF
print("Loading PDF...")
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()
print(f"Loaded {len(documents)} pages")

# 5. SPLIT INTO CHUNKS
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
all_splits = text_splitter.split_documents(documents)
print(f"Split into {len(all_splits)} chunks")

# 6. CREATE EMBEDDINGS USING GEMINI
print("Creating embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)


# 7. STORE IN CHROMADB
if os.path.exists("chroma_db"):
    print("Loading existing ChromaDB...")
    vectordb = Chroma(
        persist_directory="chroma_db",
        embedding_function=embeddings
    )
else:
    print("Building ChromaDB...")
    vectordb = Chroma.from_documents(
        documents=all_splits,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
print("ChromaDB ready!")

# 8. BUILD RAG CHAIN
retriever = vectordb.as_retriever(search_kwargs={"k": 3})
system_prompt = (
    "Use the following context to answer the question. "
    "If you don't know, say you don't know.\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 9. QUERY FUNCTION
def ask(query):
    print(f"\nQuestion: {query}")
    time_start = time()
    response = rag_chain.invoke({"input": query})
    total_time = round(time() - time_start, 3)
    print(f"Answer: {response['answer']}")
    print(f"Time: {total_time} sec")
    print("-" * 50)

# 10. TEST WITH RAG
ask("What is the EU AI Act?")
ask("What are high risk AI systems?")
ask("What are the obligations of AI providers?")