import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# PAGE CONFIG
st.set_page_config(
    page_title="EU AI Act Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 EU AI Act Assistant")
st.caption("Powered by LLaMA 3 + RAG + ChromaDB")

# KEYS
GROQ_API_KEY = "your_groq_key_here"
PDF_PATH = "C:\\Users\\HP\\Downloads\\OJ_L_202401689_EN_TXT.pdf"

# LOAD MODEL AND DATA ONCE
@st.cache_resource
def load_rag_chain():
    # LLM
    llm = ChatGroq(
        api_key="your_groq_api_key_here",
        model_name="llama-3.1-8b-instant",
        temperature=0.5,
    )

    # EMBEDDINGS
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    # CHROMADB
    if os.path.exists("chroma_db"):
        vectordb = Chroma(
            persist_directory="chroma_db",
            embedding_function=embeddings
        )
    else:
        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        all_splits = text_splitter.split_documents(documents)
        vectordb = Chroma.from_documents(
            documents=all_splits,
            embedding=embeddings,
            persist_directory="chroma_db"
        )

    # RAG CHAIN
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    template = """Use the following context to answer the question.
If you don't know the answer, say you don't know.

Context: {context}

Question: {question}

Answer:"""
    prompt = ChatPromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# LOAD CHAIN
with st.spinner("Loading AI model and document... please wait"):
    rag_chain = load_rag_chain()
st.success("Ready! Ask me anything about the EU AI Act 🚀")

# CHAT HISTORY
if "messages" not in st.session_state:
    st.session_state.messages = []

# DISPLAY CHAT HISTORY
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# CHAT INPUT
if question := st.chat_input("Ask about the EU AI Act..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = rag_chain.invoke(question)
            st.markdown(answer)
    
    st.session_state.messages.append({"role": "assistant", "content": answer})