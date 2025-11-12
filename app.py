# app.py
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ✅ Updated imports for LangChain >= 0.2.16
from langchain.chains import create_retrieval_chain
from langchain.retrievers import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

load_dotenv()

st.set_page_config(page_title="Career Guidance Bot", page_icon="💼")
st.title("AI Career Guidance Chatbot")
st.markdown("Ask anything about **Data Science, Cloud, Testing, Skills, Resume** — powered by your documents + Gemini 1.5")

@st.cache_resource
def load_chain():
    # 🔹 Load embeddings and FAISS index
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    db = FAISS.load_local("vectorstore/faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = db.as_retriever(search_kwargs={"k": 4})

    # 🔹 Initialize Gemini LLM
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.4)

    # 🔹 Context rephrasing prompt
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given the chat history and latest user query, rewrite it as a standalone question if needed."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # 🔹 Create a history-aware retriever (new import path)
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

    # 🔹 Prompt for final Q&A
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a friendly and professional career coach.
        Use ONLY the context below to answer. 
        If the info is not available, say: "I don't have that info in your files."
        Context: {context}"""),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    # 🔹 Create the document chain
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    # 🔹 Combine into the RAG chain
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    # 🔹 Chat history store
    store = {}
    def get_history(session_id):
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    # 🔹 Return full runnable chain
    return RunnableWithMessageHistory(
        rag_chain,
        get_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

# Load once
chain = load_chain()

# Display chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# Handle user input
if prompt := st.chat_input("Ask about jobs, salaries, skills, cloud, or data science..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chain.invoke(
                {"input": prompt},
                config={"configurable": {"session_id": "user"}}
            )
            answer = response["answer"]
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

st.markdown("---")
st.caption("Built with ❤️ using **Gemini 1.5 + LangChain + FAISS** — Your personal career coach powered by your own data.")
