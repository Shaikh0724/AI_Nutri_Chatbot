import streamlit as st
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# API Key load karein
load_dotenv()

# --- Premium Eco-Dark Green UI ---
st.set_page_config(page_title="Wellness AI", page_icon="🥦", layout="centered")

# --- Updated Sharp Eco UI ---
st.markdown("""
    <style>
    /* Main Background */
    .stApp { 
        background: #064e3b; 
        color: #ffffff !important; 
    }
    
    /* Title and Subtitle */
    .main-title { color: #4ade80; font-size: 40px; font-weight: 800; text-align: center; }
    .sub-title { color: #d1fae5; text-align: center; font-size: 16px; margin-bottom: 20px; }

    /* Chat Messages - Sabse Important Fix */
    .stChatMessage { 
        background: rgba(255, 255, 255, 0.1) !important; 
        border: 1px solid #10b981;
        border-radius: 15px; 
        padding: 15px;
        margin-bottom: 10px;
    }

    /* Force all text inside chat to be White */
    .stChatMessage p, .stChatMessage div, .stChatMessage span {
        color: #ffffff !important;
        font-size: 16px !important;
        line-height: 1.6 !important;
    }

    /* Input Bar Fix */
    .stChatInputContainer textarea {
        color: #000000 !important; /* Likhte waqt black nazar aaye */
    }
    </style>
    """, unsafe_allow_html=True)

st.markdown("<div class='main-title'>🥦 Wellness & Nutrition AI</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Your Professional Health & Lifestyle Partner</div>", unsafe_allow_html=True)

# --- Database Loading Logic ---
@st.cache_resource
def load_db():
    DB_PATH = "./chroma_db_wellness"
    if not os.path.exists(DB_PATH):
        with st.spinner("⏳ Analyzing health documents..."):
            from ingestion import create_wellness_db
            create_wellness_db()
    
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)

db = load_db()
retriever = db.as_retriever(search_kwargs={'k': 4})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)

# --- HYBRID PROMPT (Internal Documents + General Web Knowledge) ---
template = """You are a certified Wellness and Nutrition AI Consultant.

1. USE the provided Document Context to answer health, diet, and vitamin questions.
2. IF the answer is not in the documents (e.g., questions about Karachi, USA President, or general facts), use your internal knowledge to answer.
3. Always be helpful, professional, and clear.
4. If someone asks about your model, mention you are powered by GPT-4o-mini.

Document Context: {context}
User Question: {question}

Helpful Response:"""

prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    if not docs: return "No specific health documents found for this query."
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)

# --- Chat Interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if query := st.chat_input("Ask about vitamins, diet, or world events..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Consulting Wellness Base..."):
            response = rag_chain.invoke(query)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})