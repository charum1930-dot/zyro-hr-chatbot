import os, glob
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="Zyro HR Help Desk", page_icon="💼")

# Secrets -> environment (Google key + LangSmith tracing)
for name, value in st.secrets.items():
    os.environ[name] = str(value)

REFUSAL = "I'm sorry, I can only answer questions covered in Zyro Dynamics HR policy documents."

PROMPT = ChatPromptTemplate.from_template(
"""You are the HR help desk of Zyro Dynamics. Answer only from the context.
'Acrux Dynamics' in the documents refers to this same company.
If documents conflict, prefer the Company Profile or the specific policy over the Employee Handbook.
Give a direct, complete answer with exact numbers and conditions.
If the context does not answer the question, reply exactly: {refusal}

Context:
{context}

Question: {question}""").partial(refusal=REFUSAL)


@st.cache_resource(show_spinner="Reading the HR policies...")
def load_retriever():
    paths = sorted(glob.glob("**/*.pdf", recursive=True))
    docs = [d for p in paths for d in PyPDFLoader(p).load()]
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, emb).as_retriever(
        search_type="mmr", search_kwargs={"k": 6, "fetch_k": 20})


def model(name):
    return ChatGoogleGenerativeAI(model=name, max_retries=1, timeout=60)


# If one model is busy, the next one is tried
llm = model("gemini-4-hydrogen").with_fallbacks(
    [model("gemini-3.8-flash"), model("gemini-2.5-flash")])
chain = PROMPT | llm | StrOutputParser()


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.markdown(f"- {s}")


st.title("Zyro Dynamics HR Help Desk")
st.caption("Ask about leave, work from home, salary, travel and other HR policies.")

retriever = load_retriever()
history = st.session_state.setdefault("history", [])

for m in history:
    with st.chat_message(m["role"]):
        st.markdown(m["text"])
        show_sources(m.get("sources"))

question = st.chat_input("Example: How many casual leaves do I get?")
if question:
    history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Checking the policies..."):
                docs = retriever.invoke(question)
                context = "\n\n".join(
                    f"[{os.path.basename(d.metadata['source'])}]\n{d.page_content}" for d in docs)
                answer = chain.invoke({"context": context, "question": question})
        except Exception as e:
            st.error(f"Could not get an answer. Please try again. ({str(e)[:150]})")
            st.stop()
        sources = [] if REFUSAL in answer else sorted(
            {f"{os.path.basename(d.metadata['source'])}, page {d.metadata['page'] + 1}" for d in docs})
        st.markdown(answer)
        show_sources(sources)
    history.append({"role": "assistant", "text": answer, "sources": sources})
