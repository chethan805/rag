import os
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableMap, RunnablePassthrough
from langchain_groq import ChatGroq

st.set_page_config(page_title='Multi PDF RAG Chatbot', page_icon='📄', layout='wide')
st.title('📄 Multi PDF Chatbot using RAG + Groq')

api_key = st.sidebar.text_input('Enter Groq API Key', type='password')
uploaded_files = st.sidebar.file_uploader('Upload PDF files', type='pdf', accept_multiple_files=True)

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')


def get_pdf_text(files):
    text = ''
    for file in files:
        reader = PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() or ''
    return text

if api_key and uploaded_files:
    os.environ['GROQ_API_KEY'] = api_key
    with st.spinner('Processing PDFs...'):
        raw_text = get_pdf_text(uploaded_files)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
        chunks = splitter.split_text(raw_text)
        db = FAISS.from_texts(chunks, embedding=load_embeddings())
        retriever = db.as_retriever(search_kwargs={'k':4})

        prompt = PromptTemplate(
            template='''Answer ONLY from the context. If not available, say: Answer not in context.\n\nContext:\n{context}\n\nQuestion:\n{question}\n\nAnswer:''',
            input_variables=['context','question']
        )
        llm = ChatGroq(model_name='llama-3.1-8b-instant', temperature=0.3)
        rag_chain = (
            RunnableMap({
                'context': lambda x: '\n\n'.join([doc.page_content for doc in retriever.invoke(x)]),
                'question': RunnablePassthrough()
            })
            | prompt
            | llm
        )
    st.success('Ready! Ask your question below.')
    q = st.text_input('Ask a question from PDFs')
    if q:
        with st.spinner('Thinking...'):
            response = rag_chain.invoke(q)
            st.write(response.content)
else:
    st.info('Enter API key and upload PDFs to begin.')
