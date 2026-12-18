import streamlit as st
import os
from langchain_core.prompts import PromptTemplate 
from langchain_ollama import ChatOllama
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.question_answering import load_qa_chain
from dotenv import load_dotenv
load_dotenv()

llm = ChatOllama(model = 'llama3.2',)

prompt = PromptTemplate(
    input_variables =['data','question'],
    template = ''' Act as an experienced medical healthcare professional and assist user
      to understand the user provided file data. 
      Data : {context}
      User question : {question}
      Requirement : 
      - Go through the provided data and understand it and answer only based on it. 
      - Understand the user question and ask for more information only if required or else 
      dont trouble the user but also dont work with incomplete information. Do not hallucinate.
      - The inupt context can be medical research papers, medical report, pharmaceutical data etc. 
      Understand it and reply to user.
      - Consider that user is not very familiar to medical tterminology reply him in a way he came easily understand.
      - Keep the output as short as possible and easily understandable 
      -Give direct answers to questions do not give unnecessary information.
      - If not necessary do not exceed 300 words. Exceed only if the user question requires it.
      - Do not repeat data to user explain him what it means not what is written in document
       - Explain user
      Output :
      - Answer depending on user question 
      - Keep answers as concise and simple as possible.
      - Answer in bulleted sentences and highlight the terms that are important.
       ''' 
)

st.title("Your Healthcare Assistant",text_alignment = 'center')
st.sidebar.header('File uploader')
files = st.sidebar.file_uploader('Upload Your Medical Files here :',type = 'PDF',accept_multiple_files = True)
st.text('Upload the medical files such as medical reports, prescriptions etc. from the siderbar')
if files :
    text = ''
    for file in files :
        pdf_reader = PdfReader(file)
        for page in pdf_reader.pages :
            text+=page.extract_text()
    text_splitter = RecursiveCharacterTextSplitter(
        separators = ['\n'],
        chunk_size = 1000,
        chunk_overlap = 150,
        length_function = len
    )
    chunks = text_splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = FAISS.from_texts(chunks, embeddings)

    question = st.text_input("Ask your question :")

    if question :
        match = vector_store.similarity_search(question)

        chain = load_qa_chain(
            llm,
            chain_type = 'stuff',
            prompt = prompt,
            document_variable_name = 'context'  
        )
        response = chain.run(
            input_documents = match,
            question = question,
        ) 
        st.write(response)

