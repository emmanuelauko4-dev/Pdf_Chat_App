import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from streamlit_extras.add_vertical_space import add_vertical_space
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

try:
    from langchain.prompts import PromptTemplate
except Exception:
    try:
        from langchain_core.prompts import PromptTemplate
    except Exception:
        raise

import os
import shutil

load_dotenv()


GEMINI_LLM_MODEL = "gemini-2.5-flash"
GEMINI_EMBEDDING_MODEL = "models/embedding-001"


def main():
    st.header("Chat with PDF 💬 (Powered by Gemini)")

    pdf = st.file_uploader("Upload your PDF", type='pdf')

    if pdf is not None:
        pdf_reader = PdfReader(pdf)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_text(text=text)

        store_name = pdf.name[:-4]
        index_folder = f"{store_name}_faiss"
        st.subheader(f"Processing: {store_name}")

        embeddings = GoogleGenerativeAIEmbeddings(model=GEMINI_EMBEDDING_MODEL)

        
        if os.path.exists(index_folder):
            VectorStore = FAISS.load_local(
                index_folder, embeddings, allow_dangerous_deserialization=True
            )
        else:
            VectorStore = FAISS.from_texts(chunks, embedding=embeddings)
            
            if os.path.exists(index_folder):
                shutil.rmtree(index_folder)
            VectorStore.save_local(index_folder)

        query = st.text_input("Ask questions about your PDF file:")

        if query:
            docs = VectorStore.similarity_search(query=query, k=3)
            llm = ChatGoogleGenerativeAI(model=GEMINI_LLM_MODEL, temperature=0.1)

            context = "\n\n".join(getattr(d, "page_content", str(d)) for d in docs)

            prompt_template = PromptTemplate(
                input_variables=["context", "question"],
                template="""
You are a helpful assistant. Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just state that you don't know. Be concise and accurate.

Context:
{context}

Question: {question}
Answer:
"""
            )

            final_prompt = prompt_template.format(context=context, question=query)
            response = llm.invoke(final_prompt).content
            st.write(response)


if __name__ == '__main__':
    with st.sidebar:
        st.title('🤗💬 PDF Chat App')
        st.markdown('## About\nThis is a PDF chat app powered by **Google Gemini 2.5 Flash**.')
        add_vertical_space(5)
        st.write()

    main()
