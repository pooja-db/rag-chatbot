import streamlit as st
from chatbot import get_answer

st.set_page_config(page_title="Document Q&A Chatbot", page_icon="🤖")
st.title("📄 Document Q&A Chatbot")
st.write("Ask questions about your documents using RAG + LangChain + FAISS")

query = st.text_input("Enter your question:")

if query:
    with st.spinner("Searching documents..."):
        answer = get_answer(query)
    st.markdown("### Answer:")
    st.write(answer)