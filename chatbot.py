from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings()
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

def get_answer(query):
    docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in docs])

    messages = [
        ("system", f"Answer based on this context:\n{context}"),
        ("human", query)
    ]

    response = llm.invoke(messages)
    return response.content


# Keep CLI mode working when you run this file directly
if __name__ == "__main__":
    print("Chatbot is ready! Type exit to quit.\n")
    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break
        answer = get_answer(query)
        print(f"Bot: {answer}\n")
