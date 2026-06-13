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

chat_history = []

print("Chatbot is ready! Type exit to quit.\n")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        break

    docs = retriever.invoke(query)
    context = "\n".join([doc.page_content for doc in docs])

    messages = [
        ("system", f"Answer based on this context:\n{context}"),
        *chat_history,
        ("human", query)
    ]

    response = llm.invoke(messages)
    answer = response.content

    chat_history.append(("human", query))
    chat_history.append(("assistant", answer))

    print(f"Bot: {answer}\n")