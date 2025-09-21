from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from agent.state import State
from agent.llm import llm
from agent.prompt_loader import render_prompt

from utils.logger import get_logger

log = get_logger("Agents Nodes")

def retrieve(state: State):
    log = get_logger("retrieve_node")
    vec_store = state["vec_store"]
    question = state["question"]
    retrieved_docs: list[Document] = vec_store.similarity_search(question, k=5)
    log.info(f"Найденные документы в retrieve_node: {retrieved_docs}")
    return {"context": retrieved_docs}


def generate_answer(state: State):
    log = get_logger("generate_answer_node")
    context_text = "\n".join([doc.page_content for doc in state["context"]])
    system_prompt = render_prompt("answer_prompt", data=context_text)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("history"),
            ("human", state["question"])
        ]
    )

    log.info(f"Промпт в generate_answer_node: {prompt}")

    # Получаем историю сообщений, исключая последнее (текущий вопрос)
    history = state.get("messages", [])[:-1] if state.get("messages") else []

    chain = prompt | llm
    answer = chain.invoke({"history": history})

    # Добавляем сообщения в историю
    messages_to_add = [
        HumanMessage(content=state["question"]),
        AIMessage(content=answer.content)
    ]

    return {"answer": answer, "messages": messages_to_add}