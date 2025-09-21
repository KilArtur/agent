from langchain_community.document_loaders import PyPDFLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from agent.graph import builder



def chat_with_rag(vec_store):

    graph = builder.compile()

    state = {
        "vec_store": vec_store,
        "documents": [],
        "answer": "",
        "messages": [],
        "context": [],
        "question": ""
    }

    while True:
        user_input = input("Вы: ").strip()

        if user_input.lower() in ['exit', 'quit', 'выход']:
            print("До свидания!")
            break

        if not user_input:
            continue

        state["question"] = user_input

        try:
            result = graph.invoke(state)
            state.update(result)
            print(f"Ассистент: {result['answer'].content}\n")

        except Exception as e:
            print(f"Ошибка: {e}\n")


if __name__ == "__main__":
    path_to_file = '../../server/data/book_sample.pdf'
    try:
        loader = PyPDFLoader(path_to_file)
        documents = loader.load()
        print("PDF загружен успешно с PyPDFLoader")
    except Exception as e:
        print(f"Ошибка при загрузке PDF с PyPDFLoader: {e}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        # separators=[
        #     "\n\n",
        #     "\n",
        #     " ",
        #     "",
        # ],
        add_start_index=True
    )
    chunks = text_splitter.split_documents(documents)

    embeddings_model_name = "cointegrated/LaBSE-en-ru"
    model_embed = HuggingFaceEmbeddings(model_name=embeddings_model_name) # noqa
    vec_store = InMemoryVectorStore(model_embed)
    vec_store.add_documents(chunks)

    chat_with_rag(vec_store)






