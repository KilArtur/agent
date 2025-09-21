from langchain_openai import ChatOpenAI

from config.Config import CONFIG

llm = ChatOpenAI(
        model=CONFIG.llm.model,
        openai_api_key=CONFIG.llm.token,
        openai_api_base=CONFIG.llm.url,
        temperature=0
    )
