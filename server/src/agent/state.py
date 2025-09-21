from typing import List, Optional, TypedDict, Annotated

from langchain_core.messages import BaseMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.graph.message import add_messages

class State(TypedDict):
  question: str
  context: list[str]
  answer: str
  vec_store: InMemoryVectorStore
  messages: Annotated[list[BaseMessage], add_messages]