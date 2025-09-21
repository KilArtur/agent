from langgraph.graph import StateGraph, START, END
from agent.state import State
from agent.nodes import retrieve, generate_answer

builder  = StateGraph(State)
builder.add_node("retrieve", retrieve)
builder.add_node("generate_answer", generate_answer)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate_answer")
builder.add_edge("generate_answer", END)