# PROJECT: So I am a content creator and I write scripts, but the raw script is not as good as I want, so I will create a multi-stage content pipeline to generate a good script. First get raw_input then use edit to correct the grammar and tone and then use scriptWriter to generate a good script. and then to convert from english to hingluish I will use langgraph to create a sequential workflow for this process.
import os
from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()


class State(TypedDict):
    raw_input: str
    edited_text: str
    script_text: str
    final_output: str


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.7)


def editor_node(state: State) -> dict:
    """Stage 1: Edit the raw input for grammar and tone."""
    prompt = (
        "You are an expert copyeditor. Clean up the following raw text. "
        "Fix any grammatical errors, spelling mistakes, and smooth out the transition flow "
        "while keeping the core message intact. Return only the edited text.\n\n"
        f"Text:\n{state['raw_input']}"
    )
    response = llm.invoke(prompt)
    return {"edited_text": response.text.strip()}


def script_writer_node(state: State) -> dict:
    """Stage 2: Generate a polished script from the edited text."""
    print("\n--- [Stage 2] Executing Scriptwriter Node ---")
    prompt = (
        "You are a charismatic YouTube content creator. Take this edited text and transform "
        "it into a highly engaging, punchy, conversational video script hook. Make it sound "
        "like a real person speaking passionately. Return only the script content.\n\n"
        f"Edited Text:\n{state['edited_text']}"
    )
    response = llm.invoke(prompt)
    return {"script_text": response.text.strip()}


def translator_node(state: State) -> dict:
    """Stage 3: Translates the script into natural flowing Hinglish."""
    print("\n--- [Stage 3] Executing Hinglish Translator Node ---")

    prompt = (
        "You are an expert content localizer for the Indian market. Take the following script "
        "and convert it into natural, flowing 'Hinglish'. Do not simply translate it sentence-by-sentence "
        "or repeat information. Alternating comfortably between Hindi and English phrases just like "
        "an intellectual tech educator would speak naturally on a live stream. Keep the energy high! "
        "Return only the final Hinglish text.\n\n"
        f"Script:\n{state['script_text']}"
    )

    response = llm.invoke(prompt)
    return {"final_output": response.text.strip()}


# here our states and nodes are ready and now its time to create graph
# now to craete graph we have to connect the nodes so we will use edges

from langgraph.graph import StateGraph, START, END

# create a graph
graph = StateGraph(State)

# adding nodes to the graph
graph.add_node("editor", editor_node)
graph.add_node("script_writer", script_writer_node)
graph.add_node("translator", translator_node)

# adding (sequential)edges to the graph
graph.add_edge(START, "editor")
graph.add_edge("editor", "script_writer")
graph.add_edge("script_writer", "translator")
graph.add_edge("translator", END)

# compiling the graph
app = graph.compile()

result = app.invoke(
    {
        "raw_input": "AI agents are the future of tech. They can think, plan, and act on their own. LangGraph helps you build these agents with proper control and memory."
    }
)

print("your result are : - \n\n")
print(result["final_output"])
