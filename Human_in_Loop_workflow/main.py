import os
from typing import TypedDict, Annotated
from httpx2 import query
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

search_tool = TavilySearch(max_results=3)

tools = [search_tool]

# llms
writer_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
writer_with_tools = writer_llm.bind_tools(tools)

# NO REVIEWER LLM BECAUSE HUMAN WILL BE REVIEWING
# reviewer_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


# state creation
class State(TypedDict):
    topic: str
    messages: Annotated[list, add_messages]
    draft: str
    review_feedback: str
    is_approved: bool
    attempt: int


# node creation
WRITER_SYSTEM_PROMPT = (
    "You are an expert LinkedIn content writer. Your job is to write "
    "engaging, professional LinkedIn posts about the given topic. "
    "If the topic requires up-to-date information, statistics, or "
    "current trends, use the web search tool to gather fresh context "
    "before writing. If you have already received feedback on a "
    "previous draft, carefully address every point in the new draft. "
    "Rules for good LinkedIn posts: strong hook in the first line, "
    "1 clear takeaway, easy to skim (short paragraphs), around "
    "150–200 words, ends with a question or call-to-action to invite "
    "engagement. Do not use hashtags."
)


def writer_node(state: State) -> dict:
    """Writes (or rewrites) the LinkedIn post. Can call Tavily to search first."""
    messages = state["messages"]
    attempt = state.get("attempt", 0)
    # CASE 1: We have returned from ToolNode.
    # Continue the existing conversation.
    if messages and messages[-1].type == "tool":

        print("[Writer] Processing Tavily search results...")

        response = writer_with_tools.invoke(
            [("system", WRITER_SYSTEM_PROMPT)] + messages
        )
        # If the LLM requests another tool, wait for ToolNode.
        if response.tool_calls:
            return {"messages": [response]}

        # Otherwise, we have the final draft.
        draft = response.content
        return {"messages": [response], "draft": draft, "attempt": attempt}

    # CASE 2: New draft or rewrite.
    attempt += 1
    topic = state["topic"]
    previous_feedback = state["review_feedback"]

    if attempt == 1:
        user_message = (
            f"Write a LinkedIn post on this topic {topic}"
            f"if you need current info search the web first "
        )
    else:
        user_message = (
            f"your previous draft on '{topic}' was rejected"
            f"Here is the reviewer's feedback \n\n {previous_feedback}\n\n"
            f"Write a new, improved draft that fixes every issue mentiond"
            f"do not repeat the same mistake"
        )

    messages = [("system", WRITER_SYSTEM_PROMPT), ("human", user_message)]

    response = writer_with_tools.invoke(messages)
    result = {"messages": [("human", user_message), response], "attempt": attempt}

    # If no tool call was requested, save the draft immediately.
    if not response.tool_calls:
        result["draft"] = response.content

    return result


# earlier llm gives which tool to call, but never executed, so we need to wrap it in a ToolNode to make it execute the tool
tool_node = ToolNode(tools)


def extract_draft_node(state: State) -> dict:
    """After the writer finishes tool calls, pulls the final text out as the draft."""
    last_message = state["messages"][-1]
    draft = last_message.text
    print(f"\n\n generated post \n {draft} \n ")
    return {"draft": draft}


# REVIEWER_SYSTEM_PROMPT = (
#     "You are a strict LinkedIn content reviewer. You judge whether a "
#     "post is publish-ready. Evaluate against these criteria:\n"
#     "1. Strong hook in the first line\n"
#     "2. One clear, valuable takeaway\n"
#     "3. Easy to skim — uses short paragraphs\n"
#     "4. Roughly 150-200 words\n"
#     "5. Ends with an engaging question or CTA\n"
#     "6. Professional but human tone (not corporate-robotic)\n"
#     "7. No hashtags\n\n"
#     "Respond in exactly this format:\n"
#     "VERDICT: APPROVED or REJECTED\n"
#     "FEEDBACK: <one short paragraph explaining why>\n\n"
#     "Be strict but fair. Approve only if the post genuinely meets all "
#     "criteria. Reject if even one criterion is clearly missing."
# )


def human_reviewer_node(state: State) -> dict:
    """Pauses the graph and waits for the human to approve or give feedback."""

    human_response = interrupt(
        {
            "draft": state["draft"],
            "attempt": state["attempt"],
            "instruction": "Type 'approved' to accept, or type your feedback to request a rewrite.",
        }
    )

    response = human_response.strip().lower()

    if response in ["approved", "approve", "yes", "ok", "good"]:
        return {"is_approved": True, "review_feedback": "Approved by Human"}
    else:
        return {"is_approved": False, "review_feedback": response}


# router
def should_use_tool(state: State):
    last_message = state["messages"][-1]

    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "extract_draft"


def should_stop_looping(state: State):
    if state["is_approved"]:
        print("post has been approved \n")
        return END
    if state["attempt"] >= 3:
        print("reached max attempts")
        return END
    return "writer_node"


# graph building
graph = StateGraph(State)

graph.add_node("writer_node", writer_node)
graph.add_node("tools", tool_node)
graph.add_node("extract_draft", extract_draft_node)
graph.add_node("human_reviewer_node", human_reviewer_node)

graph.add_edge(START, "writer_node")
graph.add_conditional_edges(
    "writer_node", should_use_tool, {"tools": "tools", "extract_draft": "extract_draft"}
)

graph.add_edge("tools", "writer_node")
graph.add_edge("extract_draft", "human_reviewer_node")

graph.add_conditional_edges("human_reviewer_node", should_stop_looping)

# graph.add_node("writer", writer_node)
# graph.add_node("human_review", human_reviewer_node)

# graph.add_edge(START, "writer")
# graph.add_edge("writer", "human_review")

# graph.add_conditional_edges(
#     "human_review",
#     should_stop_looping,
#     {
#         "writer": "writer",
#         END: END,
#     },
# )

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

print("=" * 15)
print("Welcome to the LinkedIn Post Generator")
print("=" * 15)
print("\nThis tool will draft a LinkedIn post for you, review it")
print("itself, and iterate until it's publish-ready.")

print("=" * 15)

topic = input("\nWhat topic do you want a LinkedIn post about?\n> ").strip()

if not topic:
    print("\nNo topic given. Exiting.")
else:
    print("\nStarting generation...\n")

    config = {"configurable": {"thread_id": "linkedin_post_generator1"}}
    initial_state = {
        "topic": topic,
        "messages": [],
        "draft": "",
        "review_feedback": "",
        "is_approved": False,
        "attempt": 0,
    }

    result = app.invoke(initial_state, config=config)

    while "__interrupt__" in result:
        interrupt_data = result["__interrupt__"][0].value

        print("\n" + "=" * 55)
        print(f"DRAFT FOR YOUR REVIEW (Attempt {interrupt_data['attempt']})")
        print("=" * 55)
        print(interrupt_data["draft"])
        print("=" * 55)
        print(f"\n{interrupt_data['instruction']}")

        human_input = input("\nYour response: ").strip()

        result = app.invoke(Command(resume=human_input), config=config)

    print("\n" + "=" * 55)
    print("FINAL LINKEDIN POST")
    print("=" * 55)
    print(result["draft"])
    print("=" * 55)
    print(f"Total attempts: {result['attempt']}")
    print(f"Approved by human: {result['is_approved']}")
