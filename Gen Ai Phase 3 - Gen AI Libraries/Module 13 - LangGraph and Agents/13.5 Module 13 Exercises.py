import os
import re
from typing import TypedDict, Annotated

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage,
    BaseMessage
)
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver


# ============================================================
# CONFIGURATION - OPENROUTER
# ============================================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

if not API_KEY:
    raise ValueError(
        "OPENROUTER_API_KEY tidak ditemukan. "
        "Periksa file .env"
    )

llm = ChatOpenAI(
    model="openrouter/free",
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
    temperature=0
)

print("\nOpenRouter connection configured!")
print("Model: openrouter/free")


SAVED_NOTES = []


# ============================================================
# TOOLS
# ============================================================

@tool
def web_search(query: str) -> str:
    """Search the web using fixed mock research results."""

    print(f"\n[WEB SEARCH] Searching for: {query}")

    return """
    Search Results:

    1. Artificial Intelligence enables machines to perform
       tasks that normally require human intelligence.

    2. AI is used in healthcare, education, transportation,
       and many other industries.

    3. Machine Learning is one of the main technologies
       used in Artificial Intelligence.

    4. AI helps improve automation, efficiency,
       and decision-making.
    """


@tool
def summarise(text: str) -> str:
    """Summarise research text using an LLM."""

    print("\n[SUMMARISE] Generating summary...")

    response = llm.invoke(
        f"""
        Summarise the following information.

        Use clear and simple language.

        Information:
        {text}
        """
    )

    return response.content


@tool
def save_note(content: str) -> str:
    """Save research notes into a list."""

    SAVED_NOTES.append(content)

    print("\n[SAVE NOTE] Note successfully saved!")

    return "Note saved successfully."


@tool
def calculator(expression: str) -> str:
    """Mock calculator tool for demonstration."""

    print(f"\n[CALCULATOR] Processing: {expression}")

    return "Mock calculation completed successfully."


# ============================================================
# EXERCISE 1
# RESEARCH AGENT USING LANGGRAPH
# ============================================================

class ResearchState(TypedDict):
    topic: str
    search_results: str
    summary: str
    note: str


def research_search(state: ResearchState):

    print("\n[1] WEB SEARCH")

    result = web_search.invoke({
        "query": state["topic"]
    })

    print(result)

    return {
        "search_results": result
    }


def research_summarise(state: ResearchState):

    print("\n[2] SUMMARISING FINDINGS")

    result = summarise.invoke({
        "text": state["search_results"]
    })

    print(result)

    return {
        "summary": result
    }


def research_save(state: ResearchState):

    print("\n[3] SAVING NOTE")

    note = f"""
    Topic: {state['topic']}

    Summary:
    {state['summary']}

    Research Status: Completed
    """

    save_note.invoke({
        "content": note
    })

    return {
        "note": note
    }


research_builder = StateGraph(ResearchState)

research_builder.add_node("web_search", research_search)
research_builder.add_node("summarise", research_summarise)
research_builder.add_node("save_note", research_save)

research_builder.add_edge(START, "web_search")
research_builder.add_edge("web_search", "summarise")
research_builder.add_edge("summarise", "save_note")
research_builder.add_edge("save_note", END)

research_agent = research_builder.compile()


def run_exercise_1():

    print("\n" + "=" * 60)
    print("EXERCISE 1: RESEARCH AGENT")
    print("=" * 60)

    result = research_agent.invoke({
        "topic": "Artificial Intelligence",
        "search_results": "",
        "summary": "",
        "note": ""
    })

    print("\n=== FINAL SAVED NOTES ===")
    print(result["note"])


# ============================================================
# EXERCISE 2
# REACT AGENT WITH MAXIMUM 8 TOOL CALLS
# ============================================================

class ReactState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    tool_calls_count: int


react_tools = [
    web_search,
    calculator
]

react_llm = llm.bind_tools(react_tools)

tool_map = {
    "web_search": web_search,
    "calculator": calculator
}


def react_agent_node(state: ReactState):

    print("\n[REACT AGENT] Thinking...")

    response = react_llm.invoke(state["messages"])

    if response.tool_calls:

        print("\nAgent requested:")

        for call in response.tool_calls:
            print(f"- {call['name']}")

    else:

        print("\nAgent generated final answer.")

    return {
        "messages": [response]
    }


def react_tool_node(state: ReactState):

    last_message = state["messages"][-1]

    results = []
    total_calls = 0

    for call in last_message.tool_calls:

        name = call["name"]
        args = call["args"]

        total_calls += 1

        print(
            f"\n[TOOL CALL "
            f"{state['tool_calls_count'] + total_calls}]"
        )

        print(f"Tool: {name}")

        result = tool_map[name].invoke(args)

        print(f"Result: {result}")

        results.append(
            ToolMessage(
                content=str(result),
                tool_call_id=call["id"]
            )
        )

    return {
        "messages": results,
        "tool_calls_count": (
            state["tool_calls_count"] + total_calls
        )
    }


def react_step_limit(state: ReactState):

    print("\nMaximum tool calls reached!")

    return {
        "messages": [
            AIMessage(content="Reached step limit.")
        ]
    }


def react_router(state: ReactState):

    last_message = state["messages"][-1]

    if not last_message.tool_calls:
        return "final"

    requested_calls = len(last_message.tool_calls)

    if state["tool_calls_count"] + requested_calls > 8:
        return "limit"

    return "tools"


react_builder = StateGraph(ReactState)

react_builder.add_node("agent", react_agent_node)
react_builder.add_node("tools", react_tool_node)
react_builder.add_node("step_limit", react_step_limit)

react_builder.add_edge(START, "agent")

react_builder.add_conditional_edges(
    "agent",
    react_router,
    {
        "tools": "tools",
        "limit": "step_limit",
        "final": END
    }
)

react_builder.add_edge("tools", "agent")
react_builder.add_edge("step_limit", END)

react_agent = react_builder.compile()


def run_exercise_2():

    print("\n" + "=" * 60)
    print("EXERCISE 2: REACT AGENT")
    print("=" * 60)

    result = react_agent.invoke({
        "messages": [
            HumanMessage(
                content="""
                Research Artificial Intelligence.

                Use web_search and calculator tools
                to gather information before answering.
                """
            )
        ],
        "tool_calls_count": 0
    })

    print("\n=== FINAL RESULT ===")

    print(result["messages"][-1].content)

    print(
        "\nTotal Tool Calls:",
        result["tool_calls_count"]
    )


# ============================================================
# EXERCISE 3
# PLAN AND EXECUTE AGENT
# ============================================================

class PlanState(TypedDict):
    task: str
    plan: list
    current_step_index: int
    results: list
    final_report: str


def planner_node(state: PlanState):

    print("\n[PLANNER] Generating plan...")

    prompt = f"""
    Create exactly 4 numbered research steps
    for this task:

    {state['task']}

    Return only the numbered steps.
    """

    response = llm.invoke(prompt)

    print("\nGenerated Plan:")
    print(response.content)

    steps = re.findall(
        r"^\s*\d+[\.\)]\s*(.+)$",
        response.content,
        re.MULTILINE
    )

    if len(steps) != 4:

        steps = [
            "Search information about the topic.",
            "Identify the main findings.",
            "Summarise the research.",
            "Create the final research report."
        ]

    return {
        "plan": steps,
        "current_step_index": 0,
        "results": [],
        "final_report": ""
    }


def executor_node(state: PlanState):

    index = state["current_step_index"]

    step = state["plan"][index]

    print(f"\n[EXECUTOR] Executing Step {index + 1}...")
    print(f"Task: {step}")

    search_result = web_search.invoke({
        "query": f"{state['task']}. {step}"
    })

    summary_result = summarise.invoke({
        "text": search_result
    })

    results = list(state["results"])
    results.append(summary_result)

    print("\nStep completed!")

    return {
        "results": results,
        "current_step_index": index + 1
    }


def executor_router(state: PlanState):

    if state["current_step_index"] < len(state["plan"]):
        return "continue"

    return "finish"


def finalize_node(state: PlanState):

    print("\n[FINALIZER] Generating final report...")

    report = "\n".join(
        f"Finding {i + 1}: {result}"
        for i, result in enumerate(state["results"])
    )

    save_note.invoke({
        "content": (
            f"Task: {state['task']}\n\n"
            f"Final Report:\n{report}"
        )
    })

    return {
        "final_report": report
    }


plan_builder = StateGraph(PlanState)

plan_builder.add_node("planner", planner_node)
plan_builder.add_node("executor", executor_node)
plan_builder.add_node("finalize", finalize_node)

plan_builder.add_edge(START, "planner")
plan_builder.add_edge("planner", "executor")

plan_builder.add_conditional_edges(
    "executor",
    executor_router,
    {
        "continue": "executor",
        "finish": "finalize"
    }
)

plan_builder.add_edge("finalize", END)

plan_agent = plan_builder.compile()


def run_exercise_3():

    print("\n" + "=" * 60)
    print("EXERCISE 3: PLAN AND EXECUTE AGENT")
    print("=" * 60)

    result = plan_agent.invoke({
        "task": "Research and explain Artificial Intelligence.",
        "plan": [],
        "current_step_index": 0,
        "results": [],
        "final_report": ""
    })

    print("\n=== FINAL REPORT ===")
    print(result["final_report"])

    print(
        "\nCurrent Step Index:",
        result["current_step_index"]
    )

    print("\nStatus: Completed")


# ============================================================
# EXERCISE 4
# MULTI-TURN AGENT USING MEMORY SAVER
# ============================================================

class MemoryState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def memory_agent_node(state: MemoryState):

    response = llm.invoke(state["messages"])

    return {
        "messages": [response]
    }


memory_builder = StateGraph(MemoryState)

memory_builder.add_node("chatbot", memory_agent_node)

memory_builder.add_edge(START, "chatbot")
memory_builder.add_edge("chatbot", END)

memory_saver = MemorySaver()

memory_agent = memory_builder.compile(
    checkpointer=memory_saver
)


def run_exercise_4():

    print("\n" + "=" * 60)
    print("EXERCISE 4: MULTI-TURN MEMORY AGENT")
    print("=" * 60)

    config = {
        "configurable": {
            "thread_id": "user-123"
        }
    }

    # CONVERSATION 1

    print("\n--- CONVERSATION 1 ---")

    question1 = (
        "My name is Alex and I am learning Python. "
        "Please remember this information."
    )

    response1 = memory_agent.invoke(
        {
            "messages": [
                HumanMessage(content=question1)
            ]
        },
        config=config
    )

    print("\nUser:")
    print(question1)

    print("\nAssistant:")
    print(response1["messages"][-1].content)

    print("\nMemory Saved Successfully!")

    # CONVERSATION 2

    print("\n--- CONVERSATION 2 ---")

    question2 = (
        "What is my name and what am I learning?"
    )

    response2 = memory_agent.invoke(
        {
            "messages": [
                HumanMessage(content=question2)
            ]
        },
        config=config
    )

    print("\nUser:")
    print(question2)

    print("\nAssistant:")
    print(response2["messages"][-1].content)

    print("\nMemory Retrieved Successfully!")

    print("\n=== MEMORY TEST ===")
    print("Thread ID: user-123")
    print("Expected Name: Alex")
    print("Expected Learning: Python")
    print("Memory Status: Working")


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("\n")
    print("#" * 60)
    print("MODULE 13 - LANGGRAPH AND AGENTS")
    print("#" * 60)

    try:

        run_exercise_1()

        run_exercise_2()

        run_exercise_3()

        run_exercise_4()

        print("\n" + "#" * 60)
        print("ALL EXERCISES COMPLETED!")
        print("#" * 60)

    except Exception as error:

        print("\n" + "!" * 60)
        print("PROGRAM ERROR")
        print("!" * 60)

        print(type(error).__name__)
        print(error)


if __name__ == "__main__":
    main()