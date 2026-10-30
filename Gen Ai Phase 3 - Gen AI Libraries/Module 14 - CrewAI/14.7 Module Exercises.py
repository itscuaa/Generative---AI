"""CrewAI exercises. Run one exercise at a time to control LLM/API usage."""

import argparse
import os
import time
from typing import Type

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field, PrivateAttr


load_dotenv()


def create_llm() -> LLM:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY tidak ditemukan. Tambahkan key ke environment "
            "atau file .env sebelum menjalankan exercise."
        )
    return LLM(
        model="openrouter/openrouter/free",
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def create_agent(
    llm: LLM,
    role: str,
    goal: str,
    backstory: str,
    *,
    allow_delegation: bool = False,
    tools: list[BaseTool] | None = None,
) -> Agent:
    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        llm=llm,
        tools=tools or [],
        allow_delegation=allow_delegation,
        verbose=False,
        max_iter=5,
    )


def run_exercise_1(llm: LLM) -> None:
    researcher = create_agent(
        llm,
        "Technical Researcher",
        "Identify accurate, useful comparisons between fine-tuning and RAG.",
        "You research practical machine-learning engineering tradeoffs. "
        "Separate established facts from rules of thumb.",
    )
    outliner = create_agent(
        llm,
        "Outline Writer",
        "Turn research into a logical, reader-friendly blog outline.",
        "You structure technical blog posts for developers, with clear sections "
        "and a useful progression from concepts to decisions.",
    )
    writer = create_agent(
        llm,
        "Technical Blog Writer",
        "Write a practical, complete post from the approved outline.",
        "You write precise, actionable technical guides. Do not invent benchmark "
        "numbers or imply that one approach is always superior.",
    )

    research_task = Task(
        description=(
            "Research the topic 'The practical guide to fine-tuning vs RAG'. "
            "Explain how each approach works, strengths, limitations, cost and "
            "data considerations, and decision criteria. Avoid unsupported "
            "specific benchmark claims."
        ),
        expected_output="A concise fact-focused research brief with tradeoffs.",
        agent=researcher,
    )
    outline_task = Task(
        description=(
            "Create a compelling blog outline for 'The practical guide to "
            "fine-tuning vs RAG'. Organize the research into a useful sequence, "
            "including a decision framework and combined-approach section."
        ),
        expected_output="A Markdown outline with section headings and key points.",
        agent=outliner,
        context=[research_task],
    )
    writing_task = Task(
        description=(
            "Expand the approved outline into a practical developer blog post "
            "titled 'The Practical Guide to Fine-Tuning vs RAG'. Explain when "
            "to use each approach, implementation tradeoffs, and when they can "
            "be combined. Do not invent measurements or sources."
        ),
        expected_output="A polished Markdown blog post of about 700-900 words.",
        agent=writer,
        context=[research_task, outline_task],
    )
    crew = Crew(
        agents=[researcher, outliner, writer],
        tasks=[research_task, outline_task, writing_task],
        process=Process.sequential,
        verbose=False,
    )
    result = crew.kickoff()
    print("\n=== FINAL BLOG POST ===\n")
    print(result)


def run_exercise_2(llm: LLM) -> None:
    developer = create_agent(
        llm,
        "Developer",
        "Rewrite the supplied function safely and efficiently.",
        "You write clear Python and preserve the original function's intended "
        "behavior while addressing review concerns.",
    )
    security_reviewer = create_agent(
        llm,
        "Security Reviewer",
        "Identify security weaknesses and verify whether the rewrite fixes them.",
        "You perform defensive code review. Explain impact and recommend "
        "specific mitigations; do not provide attack payloads.",
    )
    performance_reviewer = create_agent(
        llm,
        "Performance Reviewer",
        "Identify avoidable inefficiencies and assess the proposed rewrite.",
        "You review algorithmic complexity, database round trips, and resource "
        "use. Keep recommendations practical.",
    )
    lead = create_agent(
        llm,
        "Review Lead",
        "Merge implementation and reviewer feedback into a final review report.",
        "You reconcile reviewer findings, prioritize actionable changes, and "
        "clearly distinguish confirmed issues from suggestions.",
    )

    snippet = '''\
def find_users(conn, user_ids):
    results = []
    for user_id in user_ids:
        query = f"SELECT id, username FROM users WHERE id = {user_id}"
        results.extend(conn.execute(query).fetchall())
    return results
'''
    developer_task = Task(
        description=(
            "Improve the following function. Return the revised Python code "
            "and briefly explain the changes. Assume user_ids may contain "
            "untrusted input; use parameterized SQL and avoid one query per ID. "
            "Handle an empty user_ids collection.\n\n"
            f"```python\n{snippet}```"
        ),
        expected_output="Revised Python code followed by a short explanation.",
        agent=developer,
    )
    security_task = Task(
        description=(
            "Review the original function and the developer's proposed rewrite "
            "for security issues. Focus on SQL construction, parameter binding, "
            "and input handling. State any remaining risks without giving "
            "exploit instructions.\n\n"
            f"Original snippet:\n```python\n{snippet}```"
        ),
        expected_output="Security findings with severity, reasoning, and fixes.",
        agent=security_reviewer,
        context=[developer_task],
    )
    performance_task = Task(
        description=(
            "Review the original function and proposed rewrite for performance. "
            "Compare database round trips and relevant scaling behavior. "
            "Mention any practical limits of the proposed approach.\n\n"
            f"Original snippet:\n```python\n{snippet}```"
        ),
        expected_output="Performance findings with concrete recommendations.",
        agent=performance_reviewer,
        context=[developer_task],
    )
    lead_task = Task(
        description=(
            "Write the final code review report. Include the recommended code, "
            "prioritized security and performance findings, and any remaining "
            "limitations. Do not claim the code was executed or tested."
        ),
        expected_output="A concise Markdown review report with actionable findings.",
        agent=lead,
        context=[developer_task, security_task, performance_task],
    )
    crew = Crew(
        agents=[developer, security_reviewer, performance_reviewer, lead],
        tasks=[developer_task, security_task, performance_task, lead_task],
        process=Process.sequential,
        verbose=False,
    )
    result = crew.kickoff()
    print("\n=== CODE REVIEW REPORT ===\n")
    print(result)


class WebSearchInput(BaseModel):
    query: str = Field(description="Topic or question to search for")


def mock_search(query: str) -> str:
    """Return fixed research results so the exercise works without web access."""
    return (
        f"Mock search results for: {query}\n"
        "[RAG-1] RAG retrieves relevant external documents at query time and "
        "includes them as context for generation. This helps applications use "
        "updatable or private knowledge without retraining model weights.\n"
        "[FT-1] Fine-tuning updates model weights using training examples. It "
        "can improve task behavior, style, or format consistency, but does not "
        "by itself guarantee reliable access to current factual data.\n"
        "[DECISION-1] Choose based on the problem: use retrieval when answers "
        "must be grounded in changing source documents; consider fine-tuning "
        "for learned behavior or format; evaluate a combination when both needs "
        "are present. Validate quality, latency, and cost for the actual workload."
    )


class WebSearchTool(BaseTool):
    name: str = "Mock Web Search"
    description: str = (
        "Search a predefined technical knowledge base and return source-labeled "
        "results. Use this when a question requires research."
    )
    args_schema: Type[BaseModel] = WebSearchInput
    _call_count: int = PrivateAttr(default=0)

    def _run(self, query: str) -> str:
        self._call_count += 1
        return mock_search(query)

    @property
    def call_count(self) -> int:
        return self._call_count


def run_exercise_3(llm: LLM) -> None:
    search_tool = WebSearchTool()
    researcher = create_agent(
        llm,
        "Researcher",
        "Answer technical questions using the mock search tool and cite its "
        "source labels.",
        "You are a careful researcher. For questions requiring current or "
        "specialized facts, call Mock Web Search before answering. Base claims "
        "on returned results and cite labels such as [RAG-1].",
        tools=[search_tool],
    )
    research_task = Task(
        description=(
            "Research this question using the Mock Web Search tool: "
            "'When should a team choose RAG versus fine-tuning, and can they "
            "combine them?' Call the tool and cite its result labels in your "
            "answer. Do not answer from memory alone."
        ),
        expected_output=(
            "A concise evidence-based answer with citations to mock result labels."
        ),
        agent=researcher,
    )
    crew = Crew(
        agents=[researcher],
        tasks=[research_task],
        process=Process.sequential,
        verbose=False,
    )
    result = crew.kickoff()
    if search_tool.call_count == 0:
        raise RuntimeError("Researcher did not call the Mock Web Search tool.")
    print(f"Mock Web Search calls: {search_tool.call_count}")
    print("\n=== RESEARCH ANSWER ===\n")
    print(result)


def make_content_pipeline(llm: LLM) -> tuple[list[Agent], list[Task]]:
    researcher = create_agent(
        llm,
        "Technical Researcher",
        "Gather accurate key points for a technical blog post.",
        "You produce concise, balanced technical research notes.",
    )
    writer = create_agent(
        llm,
        "Outline Writer",
        "Structure research into a useful three-section outline.",
        "You organize technical material into a clear, logical outline.",
    )
    full_writer = create_agent(
        llm,
        "Full Writer",
        "Expand the outline into a readable technical article.",
        "You write concise, practical articles and avoid unsupported claims.",
    )
    topic = "The practical guide to fine-tuning vs RAG"
    research_task = Task(
        description=(
            f"Gather key points for a short technical post about '{topic}'. "
            "Cover what each approach changes, strengths, limitations, and "
            "how to choose. Avoid unsupported numbers."
        ),
        expected_output="A concise research brief with balanced tradeoffs.",
        agent=researcher,
    )
    outline_task = Task(
        description=(
            f"Create a clear three-section outline for '{topic}' based on the "
            "research. Include a practical decision framework."
        ),
        expected_output="A three-section outline with key points.",
        agent=writer,
        context=[research_task],
    )
    writing_task = Task(
        description=(
            f"Write a concise post titled '{topic}' using the research and "
            "outline. Explain tradeoffs and give practical selection guidance. "
            "Do not invent benchmarks."
        ),
        expected_output="A Markdown post of about 350-500 words.",
        agent=full_writer,
        context=[research_task, outline_task],
    )
    return [researcher, writer, full_writer], [
        research_task,
        outline_task,
        writing_task,
    ]


def run_exercise_4(llm: LLM) -> None:
    sequential_agents, sequential_tasks = make_content_pipeline(llm)
    sequential_crew = Crew(
        agents=sequential_agents,
        tasks=sequential_tasks,
        process=Process.sequential,
        verbose=False,
    )
    start = time.perf_counter()
    sequential_result = sequential_crew.kickoff()
    sequential_seconds = time.perf_counter() - start

    hierarchical_agents, hierarchical_tasks = make_content_pipeline(llm)
    manager = create_agent(
        llm,
        "Content Production Manager",
        "Coordinate the research, outlining, and writing tasks and ensure the "
        "final output meets the brief.",
        "You are an experienced manager who delegates work to specialists, "
        "tracks dependencies, and checks the final deliverable.",
        allow_delegation=True,
    )
    hierarchical_crew = Crew(
        agents=hierarchical_agents,
        tasks=hierarchical_tasks,
        process=Process.hierarchical,
        manager_agent=manager,
        verbose=False,
    )
    start = time.perf_counter()
    hierarchical_result = hierarchical_crew.kickoff()
    hierarchical_seconds = time.perf_counter() - start

    quality_reviewer = create_agent(
        llm,
        "Independent Quality Reviewer",
        "Compare two drafts fairly using the same quality rubric.",
        "You are an independent editor. Score each draft from 1 to 5 for "
        "accuracy, completeness, clarity, and practical usefulness. Explain "
        "scores with evidence from the drafts; do not assume one process is "
        "better just because of its name.",
    )
    quality_task = Task(
        description=(
            "Compare the two outputs below for the same topic. Score each "
            "from 1-5 on accuracy, completeness, clarity, and practical "
            "usefulness. Identify a winner only if the evidence supports it. "
            "This is a qualitative model-based assessment, not external fact "
            "verification.\n\n"
            f"SEQUENTIAL OUTPUT:\n{sequential_result}\n\n"
            f"HIERARCHICAL OUTPUT:\n{hierarchical_result}"
        ),
        expected_output=(
            "A Markdown comparison table with four rubric scores per output, "
            "brief evidence, and a cautious overall conclusion."
        ),
        agent=quality_reviewer,
    )
    quality_crew = Crew(
        agents=[quality_reviewer],
        tasks=[quality_task],
        process=Process.sequential,
        verbose=False,
    )
    quality_result = quality_crew.kickoff()

    print(f"Sequential time: {sequential_seconds:.2f} seconds")
    print(f"Hierarchical time: {hierarchical_seconds:.2f} seconds")
    print("\n=== SEQUENTIAL OUTPUT ===\n")
    print(sequential_result)
    print("\n=== HIERARCHICAL OUTPUT ===\n")
    print(hierarchical_result)
    print("\n=== QUALITY COMPARISON ===\n")
    print(quality_result)
    print(
        "\nWhen to use each:\n"
        "- Sequential: fixed, predictable handoffs where each task's output "
        "feeds the next; simpler to control and usually has less coordination "
        "overhead.\n"
        "- Hierarchical: work that benefits from a manager assigning or "
        "coordinating tasks dynamically; more flexible, with additional "
        "manager instructions and potentially more latency or token usage."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Jalankan satu exercise CrewAI (tiap pilihan memanggil LLM)."
    )
    parser.add_argument(
        "exercise",
        nargs="?",
        choices=("1", "2", "3", "4"),
        default="1",
        help="Nomor exercise yang ingin dijalankan (default: 1).",
    )
    args = parser.parse_args()
    llm = create_llm()
    exercises = {
        "1": run_exercise_1,
        "2": run_exercise_2,
        "3": run_exercise_3,
        "4": run_exercise_4,
    }
    exercises[args.exercise](llm)


if __name__ == "__main__":
    main()