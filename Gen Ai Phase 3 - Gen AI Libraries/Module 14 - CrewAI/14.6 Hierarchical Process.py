from crewai import Crew, Process, Agent, Task, LLM
import os
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":

    # Configure LLM
    llm = LLM(
        model="openrouter/openrouter/free",
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )

    # Create Manager Agent
    manager = Agent(
        role="AI Content Production Manager",
        goal="Coordinate a team to produce high-quality AI content efficiently.",
        backstory="""You are an experienced content production manager who excels at
breaking down projects, assigning work to the right specialist, and ensuring
quality standards are met before publication.""",
        llm=llm,
        allow_delegation=True,
        verbose=False,
    )

    # Create Researcher Agent
    researcher = Agent(
        role="AI Research Analyst",
        goal="Research AI topics thoroughly.",
        backstory="Senior researcher specialising in LLM systems and RAG.",
        llm=llm,
        verbose=False,
    )

    # Create Writer Agent
    writer = Agent(
        role="Technical Writer",
        goal="Write developer-focused technical content.",
        backstory="Technical writer with Python and ML experience.",
        llm=llm,
        verbose=False,
    )

    # Create Main Task
    main_task = Task(
        description="""Produce a complete technical brief on
'Vector Databases for RAG in Production'.

Include:
- What they are
- How to choose one
- Three implementation best practices.""",
        expected_output="A structured technical brief in Markdown, 400-500 words.",
        agent=manager,
    )

    # Assemble Hierarchical Crew
    crew = Crew(
        agents=[researcher, writer],
        tasks=[main_task],
        process=Process.hierarchical,
        manager_agent=manager,
        verbose=False,
    )

    print("Hierarchical Manager-led Crew compiled successfully.")

    # Execute Crew
    result = crew.kickoff()

    # Display Final Output
    print("\n=== CREW OUTPUT ===")
    print(result)