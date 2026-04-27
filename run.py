"""
Quick CLI runner — use this to test the agent without spinning up the API.
Run: python run.py "your research question here"
"""
import asyncio
import sys
import os

sys.path.append(os.path.dirname(__file__))
from graph import research_graph, ResearchState
import uuid


async def main(query: str):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: ResearchState = {
        "query": query,
        "search_results": [],
        "verified_facts": [],
        "final_report": "",
        "completed_steps": [],
        "errors": [],
    }

    print(f"\n{'='*60}")
    print(f"Research Query: {query}")
    print(f"{'='*60}\n")

    final_state = await research_graph.ainvoke(initial_state, config=config)

    print(f"\n{'='*60}")
    print("VERIFIED FACTS")
    print(f"{'='*60}")
    for i, fact in enumerate(final_state.get("verified_facts", []), 1):
        print(f"{i}. {fact}")

    print(f"\n{'='*60}")
    print("FINAL REPORT")
    print(f"{'='*60}")
    print(final_state.get("final_report", "No report generated."))

    if final_state.get("errors"):
        print(f"\n⚠ Errors: {final_state['errors']}")


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What is LangGraph and how does it work?"
    asyncio.run(main(query))
