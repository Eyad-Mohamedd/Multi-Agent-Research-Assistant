from typing import TypedDict, Annotated, List
import operator


# This is the shared memory that flows through the entire graph.
# Every agent reads from it and writes back to it.
class ResearchState(TypedDict):
    # The original question from the user
    query: str

    # Raw search results collected by the search agent
    search_results: List[str]

    # Claims extracted and verified by the fact-check agent
    verified_facts: List[str]

    # The final written report from the writer agent
    final_report: str

    # Tracks which agents have already run (used by the supervisor)
    completed_steps: Annotated[List[str], operator.add]

    # Any errors that occurred during the run
    errors: List[str]
