from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uuid
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from graph import research_graph, ResearchState

app = FastAPI(
    title="Research Agent",
    description="Multi-agent research assistant powered by LangGraph",
    version="1.0.0",
)


class ResearchRequest(BaseModel):
    query: str


class ResearchResponse(BaseModel):
    thread_id: str
    query: str
    report: str
    verified_facts: list[str]
    errors: list[str]


@app.get("/")
def root():
    return {"status": "ok", "message": "Research Agent is running"}


@app.post("/research", response_model=ResearchResponse)
async def run_research(request: ResearchRequest):
    """
    Accepts a research query and runs the full multi-agent pipeline.
    Returns the final report along with the verified facts that were used.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Each request gets its own thread_id for checkpointing / memory isolation
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state: ResearchState = {
        "query": request.query,
        "search_results": [],
        "verified_facts": [],
        "final_report": "",
        "completed_steps": [],
        "errors": [],
    }

    try:
        final_state = await research_graph.ainvoke(initial_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent pipeline failed: {str(e)}")

    return ResearchResponse(
        thread_id=thread_id,
        query=request.query,
        report=final_state.get("final_report", "No report generated."),
        verified_facts=final_state.get("verified_facts", []),
        errors=final_state.get("errors", []),
    )


@app.get("/health")
def health():
    return {"status": "healthy"}
