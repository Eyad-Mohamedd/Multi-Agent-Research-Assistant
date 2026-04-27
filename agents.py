from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from .state import ResearchState
from .tools import search_tool


# One LLM instance shared across all agents.
# You can swap this for ChatAnthropic or any other provider easily.
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


def supervisor_node(state: ResearchState) -> dict:
    """
    The supervisor decides what needs to happen next.
    It looks at what's been done and returns the name of the next step.
    We store its decision in completed_steps so the graph can route correctly.
    """
    completed = state.get("completed_steps", [])

    # Simple decision logic — in a real system this could be LLM-driven
    if "search" not in completed:
        next_step = "search"
    elif "fact_check" not in completed:
        next_step = "fact_check"
    elif "write" not in completed:
        next_step = "write"
    else:
        next_step = "done"

    print(f"[Supervisor] Next step: {next_step}")
    return {"completed_steps": [f"supervisor_decided:{next_step}"]}


def search_agent_node(state: ResearchState) -> dict:
    """
    Searches the web for information about the query.
    Uses the Tavily search tool to get real, up-to-date results.
    """
    query = state["query"]
    print(f"[Search Agent] Searching for: {query}")

    try:
        raw_results = search_tool.invoke(query)

        # Each result is a dict with 'content' and 'url' keys
        formatted = [
            f"Source: {r['url']}\n{r['content']}"
            for r in raw_results
            if isinstance(r, dict)
        ]
        print(f"[Search Agent] Found {len(formatted)} results")
        return {
            "search_results": formatted,
            "completed_steps": ["search"],
        }

    except Exception as e:
        print(f"[Search Agent] Error: {e}")
        return {
            "search_results": [],
            "errors": [f"Search failed: {str(e)}"],
            "completed_steps": ["search"],
        }


def fact_check_agent_node(state: ResearchState) -> dict:
    """
    Takes the raw search results and extracts verified, reliable facts.
    The LLM reads all sources and decides what's trustworthy.
    """
    results = state.get("search_results", [])
    query = state["query"]

    if not results:
        return {
            "verified_facts": ["No search results available to verify."],
            "completed_steps": ["fact_check"],
        }

    sources_text = "\n\n---\n\n".join(results[:4])  # Limit to avoid token overflow

    print("[Fact-Check Agent] Verifying claims from search results...")

    response = llm.invoke([
        SystemMessage(content=(
            "You are a careful fact-checker. Given search results, extract the most "
            "reliable and relevant facts about the topic. Return a numbered list of "
            "verified facts. Be concise — one sentence per fact. "
            "Skip opinions and focus on verifiable information."
        )),
        HumanMessage(content=(
            f"Topic: {query}\n\n"
            f"Search results:\n{sources_text}\n\n"
            "List the key verified facts:"
        )),
    ])

    # Parse the numbered list into a Python list
    lines = response.content.strip().split("\n")
    facts = [line.lstrip("0123456789. ").strip() for line in lines if line.strip()]

    print(f"[Fact-Check Agent] Extracted {len(facts)} verified facts")
    return {
        "verified_facts": facts,
        "completed_steps": ["fact_check"],
    }


def writer_agent_node(state: ResearchState) -> dict:
    """
    Takes verified facts and writes a clean, structured research report.
    This is the final output the user actually reads.
    """
    facts = state.get("verified_facts", [])
    query = state["query"]

    facts_text = "\n".join(f"- {f}" for f in facts)

    print("[Writer Agent] Composing final report...")

    response = llm.invoke([
        SystemMessage(content=(
            "You are a professional research writer. Write clear, well-structured reports "
            "based on verified facts. Use markdown formatting. "
            "Include: a short intro, key findings, and a brief conclusion. "
            "Do not add information beyond what's provided in the facts."
        )),
        HumanMessage(content=(
            f"Research topic: {query}\n\n"
            f"Verified facts:\n{facts_text}\n\n"
            "Write the research report:"
        )),
    ])

    print("[Writer Agent] Report complete.")
    return {
        "final_report": response.content,
        "completed_steps": ["write"],
    }
