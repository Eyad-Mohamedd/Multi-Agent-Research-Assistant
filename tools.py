from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from typing import List


# Tavily gives us real-time web search — much better than asking the LLM to "know" things.
# Set TAVILY_API_KEY in your .env file. Free tier is enough for development.
search_tool = TavilySearchResults(
    max_results=4,
    include_answer=True,
    include_raw_content=False,
)


@tool
def extract_claims(text: str) -> List[str]:
    """
    Splits a block of text into individual factual claims.
    Each claim is a single sentence that can be independently verified.
    """
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    return sentences[:8]  # Cap at 8 claims to keep things manageable
