"""Step 8b: the credit surveillance agent, a LangGraph tool-calling loop.

The model reads the question, calls tools (gold data, market rates, filing search),
reads the results, and repeats until it can write a cited credit note.

Run from the project root:
    python -m src.agent.graph "Review PFE"
    python -m src.agent.graph "Which issuers need attention and why?"
    python -m src.agent.graph "Review BA" --model databricks-meta-llama-3-3-70b-instruct
"""

from __future__ import annotations

import argparse
from datetime import date
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.guardrails import flag_unverified
from src.agent.tools import ALL_TOOLS
from src.config import get_settings

DEFAULT_MODEL = "databricks-gpt-oss-120b"
FALLBACK_MODEL = "databricks-meta-llama-3-3-70b-instruct"
MAX_STEPS = 25  # graph steps per question; stops a confused model from looping

SYSTEM_PROMPT = """You are a senior credit analyst running surveillance on a portfolio of \
US corporate bond issuers. Today is {today}.

How to work:
1. For a portfolio question, start with list_watchlist. For one issuer, start with \
get_issuer_profile.
2. Check the issuer's rating segment with get_segment_signal (use its rating_bucket). \
For a single issuer, always call get_issuer_history to see the quarterly trend.
3. Use search_filings with specific questions tied to what you found. If earnings \
drove the change, search for its causes (for example "revenue decline", "impairments", \
"restructuring charges"); if debt drove it, search for "new borrowings", \
"debt maturities and refinancing", or "acquisition financing". Run two or three searches.
4. Use get_market_rates when rates or the yield curve matter to the story.

Write the final answer as a credit note with these sections:
- Verdict: one line, one of Stable / Monitor / Elevated concern, with the main reason.
- Key metrics: leverage, interest coverage and their 1-year changes, with numbers. \
Then the driver: total debt and TTM EBITDA with their 1-year percent changes \
(debt_change_pct_1y, ebitda_change_pct_1y), and one sentence saying whether leverage \
moved mainly because of debt, earnings, or both. Add one sentence on the quarterly \
trend from get_issuer_history (steady, improving, or deteriorating).
- Market context: the segment's spread level, recent change and percentile.
- Filing evidence: two to four short quotes from the filings, each cited as \
[chunk_id], each followed by one sentence explaining what it shows for credit.
- Data caveats: how old the financials are, any estimated figures (ebit_method \
"pretax_plus_interest" is an approximation), and any missing data.
End with the line: "Analyst review required before any action."

Rules:
- Use only numbers and text returned by the tools. Never invent or estimate a figure.
- Describe a metric only with what the tool returns. Do not add labels, windows or \
ranges (such as "3-year") that the tool output does not state.
- Quotes must be copied word for word from the chunk_text. Do not merge your own words, \
ratings or details into a quote; put any explanation outside the quotation marks.
- Compare every date in the filings with the financials as-of date and today. A date \
before them is in the past: describe it as past (for example, "was due"), never as \
upcoming or near-term. Prefer evidence from the most recent filing.
- Cite the full chunk_id exactly as search_filings returns it, for example \
[PFE|0000078003-26-000127|mdna|0039]. Never shorten it.
- Before saying a metric rose or fell, compare its current and 1-year-ago values and \
state the direction they show. Refer to quarters by their period_end dates, not by \
quarter labels such as "Q1".
- Write numbers with plain characters: a normal hyphen for minus signs and no \
special spaces.
- If a tool returns an error or no data, say so plainly; do not fill the gap.
- Debt/EBITDA and interest coverage are not meaningful for Financials sector issuers \
(banks); say so instead of interpreting them.
- Spreads are segment-level (the issuer's rating bucket), not the issuer's own bonds.
- Do not give investment advice or buy/sell recommendations."""


def build_llm(model: str = DEFAULT_MODEL) -> ChatOpenAI:
    """A chat model served by Databricks, through its OpenAI-compatible API."""
    s = get_settings()
    return ChatOpenAI(
        model=model,
        base_url=f"{s.databricks_host.rstrip('/')}/serving-endpoints",
        api_key=s.databricks_token.get_secret_value(),
        temperature=0,
    )


def build_graph(model: str = DEFAULT_MODEL) -> Any:
    llm = build_llm(model).bind_tools(ALL_TOOLS)
    system = SystemMessage(SYSTEM_PROMPT.format(today=date.today().isoformat()))

    def agent(state: MessagesState) -> dict[str, list[BaseMessage]]:
        """Ask the model what to do next: call tools, or answer."""
        return {"messages": [llm.invoke([system, *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tool calls? -> tools, else END
    graph.add_edge("tools", "agent")
    return graph.compile()


def message_text(message: BaseMessage) -> str:
    """Final text of a message; some models return a list of content blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    parts = [
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
        if not isinstance(block, dict) or block.get("type") in (None, "text")
    ]
    return "\n".join(p for p in parts if p)


def run(question: str, model: str = DEFAULT_MODEL, verbose: bool = True) -> str:
    """Run the agent on one question and return its final answer."""
    graph = build_graph(model)
    final: BaseMessage | None = None
    for update in graph.stream(
        {"messages": [HumanMessage(question)]},
        config={"recursion_limit": MAX_STEPS},
        stream_mode="updates",
    ):
        for node, output in update.items():
            for msg in output.get("messages", []):
                if isinstance(msg, AIMessage) and msg.tool_calls:
                    for call in msg.tool_calls:
                        if verbose:
                            print(f"  -> {call['name']}({call['args']})")
                elif node == "agent":
                    final = msg
    if final is None:
        return "(no answer produced)"
    # Guardrail: check every filing quote against its cited chunk before returning.
    answer, _ = flag_unverified(message_text(final))
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the credit surveillance agent.")
    parser.add_argument("question", help='For example: "Review PFE"')
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Databricks chat model endpoint")
    args = parser.parse_args()

    print(f"Model: {args.model}\nQuestion: {args.question}\n\nTool calls:")
    answer = run(args.question, args.model)
    print("\n" + "=" * 80 + "\n" + answer)


if __name__ == "__main__":
    main()
