from typing import TypedDict

from langgraph.graph import END, START, StateGraph

MAX_REWRITES = 1


class SearchState(TypedDict, total=False):
    original: str
    query: str
    evidence: list[dict]
    relevant: bool
    suggested_query: str
    rewrites: int
    result: dict


def route_search(state: SearchState) -> str:
    """검색 결과를 쓸지, 다시 검색할지, 중단할지 고른다."""
    if state["relevant"] and state["evidence"]:   # 근거가 없으면 relevant만 믿지 않는다
        return "found"

    # 같은 검색어는 결과도 같으므로 다시 검색하지 않는다.
    new_query = state["suggested_query"]
    is_new = new_query != "" and new_query != state["query"].strip()

    # 횟수를 제한하지 않으면 자료에 없는 질문에서 검색이 끝나지 않는다.
    if is_new and state["rewrites"] < MAX_REWRITES:
        return "rewrite"

    return "insufficient"


def build_search_graph(retrieve, review):
    def search(state):
        return {"evidence": retrieve(state["query"])}

    def assess(state):
        judgment = review(state["original"], state["query"], state["evidence"])
        return {"relevant": judgment["relevant"], "suggested_query": judgment["rewrite"].strip()}

    def rewrite(state: SearchState) -> dict:
        # original은 바꾸지 않는다. 다시 찾은 근거도 원래 질문을 기준으로 판정한다.
        return {"query": state["suggested_query"], "rewrites": state["rewrites"] + 1}

    def found(state):
        return {"result": {"status": "found", "evidence": state["evidence"], "rewrites": state["rewrites"]}}

    def insufficient(state):
        return {"result": {"status": "insufficient", "evidence": [], "rewrites": state["rewrites"]}}

    graph = StateGraph(SearchState)
    graph.add_node("search", search)
    graph.add_node("assess", assess)
    graph.add_node("rewrite", rewrite)
    graph.add_node("found", found)
    graph.add_node("insufficient", insufficient)
    graph.add_edge(START, "search")
    graph.add_edge("search", "assess")
    graph.add_conditional_edges("assess", route_search, {
        "found": "found", "rewrite": "rewrite", "insufficient": "insufficient",
    })
    graph.add_edge("rewrite", "search")
    graph.add_edge("found", END)
    graph.add_edge("insufficient", END)
    return graph.compile()
