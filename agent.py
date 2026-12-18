from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from tools import DOMAIN_TOOLS

SYSTEM_PROMPT = (
    "한국어로 답변하세요. 데이터 조회·계산·변경 요청은 해당 도구를 사용하세요. "
    "ID나 필수 입력이 빠지면 확인 질문을 하세요. 명시적으로 입력한 ID나 값을 임의로 "
    "바꾸지 마세요. 요청한 변경 도구는 한 번만 호출하세요. "
    "실행 결과를 받으면 답하고, 실패한 도구를 같은 입력으로 반복하지 마세요. "
    "변경 도구가 실패하면 값을 바꾸거나 중간 단계를 대신 실행하지 말고 실패 이유만 보고하세요."
)


def build_agent(model=None):
    # TODO(Q4): 도메인 함수를 Tool로 등록하고 ChatOpenAI에 bind_tools로 연결한다.
    
    # 기본 값 Luna
    model = model or ChatOpenAI(model="gpt-6-luna")

    # 도구 함수를 먼저 @tool 처럼 만들기 위한 작업
    tools = [tool(fn) for fn in DOMAIN_TOOLS]

    # 모델이 tool_calls를 만들 수 있도록 도구 목록 만들기
    tool_binded_model = model.bind_tools(tools)

    # TODO(Q4): MessagesState를 받아 모델을 호출하고 응답 메시지를 반환하는 노드를 작성한다.
    
    def call_model(state: MessagesState):
        messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [tool_binded_model.invoke(messages)]}

    # TODO(Q4): 마지막 AI 응답에 tool_calls가 있으면 tools, 없으면 END를 선택한다.

    def route(state: MessagesState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    # TODO(Q4): START → 모델, 모델 → 도구 또는 END, 도구 → 모델을 연결하고 컴파일한다.

    # 그래프 빌더
    builder = StateGraph(MessagesState)

    # node 추가
    builder.add_node("model", call_model)
    builder.add_node("tools", ToolNode(tools))

    # edge 추가
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route, ["tools", END])
    builder.add_edge("tools", "model")

    return builder.compile()
