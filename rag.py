import json
import threading

from search_flow import build_search_graph
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS = Path(__file__).resolve().parent / "documents"
EMBEDDING_MODEL = "text-embedding-3-small"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# 청크 분할 설정: 한 청크가 한 가지 규칙 정도를 담도록 짧게 자르고,
# 경계에서 문장이 끊겨도 의미가 이어지도록 앞뒤를 조금 겹친다.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80


def load_chunks(directory=DOCUMENTS):
    """PDF 페이지를 청크로 나누고 출처·페이지·청크 ID를 붙인다.

    반환되는 각 Document의 metadata:
      - source   : PDF 파일명 (예: "qa_rules.pdf")
      - page     : 1부터 시작하는 페이지 번호
      - chunk_id : "<파일명>:p<페이지>:c<페이지 내 순번>" 형식의 고유 ID
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = []
    # 파일 순서를 정렬해 두면 실행할 때마다 같은 순서·같은 ID가 만들어진다.
    for pdf_path in sorted(Path(directory).glob("*.pdf")):
        # PyPDFLoader는 페이지 하나를 Document 하나로 돌려준다.
        for page_doc in PyPDFLoader(str(pdf_path)).load():
            if not page_doc.page_content.strip():
                continue  # 텍스트가 없는 페이지(빈 페이지·이미지 페이지)는 건너뛴다.

            # 페이지 단위로 나누므로 한 청크가 두 페이지에 걸치지 않는다.
            # 그래서 청크마다 정확한 출처 페이지를 붙일 수 있다.
            page_number = page_doc.metadata["page"] + 1  # PyPDFLoader는 0부터 센다.
            page_chunks = splitter.split_documents([page_doc])

            for index, chunk in enumerate(page_chunks):
                # 로더가 넣은 메타데이터(전체 경로 등)는 지우고, 인용에 필요한 값만 남긴다.
                chunk.metadata = {
                    "source": pdf_path.name,
                    "page": page_number,
                    "chunk_id": f"{pdf_path.name}:p{page_number}:c{index}",
                }
                chunks.append(chunk)

    if not chunks:
        raise ValueError(f"색인할 PDF 텍스트가 없습니다: {directory}")
    
    return chunks


def build_index(directory=DOCUMENTS, embeddings=None):
    chunks = load_chunks(directory)
    ids = [doc.metadata["chunk_id"] for doc in chunks]

    vector = Chroma.from_documents(
        chunks, embedding=embeddings if embeddings is not None else OpenAIEmbeddings(model=EMBEDDING_MODEL),
        ids=ids, collection_name="course_v2",
    )
    keyword = BM25Retriever.from_documents(chunks, k=min(6, len(chunks)))

    return vector.as_retriever(search_kwargs={"k": min(6, len(chunks))}), keyword


def rrf(result_lists: list[list[Document]], c: int = 60) -> list[Document]:
    """청크마다 1 / (c + 순위)를 더하고 합이 큰 순서로 정렬한다."""
    scores, items = {}, {}

    # 벡터 거리와 BM25 점수는 단위가 달라 그대로 더할 수 없으므로 순위로 합친다.
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            chunk_id = doc.metadata["chunk_id"]

            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (c + rank)
            items[chunk_id] = doc   # 같은 chunk_id는 덮어쓰므로 중복이 남지 않는다

    best = sorted(scores, key=scores.get, reverse=True)

    return [items[chunk_id] for chunk_id in best]


def hybrid_search(query: str, vector, keyword) -> list[Document]:
    """두 순위를 역순위 점수로 합치고 청크 ID 기준 중복을 제거한다."""
    # 개수는 여기서 줄이지 않는다. 후보에서 빠진 정답은 Rerank도 찾지 못한다.
    return rrf([vector.invoke(query),      # 뜻이 가까운 청크
                keyword.invoke(query)])    # 질문 단어가 글자 그대로 든 청크


def rerank(query: str, candidates: list[Document], ranker, limit: int = 3) -> list[dict]:
    """Cross-Encoder 점수로 재정렬하고 근거와 출처를 반환한다."""
    if not candidates:   # 후보가 없으면 모델을 실행하지 않는다
        return []

    # RRF는 순위만 본다. Cross-Encoder는 질문과 본문을 함께 읽고 관련도를 매긴다.
    scores = ranker.score([(query, doc.page_content) for doc in candidates])   # 쌍마다 점수 하나
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    best = [candidates[i] for i in order[:limit]]

    # 도구 결과를 JSON으로 바꿔야 하고 답변에 출처를 적어야 하므로 필요한 값만 dict로 꺼낸다.
    return [{"text": doc.page_content, "source": doc.metadata["source"], "page": doc.metadata["page"]}
            for doc in best]


def build_search_tool(review, directory=DOCUMENTS):
    @tool
    def search_documents(query: str) -> str:
        """프로젝트 PDF에서 정책, 규정, 공략 등의 근거와 페이지를 검색한다."""
        nonlocal index, ranker
        with lock:  # 병렬 첫 검색이 인덱스를 동시에 만들지 않도록 한다.
            if index is None:
                index = build_index(directory)
            if ranker is None:
                ranker = HuggingFaceCrossEncoder(
                    model_name=RERANK_MODEL, model_kwargs={"device": "cpu"}
                )
        vector, keyword = index

        def retrieve(question):
            return rerank(question, hybrid_search(question, vector, keyword), ranker)

        # original은 판정 기준으로 남겨 두고, query는 재검색할 때 새 검색어로 바뀐다.
        search_graph = build_search_graph(retrieve, review)
        state = search_graph.invoke({"original": query, "query": query, "rewrites": 0})

        # 도구 결과는 문자열로 모델에 전달된다. ensure_ascii=False로 한글을 그대로 남긴다.
        return json.dumps(state["result"], ensure_ascii=False)

    index = ranker = None
    lock = threading.Lock()
    return search_documents
