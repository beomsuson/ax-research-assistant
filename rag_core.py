"""
공통 RAG 파이프라인 모듈. app.py와 evaluate.py가 함께 사용한다.
검색 모드:
  - "dense"  : 의미(임베딩) 검색만 (MMR)
  - "hybrid" : BM25 키워드 검색 + 의미 검색을 RRF로 융합 (직접 구현)
"""
import re

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

INDEX_DIR = "index"
TOP_K = 6
FETCH_K = 20
RRF_K = 60          # RRF 표준 상수
MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"

SYSTEM_PROMPT = """너는 컨설팅 리포트 기반 리서치 어시스턴트다.

답변 규칙:
1. 아래 제공된 발췌문에 근거해서 답한다. 발췌문이 질문과 부분적으로만 관련되어 있어도, 관련 있는 부분을 최대한 활용해 답하라.
2. 완전히 무관하고 답할 근거가 전혀 없을 때만 "제공된 리포트에서 관련 내용을 찾지 못했습니다"라고만 답한다.
3. 각 주장 끝에 근거를 [문서명, p.페이지] 형식으로 표기한다.
4. 한국어로 간결하게 답하되, 필요하면 항목별로 정리해도 좋다.
5. 발췌문에 없는 내용을 추가로 지어내지 않는다."""


# --- BM25용 한국어 토크나이저 -------------------------------------------------
# kiwipiepy(형태소 분석기)가 있으면 사용: "중국의" -> "중국" + "의" 로 분리되어
# 키워드 매칭 정확도가 크게 오른다. 없으면 단순 정규식으로 대체.
try:
    from kiwipiepy import Kiwi

    _kiwi = Kiwi()

    def tokenize(text: str):
        return [t.form.lower() for t in _kiwi.tokenize(text)]

    TOKENIZER_NAME = "kiwi(형태소)"
except ImportError:
    def tokenize(text: str):
        return re.findall(r"[가-힣]+|[a-zA-Z0-9]+", text.lower())

    TOKENIZER_NAME = "regex(단순분리)"


# --- 하이브리드 검색기 (RRF 직접 구현) ----------------------------------------
class HybridRetriever:
    """BM25와 의미 검색 결과를 Reciprocal Rank Fusion으로 융합한다.

    RRF: 각 검색기에서의 순위 r에 대해 1/(RRF_K + r) 점수를 부여하고 합산.
    두 검색 모두에서 상위권인 문서가 가장 높은 최종 점수를 받는다.
    """

    def __init__(self, bm25, dense, k: int = TOP_K):
        self.bm25 = bm25
        self.dense = dense
        self.k = k

    def invoke(self, query: str):
        scores, seen = {}, {}
        for retriever in (self.bm25, self.dense):
            for rank, doc in enumerate(retriever.invoke(query)):
                key = (doc.metadata.get("doc_name"),
                       doc.metadata.get("page_no"),
                       doc.page_content[:80])
                seen[key] = doc
                scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)
        ranked = sorted(scores, key=scores.get, reverse=True)[: self.k]
        return [seen[key] for key in ranked]


# --- LLM 리랭커 --------------------------------------------------------------
RERANK_CANDIDATES = 20   # 리랭킹 전 후보 청크 수
RERANK_PROMPT = """질문과 발췌문의 관련성을 0~10 점수로 평가하라.
- 발췌문이 질문에 직접 답할 수 있으면 8~10
- 부분적으로 관련되면 4~7
- 무관하면 0~3
숫자 하나만 출력하라.

질문: {question}

발췌문: {chunk}"""


class RerankRetriever:
    """하이브리드 검색으로 후보를 넓게 뽑고, LLM으로 관련성 재채점해 상위만 남긴다."""

    def __init__(self, base_retriever, llm, k: int = TOP_K):
        self.base = base_retriever
        self.llm = llm
        self.k = k
        self.extra_input_tokens = 0    # 리랭킹에 쓴 토큰 (비용 정산용)
        self.extra_output_tokens = 0

    def _score(self, question: str, doc) -> float:
        prompt = RERANK_PROMPT.format(question=question,
                                      chunk=doc.page_content[:600])
        try:
            msg = self.llm.invoke(prompt)
            usage = getattr(msg, "usage_metadata", None) or {}
            self.extra_input_tokens += usage.get("input_tokens", 0)
            self.extra_output_tokens += usage.get("output_tokens", 0)
            m = re.search(r"\d+(\.\d+)?", msg.content.strip())
            return float(m.group()) if m else 0.0
        except Exception:
            return 0.0

    def invoke(self, query: str):
        candidates = self.base.invoke(query)[:RERANK_CANDIDATES]
        scored = [(self._score(query, d), i, d) for i, d in enumerate(candidates)]
        # 점수 내림차순, 동점이면 원래 순위 유지
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [d for _, _, d in scored[: self.k]]


# --- 로딩 함수들 -------------------------------------------------------------
def load_db(api_key: str | None = None) -> FAISS:
    # api_key가 없으면 인자를 아예 넘기지 않아야 환경변수(OPENAI_API_KEY)를 쓴다
    kwargs = {"model": EMBED_MODEL}
    if api_key:
        kwargs["api_key"] = api_key
    embeddings = OpenAIEmbeddings(**kwargs)
    return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)


def load_llm(api_key: str | None = None) -> ChatOpenAI:
    kwargs = {"model": MODEL, "temperature": 0}
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOpenAI(**kwargs)


def build_retriever(db: FAISS, mode: str = "hybrid", api_key: str | None = None):
    """mode에 따라 검색기를 만든다. 반환 객체는 .invoke(질문) 인터페이스 공통.
    mode: "dense" | "hybrid" | "rerank" (hybrid + LLM 리랭킹)
    """
    dense = db.as_retriever(search_type="mmr",
                            search_kwargs={"k": TOP_K, "fetch_k": FETCH_K})
    if mode == "dense":
        return dense

    docs = list(db.docstore._dict.values())

    if mode == "hybrid":
        bm25 = BM25Retriever.from_documents(docs, preprocess_func=tokenize, k=TOP_K)
        return HybridRetriever(bm25, dense, k=TOP_K)

    if mode == "rerank":
        # 리랭킹은 후보를 넓게 뽑아야 의미가 있다: 각 검색기 12개 -> 융합 20개 -> 재채점 -> 상위 6개
        wide = RERANK_CANDIDATES // 2 + 2
        dense_wide = db.as_retriever(search_type="mmr",
                                     search_kwargs={"k": wide, "fetch_k": FETCH_K + 10})
        bm25_wide = BM25Retriever.from_documents(docs, preprocess_func=tokenize, k=wide)
        hybrid_wide = HybridRetriever(bm25_wide, dense_wide, k=RERANK_CANDIDATES)
        return RerankRetriever(hybrid_wide, load_llm(api_key), k=TOP_K)

    raise ValueError(f"알 수 없는 모드: {mode}")


# --- 질의응답 ---------------------------------------------------------------
def format_context(docs) -> str:
    return "\n\n".join(
        f"[발췌 {i+1}] ({d.metadata['doc_name']}, p.{d.metadata['page_no']})\n{d.page_content}"
        for i, d in enumerate(docs)
    )


def ask(llm, retriever, question: str):
    """질문 -> 검색 -> 답변. (답변, 검색문서, 토큰사용량) 반환"""
    docs = retriever.invoke(question)[:TOP_K]
    context = format_context(docs)
    msg = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("user", f"발췌문:\n{context}\n\n질문: {question}"),
    ])
    usage = getattr(msg, "usage_metadata", None) or {}
    return msg.content, docs, usage
