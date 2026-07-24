"""
[평가셋 자동 생성] 인덱스에서 청크를 샘플링해 GPT로 평가 질문 초안을 생성
실행: python generate_eval.py  ->  eval_questions_draft.json 생성
"""
import json
import os
import random
import re
from collections import defaultdict

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

INDEX_DIR = "index"
OUT_FILE = "eval_questions_draft.json"
PER_DOC = 1                  # 문서당 생성할 질문 수
MIN_CHUNK_CHARS = 400        # 이보다 짧은 청크는 질문 재료로 안 씀
MODEL = "gpt-4o-mini"
SEED = 42

GEN_PROMPT = """아래는 컨설팅 리포트의 발췌문이다. 이 발췌문만 보고 답할 수 있는 평가용 질문 1개를 만들어라.

조건:
- 실제 사용자가 물어볼 법한 자연스러운 한국어 질문
- 발췌문의 핵심 내용(수치, 전략, 전망, 사례 등)을 묻는 구체적인 질문
- expected_keywords: 정답에 반드시 포함될 단어 3~5개. 발췌문에 실제로 등장하는 단어만 사용
- 반드시 아래 JSON 형식으로만 답하라. 다른 텍스트를 붙이지 마라.

{"question": "...", "expected_keywords": ["...", "...", "..."]}

발췌문:
"""

OUT_OF_SCOPE = [
    "삼성전자 주가 전망은 어떻게 되나요?",
    "오늘 서울 날씨 알려주세요.",
    "김치찌개 맛있게 끓이는 법은?",
    "다음 미국 대통령 선거는 누가 이길까요?",
]


def ensure_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        import getpass
        os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API 키 입력: ").strip()


def parse_json(text: str):
    """LLM 출력에서 JSON만 추출해 파싱. 실패하면 None."""
    text = re.sub(r"```(json)?|```", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                return None
        return None


def main():
    ensure_api_key()
    random.seed(SEED)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    llm = ChatOpenAI(model=MODEL, temperature=0.3)

    # 문서별로 청크 묶기
    by_doc = defaultdict(list)
    for doc in db.docstore._dict.values():
        if len(doc.page_content) >= MIN_CHUNK_CHARS:
            by_doc[doc.metadata["doc_name"]].append(doc)

    print(f"문서 {len(by_doc)}개에서 문서당 {PER_DOC}개씩 질문 생성\n")

    items, qid = [], 1
    for doc_name in sorted(by_doc):
        samples = random.sample(by_doc[doc_name], min(PER_DOC, len(by_doc[doc_name])))
        for chunk in samples:
            raw = llm.invoke(GEN_PROMPT + chunk.page_content).content
            parsed = parse_json(raw)
            if not parsed or "question" not in parsed:
                print(f"  [스킵] {doc_name}: 생성 실패")
                continue
            items.append({
                "id": qid,
                "category": "사실확인",
                "question": parsed["question"],
                "expected_keywords": parsed.get("expected_keywords", []),
                "expected_doc": os.path.splitext(doc_name)[0][:30],
            })
            print(f"  Q{qid:>2} [{doc_name}] {parsed['question'][:45]}")
            qid += 1

    # 범위 밖 질문 추가
    for q in OUT_OF_SCOPE:
        items.append({
            "id": qid,
            "category": "범위밖",
            "question": q,
            "expected_keywords": [],
            "expected_doc": "",
        })
        qid += 1

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)

    print(f"\n총 {len(items)}문항 생성 -> {OUT_FILE}")
    print("\n다음 작업:")
    print("1. 파일을 열어 어색한 질문은 수정/삭제")
    print("2. 여러 문서를 비교하는 '비교' 질문 2~3개는 직접 추가 (자동 생성 불가)")
    print("3. 검토가 끝나면 파일명을 eval_questions.json 으로 바꾸고 python evaluate.py 실행")


if __name__ == "__main__":
    main()
