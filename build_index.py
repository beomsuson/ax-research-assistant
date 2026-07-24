"""
[1단계] PDF -> 청킹 -> 임베딩 -> FAISS 인덱스 저장
실행: python build_index.py
"""
import glob
import os
import re

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = "DATA"
INDEX_DIR = "index"
MIN_CHARS_PER_PAGE = 200
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# 노이즈 페이지 판정용 정규식
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+")
PHONE_RE = re.compile(r"0\d{1,2}[-\s]?\d{3,4}[-\s]?\d{4}")


def ensure_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        import getpass
        os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API 키 입력: ").strip()


def is_noise_page(text: str) -> bool:
    """연락처 페이지, 목차, 저작권 페이지를 걸러낸다."""
    lower = text.lower()
    # 연락처 페이지: 이메일 3개 이상 or 전화번호 3개 이상
    if len(EMAIL_RE.findall(text)) >= 3 or len(PHONE_RE.findall(text)) >= 3:
        return True
    # 저작권 / 면책 조항 페이지
    disclaimers = ["all rights reserved", "copyright", "무단 전재", "면책", "본 자료는 정보 제공"]
    if sum(kw in lower for kw in disclaimers) >= 2:
        return True
    # 목차 페이지: "contents" 또는 "목차" + 점선 다수
    if ("contents" in lower or "목차" in text) and text.count("...") >= 3:
        return True
    return False


def load_pages():
    pdf_paths = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
    if not pdf_paths:
        raise SystemExit(f"'{DATA_DIR}/' 폴더에 PDF가 없습니다.")

    print(f"PDF {len(pdf_paths)}개 발견\n")
    pages = []
    for path in pdf_paths:
        name = os.path.basename(path)
        docs = PyMuPDFLoader(path).load()
        kept, filtered_short, filtered_noise = [], 0, 0
        for d in docs:
            text = d.page_content.strip()
            if len(text) < MIN_CHARS_PER_PAGE:
                filtered_short += 1
                continue
            if is_noise_page(text):
                filtered_noise += 1
                continue
            d.metadata["doc_name"] = name
            d.metadata["page_no"] = int(d.metadata.get("page", 0)) + 1
            kept.append(d)

        avg = sum(len(d.page_content) for d in docs) // max(len(docs), 1)
        status = "OK" if avg > 300 else "경고: 이미지 PDF 의심"
        print(f"- [{status}] {name}")
        print(f"     전체 {len(docs)}p 중 {len(kept)}p 사용"
              f" (짧은 페이지 {filtered_short}, 노이즈 {filtered_noise} 제거)")
        pages += kept

    if not pages:
        raise SystemExit("\n사용 가능한 페이지가 없습니다.")
    return pages


def main():
    ensure_api_key()
    pages = load_pages()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    print(f"\n청킹 완료: 페이지 {len(pages)}개 -> 청크 {len(chunks)}개")

    print("임베딩 및 인덱스 생성 중... (1~2분)")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(INDEX_DIR)
    print(f"\n완료. '{INDEX_DIR}/' 폴더에 인덱스가 저장되었습니다.")
    print("다음 단계: streamlit run app.py")


if __name__ == "__main__":
    main()
