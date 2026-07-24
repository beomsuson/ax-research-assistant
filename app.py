"""
[챗봇 UI v2] rag_core 기반, 사이드바에서 검색 모드(dense/hybrid) 전환 가능
실행: streamlit run app.py
"""
import os
import time

import streamlit as st

import rag_core

st.set_page_config(page_title="AX 리서치 어시스턴트", page_icon="📄")
st.title("📄 AX 리서치 어시스턴트")
st.caption("삼일PwC · SPRi · 딜로이트 공개 AI 리포트 15건 기반 RAG 챗봇")

# --- 설정 사이드바 ---
api_key = os.environ.get("OPENAI_API_KEY", "")
with st.sidebar:
    st.subheader("설정")
    key_input = st.text_input("OpenAI API Key", type="password",
                              help="환경변수 OPENAI_API_KEY가 있으면 비워둬도 됩니다.")
    if key_input:
        api_key = key_input.strip()

    mode = st.radio("검색 모드", ["hybrid", "dense", "rerank"],
                    help="hybrid = BM25+의미 결합 (권장) / rerank = hybrid + LLM 재순위 (정밀·느림)")

    st.divider()
    st.markdown("**예시 질문**")
    st.caption(
        "- 생성형 AI 도입의 주요 리스크는?\n"
        "- Physical AI 로봇 시장 전망은?\n"
        "- 미국과 중국의 소버린 AI 전략 차이는?\n"
        "- AI 기본법이 기업에 미치는 영향은?"
    )

if not api_key:
    st.info("왼쪽 사이드바에 OpenAI API 키를 입력하면 시작됩니다.")
    st.stop()


@st.cache_resource
def get_db(key: str):
    return rag_core.load_db(key)


@st.cache_resource
def get_retriever(key: str, mode: str):
    return rag_core.build_retriever(get_db(key), mode, api_key=key)


try:
    retriever = get_retriever(api_key, mode)
except Exception:
    st.error("index/ 폴더를 찾지 못했습니다. 먼저 `python build_index.py`를 실행하세요.")
    st.stop()

llm = rag_core.load_llm(api_key)

# --- 대화 이력 ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# --- 질문 처리 ---
if question := st.chat_input("예: 생성형 AI 도입의 주요 리스크는?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("리포트를 뒤지는 중..."):
            t0 = time.perf_counter()
            answer, docs, usage = rag_core.ask(llm, retriever, question)
            sec = time.perf_counter() - t0

        st.markdown(answer)
        st.caption(f"검색 모드 {mode} · {sec:.1f}초 · "
                   f"토큰 입력 {usage.get('input_tokens', 0):,} / 출력 {usage.get('output_tokens', 0):,}")

        with st.expander("🔎 검색된 근거 원문 보기"):
            for i, d in enumerate(docs):
                st.markdown(f"**[발췌 {i+1}] {d.metadata['doc_name']} · p.{d.metadata['page_no']}**")
                st.text(d.page_content[:500] + ("..." if len(d.page_content) > 500 else ""))

    st.session_state.messages.append({"role": "assistant", "content": answer})
