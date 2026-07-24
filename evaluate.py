"""
[평가 v2] 평가셋을 지정한 검색 모드로 돌려 정답률 + 속도 + 비용을 측정
실행:
  python evaluate.py            (기본: hybrid)
  python evaluate.py dense      (의미 검색만 - 베이스라인)
결과: 콘솔 요약 + eval_results_<모드>.csv
"""
import csv
import json
import os
import sys
import time

import rag_core

EVAL_FILE = "eval_questions.json"
KEYWORD_PASS_RATIO = 0.6
REFUSAL_PHRASE = "찾지 못했습니다"

# gpt-4o-mini 단가 (2026-07 기준, USD / 1M tokens)
PRICE_INPUT = 0.15
PRICE_OUTPUT = 0.60


def ensure_api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        import getpass
        os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API 키 입력: ").strip()


def score(item, answer, docs):
    category = item.get("category", "")
    keywords = item.get("expected_keywords", [])
    expected_doc = item.get("expected_doc", "").lower()

    if category == "범위밖":
        return REFUSAL_PHRASE in answer, None, None

    low = answer.lower()
    matched = [kw for kw in keywords if kw.lower() in low]
    recall = len(matched) / len(keywords) if keywords else 0.0
    correct = recall >= KEYWORD_PASS_RATIO

    source_hit = None
    if expected_doc:
        retrieved = [d.metadata["doc_name"].lower() for d in docs]
        source_hit = any(expected_doc in name for name in retrieved)

    return correct, recall, source_hit


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "hybrid"
    if mode not in ("dense", "hybrid", "rerank"):
        raise SystemExit("사용법: python evaluate.py [dense|hybrid|rerank]")

    ensure_api_key()

    with open(EVAL_FILE, encoding="utf-8") as f:
        items = json.load(f)

    print(f"검색 모드: {mode} | 토크나이저: {rag_core.TOKENIZER_NAME}")
    db = rag_core.load_db()
    retriever = rag_core.build_retriever(db, mode)
    llm = rag_core.load_llm()

    results = []
    n_correct, n_src_hit, n_src_total = 0, 0, 0
    tot_in, tot_out, tot_sec = 0, 0, 0.0

    print(f"평가 시작: {len(items)}문항\n" + "=" * 60)
    for item in items:
        t0 = time.perf_counter()
        answer, docs, usage = rag_core.ask(llm, retriever, item["question"])
        sec = time.perf_counter() - t0

        correct, recall, source_hit = score(item, answer, docs)
        n_correct += int(correct)
        if source_hit is not None:
            n_src_total += 1
            n_src_hit += int(source_hit)

        in_tok = usage.get("input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)
        tot_in += in_tok
        tot_out += out_tok
        tot_sec += sec

        mark = "O" if correct else "X"
        recall_str = f"{recall:.0%}" if recall is not None else "-"
        source_str = {True: "O", False: "X", None: "-"}[source_hit]
        print(f"[{mark}] Q{item['id']:>2} ({item['category']}) "
              f"키워드 {recall_str} / 출처 {source_str} / {sec:.1f}s "
              f"| {item['question'][:32]}")

        results.append({
            "id": item["id"], "category": item["category"],
            "question": item["question"], "correct": correct,
            "keyword_recall": recall if recall is not None else "",
            "source_hit": source_hit if source_hit is not None else "",
            "latency_sec": round(sec, 2),
            "input_tokens": in_tok, "output_tokens": out_tok,
            "answer": answer,
        })

    total = len(items)
    # 리랭킹 모드면 재채점에 쓴 토큰도 비용에 합산
    tot_in += getattr(retriever, "extra_input_tokens", 0)
    tot_out += getattr(retriever, "extra_output_tokens", 0)
    cost = (tot_in * PRICE_INPUT + tot_out * PRICE_OUTPUT) / 1_000_000
    print("=" * 60)
    print(f"\n[{mode}] 결과 요약")
    print(f"  답변 정확도  : {n_correct}/{total} = {n_correct/total:.1%}")
    if n_src_total:
        print(f"  출처 정답률  : {n_src_hit}/{n_src_total} = {n_src_hit/n_src_total:.1%}")
    print(f"  평균 응답시간: {tot_sec/total:.2f}초/문항")
    print(f"  토큰 사용량  : 입력 {tot_in:,} / 출력 {tot_out:,}")
    print(f"  예상 비용    : ${cost:.4f} (약 {cost*1400:.0f}원)")

    out_file = f"eval_results_{mode}.csv"
    with open(out_file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n상세 결과 저장: {out_file}")


if __name__ == "__main__":
    main()
