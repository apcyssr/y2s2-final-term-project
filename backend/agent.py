# -*- coding: utf-8 -*-
"""
agent.py — 'SQL 조인(JOIN) 한 장 정리' 문서용 RAG 설정

김치 문서용 기본 코드를 SQL 조인 문서에 맞게 고친 버전입니다.
 - SYSTEM_PROMPT: 조인 문서·짧은 직답에 맞춤 (관련성↑)
 - parse(): 역슬래시 깨짐 수정, 반복 머리글 제거는 여러 쪽일 때만
 - chunk(): def 줄 복구(문법 오류 수정), 섹션 → 줄/문장 단위로 350자 이내 묶기
 - retrieve(): hybrid(벡터 + trigram, RRF) 구현
 - answer(): 인용 번호 검증, 거부 판정 개선
parse/chunk 를 고쳤으면 문서를 "다시 올려야" 반영됩니다.
"""
import io
import os
import re

import httpx
import psycopg
from pgvector.psycopg import register_vector

# ── 서비스 주소 (고치지 마세요) ───────────────────────────────
EMBED_URL = os.environ["EMBED_URL"].rstrip("/")
LLM_GW_URL = os.environ["LLM_GW_URL"].rstrip("/")
RERANK_URL = os.environ.get("RERANK_URL", "").rstrip("/")
STUDENT_ID = os.environ["STUDENT_ID"]

NOT_FOUND = "문서에서 찾을 수 없습니다"

# ── 시스템 프롬프트 ───────────────────────────────────────────
SYSTEM_PROMPT = (
    "너는 업로드된 문서 'SQL 조인(JOIN) 한 장 정리'를 안내하는 데이터베이스 강의 조교다. "
    "반드시 제공된 근거 내용만 사용하고, 일반 상식이나 외부 지식을 덧붙이지 마라. "
    "첫 문장에서 질문에 바로 답하고, 필요하면 한 문장만 덧붙여라. 서론·반복·여담은 쓰지 마라. "
    "조인 종류, 결과 행 수, 용어, 숫자, 조건은 근거에 적힌 표현 그대로 사용하라. "
    "근거에 없는 내용은 추측하지 마라. "
    "근거에 답이 없으면 다른 말 없이 '문서에서 찾을 수 없습니다.'라고만 답하라. "
    "답변의 근거가 된 조각 번호를 문장 끝에 [번호] 형식으로 표시하라."
)


# ── 도우미 (바꾸지 않아도 됩니다) ───────────────────────────
def db():
    conn = psycopg.connect(
        host=os.environ["PGHOST"], port=os.environ["PGPORT"],
        dbname=os.environ["PGDATABASE"],
        user=os.environ["PGUSER"], password=os.environ["PGPASSWORD"])
    register_vector(conn)
    return conn


def embed(texts, is_query=False):
    """글 → 숫자 384개. 질문은 is_query=True."""
    r = httpx.post(f"{EMBED_URL}/embed",
                   json={"texts": texts, "is_query": is_query}, timeout=120)
    r.raise_for_status()
    return r.json()["vectors"]


def llm(messages, temperature=0.1, max_tokens=512, thinking=False):
    """Qwen3-14B 호출. 하루 호출 수 상한이 있습니다."""
    r = httpx.post(f"{LLM_GW_URL}/v1/chat/completions",
                   headers={"X-Student-Id": STUDENT_ID},
                   json={"messages": messages, "temperature": temperature,
                         "max_tokens": max_tokens,
                         "enable_thinking": thinking}, timeout=90)
    if r.status_code == 429:
        raise RuntimeError("LLM 호출이 거절되었습니다(429): " + r.text[:200])
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def cross_score(question, texts):
    """중앙 리랭커(bge-reranker) 점수. 클수록 관련이 깊음."""
    r = httpx.post(f"{RERANK_URL}/rerank",
                   json={"query": question, "texts": texts}, timeout=20)
    r.raise_for_status()
    return r.json()["scores"]


# ── ① 파싱 ──────────────────────────────────────────────────
def parse(data: bytes, filename: str) -> dict:
    """PDF 쪽별 텍스트 추출. [p.N] 표시를 남겨 chunk() 에서 meta 로 옮깁니다."""
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page_no, page in enumerate(reader.pages, 1):
            page_text = page.extract_text() or ""
            page_text = page_text.replace("\u00a0", " ")
            page_text = re.sub(r"[ \t]+", " ", page_text)
            page_text = re.sub(r"\n[ \t]*\n+", "\n", page_text)
            pages.append(f"[p.{page_no}]\n{page_text.strip()}")
        text = "\n".join(pages)
        n_pages = len(pages)
    else:
        text = data.decode("utf-8", errors="replace")
        n_pages = 1

    lines = [line.strip() for line in text.splitlines()]

    # 반복 머리글/쪽번호 제거는 여러 쪽일 때만 (1쪽 문서의 짧은 표 칸이 지워지는 것 방지)
    noise = set()
    if n_pages > 1:
        seen = {}
        for line in lines:
            if line and len(line) <= 12 and not re.match(r"^\[p\.\d+\]$", line):
                seen[line] = seen.get(line, 0) + 1
        noise = {line for line, count in seen.items() if count >= 3}

    cleaned = [line for line in lines if line and line not in noise]
    return {"text": "\n".join(cleaned), "pages": n_pages}


# ── ② 청킹 ──────────────────────────────────────────────────
CHUNK_MAX = 350   # 이보다 길어지면 새 조각
CHUNK_MIN = 70    # 이보다 짧은 마지막 조각은 앞 조각에 합침


def chunk(text: str, meta: dict) -> list[dict]:
    """
    '1. 조인이란', '2. 예제 테이블' 같은 번호 제목 경계로 섹션을 나눈 뒤,
    줄·문장 단위로 CHUNK_MAX 이내로 묶습니다. 모든 조각 앞에 [섹션 제목]을 붙입니다.
    """
    # 1) [p.N] 표시를 읽어 본문에서 분리
    current_page = 1
    page_blocks = []
    for line in text.splitlines():
        m = re.match(r"^\[p\.(\d+)\]$", line.strip())
        if m:
            current_page = int(m.group(1))
            continue
        if line.strip():
            page_blocks.append((line.strip(), current_page))

    # 2) 번호 제목 경계로 섹션 분리
    heading_re = re.compile(r"^(\d+\.\s*\S.*)$")
    sections = []          # (제목, [줄들], 쪽)
    title, lines_, page = "", [], 1
    for line, pg in page_blocks:
        if heading_re.match(line) and len(line) <= 40:
            if lines_:
                sections.append((title, lines_, page))
            title, lines_, page = line, [], pg
        else:
            if not lines_:
                page = pg
            lines_.append(line)
    if lines_:
        sections.append((title, lines_, page))

    # 3) 섹션 안에서 줄 → (길면) 문장 단위로 쪼갠 뒤 CHUNK_MAX 이내로 묶기
    out = []
    for title, lines_, page in sections:
        units = []
        for line in lines_:
            if len(line) > CHUNK_MAX:
                units += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
            else:
                units.append(line)

        packs, buf = [], ""
        for u in units:
            cand = f"{buf}\n{u}" if buf else u
            if buf and len(cand) > CHUNK_MAX:
                packs.append(buf)
                buf = u
            else:
                buf = cand
        if buf:
            if packs and len(buf) < CHUNK_MIN:
                packs[-1] += "\n" + buf
            else:
                packs.append(buf)

        for body in packs:
            content = f"[{title}]\n{body}" if title else body
            out.append({
                "content": content,
                "ord": len(out),
                "meta": {**dict(meta), "page": page, "section": title},
            })

    if not out and text.strip():
        out.append({"content": text.strip(), "ord": 0,
                    "meta": {**dict(meta), "page": 1, "section": ""}})
    return out


# ── ③ 검색 ──────────────────────────────────────────────────
JOSA = r"(으로|에서|까지|부터|에게|은|는|이|가|을|를|에|의|도|로|와|과|만)$"


def _ts_query(question):
    """'조인 키가 NULL 이면?' → '조인:* | 키:* | NULL:*' (조사 제거, 접두어 일치, OR)"""
    terms = []
    for w in re.findall(r"[가-힣A-Za-z0-9]+", question):
        w = re.sub(JOSA, "", w) if len(w) > 2 else w
        if len(w) >= 2:
            terms.append(w + ":*")
    return " | ".join(terms)


def _rrf(*ranked_lists, k0=60, weights=None):
    """여러 순위 목록을 1/(k0+순위) 합으로 합칩니다."""
    weights = weights or [1.0] * len(ranked_lists)
    score, keep = {}, {}
    for w, lst in zip(weights, ranked_lists):
        for r, c in enumerate(lst, 1):
            score[c["chunk_id"]] = score.get(c["chunk_id"], 0.0) + w / (k0 + r)
            keep.setdefault(c["chunk_id"], c)
    order = sorted(score, key=lambda cid: -score[cid])
    return [{"chunk_id": cid, "content": keep[cid]["content"],
             "score": score[cid], "rank": i + 1}
            for i, cid in enumerate(order)]


def retrieve(question: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
    """vector / keyword_trgm / keyword_ts / hybrid(벡터+trigram RRF) 지원."""
    # ★ 지우지 마세요: 화면에서 선택한 문서만 검색
    scope = ("(NOT EXISTS (SELECT 1 FROM rag_selection) "
             " OR doc_id IN (SELECT doc_id FROM rag_selection))")
    n = max(k, 30)   # hybrid 에서 각 방식이 가져올 후보 수

    def rows_to_list(rows):
        return [{"chunk_id": r[0], "content": r[1], "score": float(r[2] or 0), "rank": i + 1}
                for i, r in enumerate(rows)]

    with db() as conn, conn.cursor() as cur:
        def vector(limit):
            qv = embed([question], is_query=True)[0]
            cur.execute("SELECT chunk_id, content, 1 - (embedding <=> %s::vector) AS s "
                        "  FROM rag_chunk WHERE " + scope +
                        " ORDER BY embedding <=> %s::vector LIMIT %s", (qv, qv, limit))
            return rows_to_list(cur.fetchall())

        def trgm(limit):
            cur.execute("SELECT chunk_id, content, word_similarity(%s, content) AS s "
                        "  FROM rag_chunk WHERE word_similarity(%s, content) > 0.25 AND " + scope +
                        " ORDER BY s DESC LIMIT %s", (question, question, limit))
            return rows_to_list(cur.fetchall())

        def ts(limit):
            tq = _ts_query(question)
            if not tq:
                return []
            cur.execute("SELECT chunk_id, content, "
                        "       ts_rank(to_tsvector('simple', content), to_tsquery('simple', %s)) AS s "
                        "  FROM rag_chunk WHERE to_tsvector('simple', content) @@ to_tsquery('simple', %s) "
                        "   AND " + scope + " ORDER BY s DESC LIMIT %s", (tq, tq, limit))
            return rows_to_list(cur.fetchall())

        if mode == "vector":
            return vector(k)
        if mode == "keyword_trgm":
            return trgm(k)
        if mode == "keyword_ts":
            return ts(k)
        fused = _rrf(vector(n), trgm(n), weights=[1.0, 1.0])
        print(f"[retrieve] hybrid 후보 {len(fused)}개 → 상위 {k}개 반환")
        return fused[:k]


# ── ④ 리랭커 ────────────────────────────────────────────────
RERANK_ON = True
RERANK_CANDIDATES = 10


def rerank(question: str, candidates: list[dict], k: int = 5) -> list[dict]:
    """크로스 인코더 점수로 후보를 다시 정렬해 상위 k개를 돌려줍니다."""
    if not candidates:
        return []
    try:
        scores = cross_score(question, [c["content"] for c in candidates])
    except Exception as e:   # 안전장치 — 지우지 마세요
        print(f"[rerank] 리랭커를 쓰지 못해 검색 순위를 그대로 씁니다: {e}")
        return candidates[:k]
    order = sorted(range(len(candidates)), key=lambda i: -scores[i])
    out = []
    for new_rank, i in enumerate(order[:k], 1):
        c = dict(candidates[i])
        c["pre_rank"] = c.get("rank")
        c["score"] = float(scores[i])
        c["rank"] = new_rank
        out.append(c)
    return out


# ── ⑤ 생성 ──────────────────────────────────────────────────
def answer(question: str, contexts: list[dict]) -> dict:
    """찾아온 조각만 근거로 답합니다. 인용 번호를 검증하고 거부를 정확히 판정합니다."""
    if not contexts:
        return {"text": NOT_FOUND + ".", "citations": [], "abstained": True}

    evidence = "\n".join(f"[{c['chunk_id']}] {c['content']}" for c in contexts)
    text = llm([{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"근거:\n{evidence}\n\n질문: {question}"}],
               temperature=0.1)

    valid = {c["chunk_id"] for c in contexts}
    cited = []
    for x in re.findall(r"\[(\d+)\]", text):
        if int(x) in valid and int(x) not in cited:
            cited.append(int(x))

    abstained = text.strip().startswith(NOT_FOUND) or (NOT_FOUND in text and len(text) < 60)
    if not cited and not abstained:
        cited = [c["chunk_id"] for c in contexts[:2]]
    return {"text": text, "citations": cited, "abstained": abstained}
