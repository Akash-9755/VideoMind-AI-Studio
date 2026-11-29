import os
import re
import time

from rank_bm25 import BM25Okapi
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from core.vector_store import build_vector_store, load_vector_store, get_all_chunks, format_time

NOT_FOUND = "I could not find this information in the video."
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

ANSWER_PROMPT = """You answer questions about ONE video, using ONLY the transcript excerpts below.
Each excerpt starts with a tag like [S1] followed by its time range in the video.

Rules:
- Use only the excerpts. If the answer is not in them, reply exactly: {not_found}
- After every fact, cite the excerpt(s) it came from, like [S2] or [S1][S3].
- Be concise and precise.

Excerpts:
{context}"""

REWRITE_PROMPT = """Rewrite the user's last question as ONE standalone search query that makes sense
without the chat history (replace words like "it", "that", "he" with what they refer to).
Return only the query, nothing else."""


# ---------------------------------------------------------------- LLM
def get_llm(temperature: float = 0.3):
    """The one place where the LLM is configured. summarize.py imports this too."""
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        api_key=os.environ.get("GOOGLE_API_KEY"),
        temperature=temperature,
    )


def llm_text(system: str, human: str, retries: int = 3, temperature: float = 0.3) -> str:
    """Call the LLM and always return plain text. Retries a few times (rate limits happen)."""
    llm = get_llm(temperature)
    last_error = None
    for attempt in range(retries):
        try:
            reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
            content = reply.content
            if isinstance(content, list):  # some model versions return a list of parts
                content = "".join(p if isinstance(p, str) else p.get("text", "") for p in content)
            return str(content).strip()
        except Exception as exc:
            last_error = exc
            time.sleep(2 ** attempt)
    raise last_error


# ---------------------------------------------------------------- small helpers
def tokenize(text: str) -> list:
    return re.findall(r"\w+", text.lower())


def to_seconds(clock: str) -> int:
    parts = [int(p) for p in clock.split(":")]
    secs = 0
    for p in parts:
        secs = secs * 60 + p
    return secs


_CLOCK = r"(\d{1,2}:\d{2}(?::\d{2})?)"
_RANGE_RE = re.compile(rf"(?:between|from)\s+{_CLOCK}\s*(?:and|to|-|–)\s*{_CLOCK}", re.I)
_POINT_RE = re.compile(rf"(?:at|around|near|about)\s+{_CLOCK}", re.I)


def parse_time_hint(question: str):
    """'what happens between 20:00 and 30:00' -> (1200, 1800). 'what is said at 12:30' -> (1185, 1275)."""
    m = _RANGE_RE.search(question)
    if m:
        a, b = to_seconds(m.group(1)), to_seconds(m.group(2))
        return (min(a, b), max(a, b))
    m = _POINT_RE.search(question)
    if m:
        t = to_seconds(m.group(1))
        return (max(0, t - 45), t + 45)
    return None


# ---------------------------------------------------------------- reranker (optional, loads once)
_reranker = None


def get_reranker():
    """Cross-encoder that re-scores candidates. If it cannot load (e.g. offline), returns None
    and the app simply skips the reranking step."""
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(RERANK_MODEL)
        except Exception as exc:
            print(f"Reranker not available, continuing without it: {exc}")
            _reranker = False
    return _reranker or None


# ---------------------------------------------------------------- the RAG pipeline
class VideoRAG:
    """
    Question -> (rewrite) -> dense search + keyword search -> fuse -> rerank -> neighbors
             -> grounded answer with [S#] citations -> real timestamps from our own metadata.
    Every step can be switched off (use_hybrid, use_rerank, expand_neighbors, rewrite)
    which is handy for comparing results in your project report.
    """

    def __init__(self, vector_store):
        self.store = vector_store
        self.chunks = get_all_chunks(vector_store)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks]) if self.chunks else None

        self.use_hybrid = True
        self.use_rerank = True
        self.expand_neighbors = True
        self.rewrite = True
        self.candidates = 10   # how many chunks each search returns
        self.top_k = 4         # how many chunks reach the LLM

    # ---- step 1: make the question standalone (only matters for follow-up questions)
    def rewrite_query(self, question: str, history) -> str:
        if not self.rewrite or not history:
            return question
        recent = "\n".join(f"{role}: {text}" for role, text in history[-6:])
        try:
            rewritten = llm_text(REWRITE_PROMPT, f"Chat history:\n{recent}\n\nQuestion: {question}", temperature=0)
            return rewritten.strip().strip('"') or question
        except Exception:
            return question

    # ---- step 2: dense (meaning) search and keyword (BM25) search
    def _dense_ids(self, query: str) -> list:
        docs = self.store.similarity_search(query, k=self.candidates)
        return [d.metadata["chunk_index"] for d in docs]

    def _keyword_ids(self, query: str) -> list:
        tokens = tokenize(query)
        if not self.bm25 or not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in order[: self.candidates] if scores[i] > 0]

    @staticmethod
    def _fuse(rankings: list, k: int = 60) -> list:
        """Reciprocal Rank Fusion: a chunk ranked high in either list ends up high overall."""
        score = {}
        for ranking in rankings:
            for rank, cid in enumerate(ranking):
                score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank + 1)
        return sorted(score, key=score.get, reverse=True)

    # ---- step 3: rerank
    def _rerank(self, query: str, ids: list) -> list:
        reranker = get_reranker() if self.use_rerank else None
        if not reranker or len(ids) <= 1:
            return ids
        scores = reranker.predict([(query, self.chunks[i]["text"]) for i in ids])
        return [i for _, i in sorted(zip(scores, ids), key=lambda p: p[0], reverse=True)]

    # ---- the whole retrieval
    def retrieve(self, query: str) -> list:
        """Returns chunk dicts in video order."""
        if not self.chunks:
            return []

        rankings = [self._dense_ids(query)]
        if self.use_hybrid:
            rankings.append(self._keyword_ids(query))
        ids = self._fuse(rankings)[: self.candidates + 2]

        ids = self._rerank(query, ids)[: self.top_k]

        if self.expand_neighbors and ids:
            best = ids[0]
            for nb in (best - 1, best + 1):
                if 0 <= nb < len(self.chunks) and nb not in ids:
                    ids.append(nb)

        return [self.chunks[i] for i in sorted(set(ids))]

    def chunks_in_range(self, start: float, end: float, limit: int = 20) -> list:
        inside = [c for c in self.chunks if c["end"] >= start and c["start"] <= end]
        if len(inside) > limit:  # keep it evenly spread instead of cutting off the end
            step = len(inside) / limit
            inside = [inside[int(i * step)] for i in range(limit)]
        return inside

    # ---- generation
    def ask(self, question: str, history=None) -> dict:
        """Returns {"answer": str, "sources": [{"start","end","time","text"}]}"""
        hint = parse_time_hint(question)
        if hint:
            selected = self.chunks_in_range(*hint)
            if not selected:
                return {"answer": "There is no transcript for that part of the video.", "sources": []}
            query = question
        else:
            query = self.rewrite_query(question, history)
            selected = self.retrieve(query)

        if not selected:
            return {"answer": NOT_FOUND, "sources": []}

        context = "\n\n".join(
            f"[S{n}] ({format_time(c['start'])}-{format_time(c['end'])}) {c['text']}"
            for n, c in enumerate(selected, start=1)
        )
        raw = llm_text(ANSWER_PROMPT.format(not_found=NOT_FOUND, context=context), query)

        if "could not find this information" in raw.lower():
            return {"answer": raw, "sources": []}

        # Timestamps come from OUR metadata. The LLM only says which excerpt it used.
        cited = []
        for group in re.findall(r"\[([^\]]*)\]", raw):
            for num in re.findall(r"S(\d+)", group):
                n = int(num)
                if 1 <= n <= len(selected) and n not in cited:
                    cited.append(n)

        def _times(match):
            nums = [int(x) for x in re.findall(r"S(\d+)", match.group(0))]
            stamps = [format_time(selected[n - 1]["start"]) for n in nums if 1 <= n <= len(selected)]
            return f"({', '.join(stamps)})" if stamps else ""

        answer = re.sub(r"(?:\[\s*S\d+(?:\s*,\s*S\d+)*\s*\]\s*)+", lambda m: _times(m) + " ", raw)
        answer = re.sub(r"\s+([.,;:!?])", r"\1", answer).strip()

        used = [selected[n - 1] for n in cited] or selected[:2]
        sources = [
            {
                "start": c["start"],
                "end": c["end"],
                "time": f"{format_time(c['start'])} - {format_time(c['end'])}",
                "text": c["text"],
            }
            for c in sorted(used, key=lambda c: c["start"])
        ]
        return {"answer": answer, "sources": sources}


# ---------------------------------------------------------------- public functions used by main.py / app.py
def build_rag_chain(segments: list, video_id: str) -> VideoRAG:
    """Index a new video and return the object you ask questions to."""
    return VideoRAG(build_vector_store(segments, video_id))


def load_rag_chain(video_id: str) -> VideoRAG:
    """Reopen a previously indexed video (no re-transcription needed)."""
    return VideoRAG(load_vector_store(video_id))


def ask_question(rag: VideoRAG, question: str, history=None) -> dict:
    print(f"Question : {question}")
    result = rag.ask(question, history)
    print(f"answer :{result['answer']}")
    return result