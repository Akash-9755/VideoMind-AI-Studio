from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

WINDOW_SECONDS = 45   # each searchable chunk covers about this much video
MAX_CHARS = 900       # ...or this much text, whichever comes first
OVERLAP_SEGMENTS = 1  # the last sentence of a chunk is repeated at the start of the next one


def format_time(seconds) -> str:
    """75 -> '01:15', 3725 -> '1:02:05'"""
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def collection_name(video_id: str) -> str:
    # video_id is a short hex hash, so "vid_<hash>" always satisfies Chroma's naming rules
    return f"vid_{video_id}"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def segments_to_windows(
    segments: list,
    window_seconds: int = WINDOW_SECONDS,
    max_chars: int = MAX_CHARS,
    overlap: int = OVERLAP_SEGMENTS,
) -> list:
    """
    Group small timed segments into search chunks of about `window_seconds`.
    Every chunk remembers where it starts and ends in the video, which is what makes
    timestamp answers possible. Returns [{"text", "start", "end"}, ...]
    """
    segments = [s for s in segments if s["text"].strip()]
    windows = []
    i, n = 0, len(segments)

    while i < n:
        start = segments[i]["start"]
        parts, chars, j = [], 0, i

        while j < n:
            seg = segments[j]
            parts.append(seg["text"].strip())
            chars += len(seg["text"])
            j += 1
            if seg["end"] - start >= window_seconds or chars >= max_chars:
                break

        windows.append({"text": " ".join(parts), "start": start, "end": segments[j - 1]["end"]})

        if j >= n:
            break
        i = max(j - overlap, i + 1)  # always move forward, so the loop cannot get stuck

    return windows


def build_vector_store(segments: list, video_id: str) -> Chroma:
    print(f"Building vector store for video {video_id}")

    windows = segments_to_windows(segments)

    docs = [
        Document(
            page_content=w["text"],
            metadata={
                "chunk_index": i,
                "video_id": video_id,
                "start": float(w["start"]),
                "end": float(w["end"]),
            },
        )
        for i, w in enumerate(windows)
    ]

    embeddings = get_embeddings()
    name = collection_name(video_id)

    # Re-analyzing the same video must not create duplicate chunks: wipe its old collection first.
    try:
        Chroma(
            collection_name=name,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR,
        ).delete_collection()
    except Exception:
        pass  # nothing to delete the first time

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=name,
        persist_directory=CHROMA_DIR,
    )

    return vector_store


def load_vector_store(video_id: str) -> Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=collection_name(video_id),
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    return vector_store


def get_all_chunks(vector_store: Chroma) -> list:
    """Every stored chunk in video order. Needed for keyword search and neighbor chunks."""
    data = vector_store.get(include=["documents", "metadatas"])
    chunks = [
        {
            "text": doc,
            "start": meta["start"],
            "end": meta["end"],
            "chunk_index": meta["chunk_index"],
        }
        for doc, meta in zip(data["documents"], data["metadatas"])
    ]
    chunks.sort(key=lambda c: c["chunk_index"])
    return chunks