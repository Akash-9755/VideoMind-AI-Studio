import json
import random
import re

from core.rag_engine import llm_text
from core.vector_store import format_time

# ====================================================================== helpers
def _parse_json(text: str):
    """Pull the first JSON object/array out of an LLM reply (handles ```json fences and extra words)."""
    text = text.strip()
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No JSON found in the model reply")


def _ask_json(system: str, human: str, tries: int = 3):
    last_error = None
    for _ in range(tries):
        try:
            return _parse_json(llm_text(system, human, temperature=0.3))
        except Exception as exc:
            last_error = exc
    raise last_error


def timed_transcript(segments: list) -> str:
    """One line per segment: '[01:15] text'. Shown in the Transcript tab."""
    return "\n".join(f"[{format_time(s['start'])}] {s['text']}" for s in segments)


# ====================================================================== 1. time blocks
def build_time_blocks(segments: list, min_seconds: int = 120, max_seconds: int = 420, max_blocks: int = 20) -> list:
    """
    Cut the video into consecutive time sections (about 2 to 7 minutes each).
    Notes and quiz questions are made per section, so every one knows its time range.
    Returns [{"start", "end", "text"}, ...]
    """
    segments = [s for s in segments if s["text"].strip()]
    if not segments:
        return []

    total = segments[-1]["end"] - segments[0]["start"]
    block_len = min(max(total / 8, min_seconds), max_seconds)
    if total / block_len > max_blocks:
        block_len = total / max_blocks

    blocks, current = [], []
    for seg in segments:
        if current and seg["start"] - current[0]["start"] >= block_len:
            blocks.append(current)
            current = []
        current.append(seg)
    if current:
        blocks.append(current)

    return [
        {
            "start": b[0]["start"],
            "end": b[-1]["end"],
            "text": " ".join(s["text"] for s in b),
        }
        for b in blocks
    ]


# ====================================================================== 2. smart notes + summary
NOTES_SYSTEM = """You write study notes for one section of a video transcript.
Return ONLY valid JSON, no other text, in exactly this shape:
{"heading": "short topic title (max 8 words)", "points": ["key point", "key point"]}
Give 3 to 5 clear, specific points. Use only what is in the transcript."""


def make_notes(blocks: list, on_progress=None) -> list:
    """One entry per time section: {"start", "end", "heading", "points"}"""
    notes = []
    for i, block in enumerate(blocks):
        if on_progress:
            on_progress(f"Notes for section {i + 1} of {len(blocks)}")
        try:
            data = _ask_json(NOTES_SYSTEM, block["text"][:12000])
            heading = str(data.get("heading", "")).strip() or f"Part {i + 1}"
            points = [str(p).strip() for p in data.get("points", []) if str(p).strip()]
        except Exception as exc:
            print(f"Notes failed for section {i + 1}: {exc}")
            heading, points = f"Part {i + 1}", ["Notes for this section could not be generated."]
        notes.append({"start": block["start"], "end": block["end"], "heading": heading, "points": points})
    return notes


def notes_to_markdown(notes: list) -> str:
    parts = []
    for n in notes:
        parts.append(f"### {format_time(n['start'])} – {format_time(n['end'])} · {n['heading']}")
        parts.extend(f"- {p}" for p in n["points"])
        parts.append("")
    return "\n".join(parts).strip()


SUMMARY_SYSTEM = """You are an expert at summarizing videos. You get section-by-section notes of one video
(each with its time range). Write the final summary as 5 to 8 clear bullet points that mention
roughly where in the video each idea appears, like "(00:00-05:10)". Return only the bullet points."""


def summarize(notes: list) -> str:
    """Overall summary built from the notes (one LLM call instead of one per chunk)."""
    outline = notes_to_markdown(notes)
    return llm_text(SUMMARY_SYSTEM, outline)


def generate_title(transcript: str) -> str:
    return llm_text(
        "Based on the video transcript, generate a short clear video title (max 8 words). "
        "Only return the title, nothing else.",
        transcript[:2000],
    ).strip().strip('"')


# ====================================================================== 3. quiz
DIFFICULTY = {
    "easy": "Ask direct recall questions about facts that are clearly stated.",
    "medium": "Ask questions that test understanding of how and why, not just recall.",
    "hard": "Ask questions that need reasoning, comparison or inference. Make the wrong options convincing.",
}

QUIZ_SYSTEM = """You write multiple-choice quiz questions from one section of a video transcript.
{difficulty}
Return ONLY valid JSON, no other text, in exactly this shape:
{{"questions": [{{"question": "...", "options": ["A text", "B text", "C text", "D text"], "answer_index": 0, "explanation": "one sentence"}}]}}
Rules: write exactly {count} question(s); exactly 4 options each; answer_index is the position (0 to 3) of the
correct option; use ONLY facts from the transcript; never write "all of the above"."""


def _clean_question(q):
    """Keep a question only if it is complete and valid (returns None otherwise); shuffles the options."""
    try:
        question = str(q["question"]).strip()
        options = [str(o).strip() for o in q["options"]]
        answer = q["answer_index"]
        if isinstance(answer, str):
            letter = answer.strip().upper()
            answer = "ABCD".index(letter) if letter in ("A", "B", "C", "D") else int(letter)
        answer = int(answer)
        explanation = str(q.get("explanation", "")).strip()
    except Exception:
        return None

    if not question or len(options) != 4 or not all(options) or not 0 <= answer <= 3:
        return None
    if len({o.lower() for o in options}) != 4:
        return None

    correct = options[answer]
    random.shuffle(options)  # models like to put the right answer first
    return {
        "question": question,
        "options": options,
        "answer_index": options.index(correct),
        "explanation": explanation,
    }


def generate_quiz(blocks: list, num_questions: int = 5, difficulty: str = "medium") -> list:
    """
    Spreads the questions evenly over the video. Each question comes from one time section,
    so it carries that section's start/end for the 'review this part' button.
    """
    if not blocks:
        raise RuntimeError("There is no transcript to make a quiz from.")

    n_blocks = min(num_questions, len(blocks))
    if n_blocks == 1:
        picks = [len(blocks) // 2]
    else:
        picks = sorted({round(i * (len(blocks) - 1) / (n_blocks - 1)) for i in range(n_blocks)})

    base, extra = divmod(num_questions, len(picks))
    counts = [base + (1 if i < extra else 0) for i in range(len(picks))]

    quiz = []
    for idx, count in zip(picks, counts):
        block = blocks[idx]
        system = QUIZ_SYSTEM.format(difficulty=DIFFICULTY.get(difficulty.lower(), DIFFICULTY["medium"]), count=count)
        try:
            data = _ask_json(system, block["text"][:8000])
            raw = data["questions"] if isinstance(data, dict) else data
        except Exception as exc:
            print(f"Quiz generation failed for a section: {exc}")
            continue
        for q in raw:
            cleaned = _clean_question(q)
            if cleaned:
                cleaned["start"], cleaned["end"] = block["start"], block["end"]
                quiz.append(cleaned)

    if not quiz:
        raise RuntimeError("Could not generate a quiz. Please try again.")
    return quiz[:num_questions]