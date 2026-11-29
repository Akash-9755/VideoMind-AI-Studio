from dotenv import load_dotenv
from utile.audio_processor import process_input
from core.transcriber import transcribe_all, segments_to_text
from core.summarize import (
    build_time_blocks,
    make_notes,
    notes_to_markdown,
    summarize,
    generate_title,
    timed_transcript,
)
from core.rag_engine import build_rag_chain, ask_question


load_dotenv()


def run_pipeline(source: str, language: str = "english", on_progress=None) -> dict:
    """
    on_progress(step, detail) is optional. The UI uses it to show live progress.
    Step keys must match the STEPS list in app.py: audio, transcribe, summary, index.
    """

    def report(step: str, detail: str = ""):
        if on_progress:
            on_progress(step, detail)

    print("starting AI Video Assistant")

    report("audio")
    chunks, video_id = process_input(source)

    report("transcribe", f"Transcribing {len(chunks)} part(s)")
    segments = transcribe_all(chunks, language, on_progress=lambda d: report("transcribe", d))
    transcript = segments_to_text(segments)
    if not transcript:
        raise ValueError("No speech was found in this video.")
    print(f"raw transcription (first 300 characters ) {transcript[:300]}")

    report("summary", "Writing notes by time section")
    blocks = build_time_blocks(segments)
    notes = make_notes(blocks, on_progress=lambda d: report("summary", d))
    summary = summarize(notes)
    title = generate_title(transcript)

    report("index")
    rag_chain = build_rag_chain(segments, video_id)

    return {
        "video_id": video_id,
        "title": title,
        "transcript": transcript,
        "timed_transcript": timed_transcript(segments),
        "segments": segments,
        "blocks": blocks,
        "notes": notes,
        "notes_md": notes_to_markdown(notes),
        "summary": summary,
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":
    # CLI entry point
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip() or "english"
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print(f"\nNotes:\n{result['notes_md']}")
    print("=" * 60)

    # Chat with your video via RAG
    print("\nChat with your video (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    history = []
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("Goodbye!")
            break
        if not question:
            continue
        reply = ask_question(rag_chain, question, history)
        history += [("user", question), ("assistant", reply["answer"])]
        print(f"\nAssistant: {reply['answer']}")
        for s in reply["sources"]:
            print(f"   source: {s['time']}")
        print()