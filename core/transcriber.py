import os
import whisper
import requests
import streamlit as st
from dotenv import load_dotenv
from pydub import AudioSegment

from utile.audio_processor import CHUNK_MINUTES

# Load local .env file
load_dotenv()

SARVAM_PIECE_SECONDS = 25

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")


def _read_sarvam_key():
    """API key from environment/.env first, then Streamlit secrets. None if neither has it."""
    key = os.getenv("SARVAM_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("SARVAM_API_KEY", None)
    except Exception:
        return None


SARVAM_API_KEY = _read_sarvam_key()

SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

_model = None


def load_model():

    global _model

    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL} ...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")
    return _model


# A "segment" is one small piece of speech with its time in the WHOLE video:
#   {"text": "...", "start": 12.5, "end": 18.0}      (seconds)


def transcribe_chunk_whisper(chunk_path: str, offset: float = 0.0) -> list:
    """Whisper already gives start/end for every sentence. offset = where this chunk begins in the video."""
    model = load_model()

    result = model.transcribe(chunk_path, task="transcribe")

    segments = []
    for seg in result.get("segments", []):
        text = seg["text"].strip()
        if text:
            segments.append({"text": text, "start": offset + seg["start"], "end": offset + seg["end"]})
    return segments


def _send_to_sarvam(piece_path: str) -> str:
    """Send one ≤30s WAV file to Sarvam and return the English transcript."""
    headers = {"api-subscription-key": SARVAM_API_KEY}

    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL, "with_diarization": "false"}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\n❌ Sarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str, offset: float = 0.0) -> list:
    """
    Sarvam sync API only accepts ≤30s audio. We split this chunk into 25-second pieces and
    send each separately. Every piece becomes one segment, and its start time is known exactly
    (offset + piece number * 25s), so the timestamps are accurate to about 25 seconds.
    """
    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    segments = []
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start: start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")

        try:
            print(f"  → Sarvam piece {i + 1}/{total_pieces} ...")
            text = _send_to_sarvam(piece_path).strip()
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

        if text:
            end_ms = min(start + piece_ms, len(audio))
            segments.append(
                {"text": text, "start": offset + start / 1000, "end": offset + end_ms / 1000}
            )

    return segments


def transcribe_chunk(chunk_path: str, language: str = "english", offset: float = 0.0) -> list:
    """
    Route one chunk to Whisper or Sarvam depending on language choice.
    - english  → Whisper (local model)
    - hinglish → Sarvam (translates to English while transcribing)
    """
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path, offset)
    return transcribe_chunk_whisper(chunk_path, offset)


def transcribe_all(chunks: list, language: str = "english", on_progress=None) -> list:
    """Returns ONE list of segments for the whole video, with times counted from the video start."""

    all_segments = []

    engine = "Sarvam AI" if language.lower() == "hinglish" else "Whisper"
    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):

        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        if on_progress:
            on_progress(f"Part {i + 1} of {len(chunks)}")

        offset = i * CHUNK_MINUTES * 60  # every chunk except the last is exactly CHUNK_MINUTES long
        all_segments.extend(transcribe_chunk(chunk, language=language, offset=offset))

    print("Transcription complete.")

    return all_segments


def segments_to_text(segments: list) -> str:
    """Plain transcript (no times), for word counts, the title and the summary."""
    return " ".join(seg["text"] for seg in segments).strip()