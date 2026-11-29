import hashlib
import os

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloades"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# Length of each audio part. The transcriber uses this to know where each part starts in the video.
CHUNK_MINUTES = 10


# ---------------------------------------------------------------- video id helpers
def make_video_id(text: str) -> str:
    """Short, stable ID from any text. Hex only, so it is always a valid Chroma name part."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def hash_file(path: str, max_bytes: int = 5 * 1024 * 1024) -> str:
    """ID for a local file, based on its CONTENT (size + first few MB), not its name.
    Uploads are saved under temporary names, so a name-based ID would change every time."""
    h = hashlib.sha1()
    h.update(str(os.path.getsize(path)).encode("utf-8"))
    with open(path, "rb") as f:
        h.update(f.read(max_bytes))
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- ffmpeg location
def get_ffmpeg_dir():
    """Folder that contains ffmpeg/ffprobe, read from FFMPEG_LOCATION in .env.
    Returns None when not set, which means 'use whatever is on the system PATH'."""
    return os.getenv("FFMPEG_LOCATION") or None


def configure_ffmpeg():
    """Make pydub use the same ffmpeg as yt-dlp (needed when ffmpeg is not on PATH)."""
    folder = get_ffmpeg_dir()
    if folder:
        ext = ".exe" if os.name == "nt" else ""
        AudioSegment.converter = os.path.join(folder, "ffmpeg" + ext)
        AudioSegment.ffprobe = os.path.join(folder, "ffprobe" + ext)


# ---------------------------------------------------------------- input handling
def download_youtube_audio(url: str):
    """Download a YouTube video's audio as WAV."""

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s"),
        "noplaylist": True,
        "js_runtimes": {
            "node": {}
        },
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "quiet": False,
        "verbose": True,
        "no_warnings": False,
    }

    ffmpeg_dir = get_ffmpeg_dir()
    if ffmpeg_dir:
        ydl_opts["ffmpeg_location"] = ffmpeg_dir

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"

    video_id = make_video_id(info.get("id") or url)

    if not os.path.exists(filename):
        raise FileNotFoundError(f"Downloaded WAV file not found: {filename}")

    return filename, video_id


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)  # 16khz
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = CHUNK_MINUTES) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start: start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)

    return chunks


def process_input(source: str):
    """Returns (chunk_paths, video_id)."""
    configure_ffmpeg()
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path, video_id = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        video_id = hash_file(source)  # hash the ORIGINAL file, before conversion
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready - {len(chunks)} chunk(s) created.")
    return chunks, video_id
