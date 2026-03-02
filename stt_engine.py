"""
Speech-to-Text Engine using Faster-Whisper (runs locally, free).
Optimized for Indian languages and Hinglish.
"""

import tempfile
import os
import io
import wave
import struct
from faster_whisper import WhisperModel

# Language mapping for Indian languages
INDIAN_LANGUAGES = {
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ur": "Urdu",
    "en": "English",
}

# Load model once at startup
# Use "base" for speed, "small" for accuracy, "medium" for best Indian language support
# "base" is good enough for most cases and runs fast on CPU
print("Loading Whisper model... (this may take a moment on first run)")
model = WhisperModel("base", device="cpu", compute_type="int8")
print("Whisper model loaded!")


def transcribe_audio(audio_bytes: bytes) -> tuple[str, str]:
    """
    Transcribe raw audio bytes to text.
    
    Args:
        audio_bytes: Raw PCM audio bytes (16-bit, 16kHz, mono) from the browser.
        
    Returns:
        Tuple of (transcript_text, detected_language_code)
    """
    # Save audio bytes to a temporary WAV file
    temp_path = None
    try:
        # Create a proper WAV file from raw PCM data
        temp_fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(temp_fd)

        with wave.open(temp_path, "wb") as wav_file:
            wav_file.setnchannels(1)        # Mono
            wav_file.setsampwidth(2)        # 16-bit
            wav_file.setframerate(16000)    # 16kHz
            wav_file.writeframes(audio_bytes)

        # Transcribe with language auto-detection
        segments, info = model.transcribe(
            temp_path,
            beam_size=5,
            language=None,  # Auto-detect language
            vad_filter=True,  # Built-in VAD to skip silence
            vad_parameters=dict(
                min_silence_duration_ms=500,
                speech_pad_ms=300,
            ),
        )

        # Collect all segment texts
        transcript = ""
        for segment in segments:
            transcript += segment.text

        # Get detected language
        detected_lang = info.language if info.language else "en"
        lang_name = INDIAN_LANGUAGES.get(detected_lang, detected_lang)

        print(f"[STT] Detected: {lang_name} ({detected_lang})")
        print(f"[STT] Transcript: {transcript.strip()}")

        return transcript.strip(), detected_lang

    finally:
        # Clean up temp file
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
