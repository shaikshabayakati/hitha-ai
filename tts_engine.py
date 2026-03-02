"""
Text-to-Speech Engine using Edge-TTS (Microsoft, free, no API key needed).
Supports high-quality Indian language voices.
"""

import edge_tts
import io

# Voice mapping for Indian languages
# Microsoft has high-quality neural voices for all major Indian languages
VOICE_MAP = {
    "hi": "hi-IN-SwaraNeural",       # Hindi - Female
    "ta": "ta-IN-PallaviNeural",      # Tamil - Female  
    "te": "te-IN-ShrutiNeural",       # Telugu - Female
    "bn": "bn-IN-TanishaaNeural",     # Bengali - Female
    "mr": "mr-IN-AarohiNeural",       # Marathi - Female
    "gu": "gu-IN-DhwaniNeural",       # Gujarati - Female
    "kn": "kn-IN-SapnaNeural",        # Kannada - Female
    "ml": "ml-IN-SobhanaNeural",      # Malayalam - Female
    "pa": "pa-IN-GurpreetNeural",     # Punjabi - Male (no female available)
    "ur": "ur-IN-GulNeural",          # Urdu - Female
    "en": "en-IN-NeerjaNeural",       # English (Indian accent) - Female
}

# Male voice alternatives (if you want to switch)
MALE_VOICE_MAP = {
    "hi": "hi-IN-MadhurNeural",
    "ta": "ta-IN-ValluvarNeural",
    "te": "te-IN-MohanNeural",
    "bn": "bn-IN-BashkarNeural",
    "mr": "mr-IN-ManoharNeural",
    "gu": "gu-IN-NiranjanNeural",
    "kn": "kn-IN-GaganNeural",
    "ml": "ml-IN-MidhunNeural",
    "en": "en-IN-PrabhatNeural",
}


async def synthesize_speech(text: str, language: str, use_male_voice: bool = False) -> bytes:
    """
    Convert text to speech audio bytes using Edge TTS.
    
    Args:
        text: The text to convert to speech.
        language: Language code (e.g., 'hi', 'en', 'ta').
        use_male_voice: Whether to use the male voice variant.
        
    Returns:
        Audio bytes in MP3 format.
    """
    if not text or not text.strip():
        return b""

    # Select voice based on language
    voice_map = MALE_VOICE_MAP if use_male_voice else VOICE_MAP
    voice = voice_map.get(language, VOICE_MAP.get("en", "en-IN-NeerjaNeural"))

    print(f"[TTS] Voice: {voice} | Text: {text[:60]}...")

    # Generate speech
    communicate = edge_tts.Communicate(text=text, voice=voice, rate="+0%")

    audio_buffer = io.BytesIO()

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_buffer.write(chunk["data"])

    audio_bytes = audio_buffer.getvalue()
    print(f"[TTS] Generated {len(audio_bytes)} bytes of audio")

    return audio_bytes


async def list_available_voices():
    """List all available Indian voices (useful for debugging)."""
    voices = await edge_tts.list_voices()
    indian_voices = [v for v in voices if "IN" in v["Locale"]]
    
    print("\n=== Available Indian Voices ===")
    for v in indian_voices:
        print(f"  {v['ShortName']} - {v['Locale']} - {v['Gender']}")
    print(f"Total: {len(indian_voices)} voices\n")
    
    return indian_voices
