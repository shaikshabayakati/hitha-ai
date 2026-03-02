"""
Live Calling Agent - FastAPI WebSocket Server
Handles real-time audio streaming, STT, LLM, and TTS pipeline.
"""

import asyncio
import json
import io
import tempfile
import os
import wave
import struct
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from brain import AgentBrain
from stt_engine import transcribe_audio
from tts_engine import synthesize_speech

load_dotenv()

app = FastAPI(title="Live Calling Agent")

# Serve static frontend files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_frontend():
    return FileResponse("static/index.html")


class CallSession:
    """Manages a single call session with conversation memory."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.brain = AgentBrain()
        self.audio_buffer = bytearray()
        self.is_agent_speaking = False
        self.cancel_response = False

    def reset_buffer(self):
        self.audio_buffer = bytearray()


# Store active sessions
sessions: dict[str, CallSession] = {}


@app.websocket("/ws/call")
async def websocket_call(websocket: WebSocket):
    await websocket.accept()
    session_id = id(websocket)
    session = CallSession(str(session_id))
    sessions[str(session_id)] = session

    await websocket.send_json({
        "type": "status",
        "message": "Connected! Start speaking..."
    })

    try:
        while True:
            data = await websocket.receive()

            if "bytes" in data:
                # Received audio chunk from the user's mic
                audio_bytes = data["bytes"]
                session.audio_buffer.extend(audio_bytes)

            elif "text" in data:
                msg = json.loads(data["text"])

                if msg.get("type") == "end_of_speech":
                    # User stopped speaking — process the buffered audio
                    if len(session.audio_buffer) < 1000:
                        session.reset_buffer()
                        continue

                    # If agent is currently speaking, cancel it (interruption)
                    if session.is_agent_speaking:
                        session.cancel_response = True
                        await websocket.send_json({
                            "type": "interrupt",
                            "message": "User interrupted, stopping response."
                        })

                    await websocket.send_json({
                        "type": "status",
                        "message": "Processing your speech..."
                    })

                    # Step 1: Speech-to-Text
                    audio_data = bytes(session.audio_buffer)
                    session.reset_buffer()

                    try:
                        transcript, detected_lang = await asyncio.to_thread(
                            transcribe_audio, audio_data
                        )
                    except Exception as e:
                        await websocket.send_json({
                            "type": "error",
                            "message": f"STT Error: {str(e)}"
                        })
                        continue

                    if not transcript or transcript.strip() == "":
                        await websocket.send_json({
                            "type": "status",
                            "message": "Couldn't understand, please try again."
                        })
                        continue

                    await websocket.send_json({
                        "type": "transcript",
                        "text": transcript,
                        "language": detected_lang,
                        "sender": "user"
                    })

                    # Step 2: LLM Response via LangChain
                    session.is_agent_speaking = True
                    session.cancel_response = False

                    try:
                        full_response = ""
                        sentence_buffer = ""

                        async for chunk in session.brain.get_response_stream(
                            transcript, detected_lang
                        ):
                            if session.cancel_response:
                                break

                            full_response += chunk
                            sentence_buffer += chunk

                            # Send text chunk to frontend for display
                            await websocket.send_json({
                                "type": "response_chunk",
                                "text": chunk
                            })

                            # When we hit a sentence boundary, synthesize TTS
                            if any(
                                sentence_buffer.rstrip().endswith(p)
                                for p in [".", "!", "?", "।", "?", "!", "।"]
                            ):
                                if session.cancel_response:
                                    break

                                # Step 3: Text-to-Speech
                                try:
                                    tts_audio = await synthesize_speech(
                                        sentence_buffer.strip(),
                                        detected_lang
                                    )
                                    if tts_audio and not session.cancel_response:
                                        await websocket.send_bytes(tts_audio)
                                except Exception as e:
                                    print(f"TTS Error: {e}")

                                sentence_buffer = ""

                        # Handle any remaining text in buffer
                        if sentence_buffer.strip() and not session.cancel_response:
                            try:
                                tts_audio = await synthesize_speech(
                                    sentence_buffer.strip(),
                                    detected_lang
                                )
                                if tts_audio:
                                    await websocket.send_bytes(tts_audio)
                            except Exception as e:
                                print(f"TTS Error: {e}")

                        # Signal end of response
                        await websocket.send_json({
                            "type": "response_end",
                            "full_text": full_response
                        })

                    except Exception as e:
                        await websocket.send_json({
                            "type": "error",
                            "message": f"LLM Error: {str(e)}"
                        })
                    finally:
                        session.is_agent_speaking = False

                elif msg.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        print(f"Session {session_id} disconnected")
    except Exception as e:
        print(f"Session {session_id} error: {e}")
    finally:
        sessions.pop(str(session_id), None)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
