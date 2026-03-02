/**
 * AI Voice Agent — Frontend Client
 * Handles mic capture, WebSocket audio streaming, silence detection, and playback.
 */

// ===== STATE =====
let isCallActive = false;
let ws = null;
let mediaStream = null;
let audioContext = null;
let scriptProcessor = null;
let silenceTimer = null;
let isSpeaking = false;
let audioQueue = [];
let isPlayingAudio = false;

// ===== CONFIG =====
const SILENCE_THRESHOLD = 0.01;       // Volume level below which we consider silence
const SILENCE_DURATION_MS = 1500;      // How long silence must last before we cut
const SAMPLE_RATE = 16000;             // Whisper expects 16kHz

// ===== DOM ELEMENTS =====
const callBtn = document.getElementById('callBtn');
const phoneIcon = document.getElementById('phoneIcon');
const statusRing = document.getElementById('statusRing');
const statusText = document.getElementById('statusText');
const statusIcon = document.getElementById('statusIcon');
const chatMessages = document.getElementById('chatMessages');
const controlsHint = document.getElementById('controlsHint');
const detectedLanguage = document.getElementById('detectedLanguage');
const badgeDot = document.querySelector('.badge-dot');

// ===== MAIN TOGGLE =====
function toggleCall() {
    if (isCallActive) {
        endCall();
    } else {
        startCall();
    }
}

// ===== START CALL =====
async function startCall() {
    try {
        // Request microphone permission
        mediaStream = await navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                sampleRate: SAMPLE_RATE,
                echoCancellation: true,
                noiseSuppression: true,
                autoGainControl: true,
            }
        });

        // Connect WebSocket
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        ws = new WebSocket(`${protocol}//${window.location.host}/ws/call`);
        ws.binaryType = 'arraybuffer';

        ws.onopen = () => {
            console.log('WebSocket connected');
            isCallActive = true;
            updateUI('listening');
            startAudioCapture();
        };

        ws.onmessage = handleServerMessage;

        ws.onclose = () => {
            console.log('WebSocket closed');
            if (isCallActive) endCall();
        };

        ws.onerror = (e) => {
            console.error('WebSocket error:', e);
            setStatus('Connection error. Try again.', 'idle');
        };

    } catch (err) {
        console.error('Mic access denied:', err);
        setStatus('Microphone access denied!', 'idle');
    }
}

// ===== END CALL =====
function endCall() {
    isCallActive = false;

    // Stop audio capture
    if (scriptProcessor) {
        scriptProcessor.disconnect();
        scriptProcessor = null;
    }
    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }

    // Close WebSocket
    if (ws) {
        ws.close();
        ws = null;
    }

    // Clear silence timer
    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }

    // Clear audio queue
    audioQueue = [];
    isPlayingAudio = false;

    updateUI('idle');
    addSystemMessage('Call ended');
}

// ===== AUDIO CAPTURE =====
function startAudioCapture() {
    audioContext = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: SAMPLE_RATE
    });

    const source = audioContext.createMediaStreamSource(mediaStream);

    // ScriptProcessor for raw PCM access (deprecated but widely supported)
    // Buffer size 4096 gives us ~256ms chunks at 16kHz
    scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);

    let speechDetected = false;

    scriptProcessor.onaudioprocess = (event) => {
        if (!isCallActive || !ws || ws.readyState !== WebSocket.OPEN) return;

        const inputData = event.inputBuffer.getChannelData(0);

        // Calculate volume (RMS)
        let sum = 0;
        for (let i = 0; i < inputData.length; i++) {
            sum += inputData[i] * inputData[i];
        }
        const rms = Math.sqrt(sum / inputData.length);

        if (rms > SILENCE_THRESHOLD) {
            // User is speaking
            speechDetected = true;
            isSpeaking = true;

            // Clear any pending silence timer
            if (silenceTimer) {
                clearTimeout(silenceTimer);
                silenceTimer = null;
            }

            // Convert Float32 to Int16 PCM and send
            const pcmData = float32ToInt16(inputData);
            ws.send(pcmData.buffer);

        } else if (speechDetected && isSpeaking) {
            // Still capture during potential silence gap
            const pcmData = float32ToInt16(inputData);
            ws.send(pcmData.buffer);

            // Start silence timer
            if (!silenceTimer) {
                silenceTimer = setTimeout(() => {
                    // Silence detected — end of speech turn
                    isSpeaking = false;
                    speechDetected = false;
                    silenceTimer = null;

                    // Tell server user stopped speaking
                    if (ws && ws.readyState === WebSocket.OPEN) {
                        ws.send(JSON.stringify({ type: 'end_of_speech' }));
                        updateUI('processing');
                    }
                }, SILENCE_DURATION_MS);
            }
        }
    };

    source.connect(scriptProcessor);
    scriptProcessor.connect(audioContext.destination);
}

// ===== FLOAT32 → INT16 PCM =====
function float32ToInt16(float32Array) {
    const int16Array = new Int16Array(float32Array.length);
    for (let i = 0; i < float32Array.length; i++) {
        let s = Math.max(-1, Math.min(1, float32Array[i]));
        int16Array[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }
    return int16Array;
}

// ===== HANDLE SERVER MESSAGES =====
function handleServerMessage(event) {
    if (event.data instanceof ArrayBuffer) {
        // Audio bytes (TTS response) — queue for playback
        audioQueue.push(event.data);
        if (!isPlayingAudio) {
            playNextAudio();
        }
        return;
    }

    // JSON message
    const msg = JSON.parse(event.data);

    switch (msg.type) {
        case 'status':
            setStatus(msg.message);
            break;

        case 'transcript':
            if (msg.sender === 'user') {
                addMessage(msg.text, 'user');
                if (msg.language) {
                    updateLanguage(msg.language);
                }
            }
            break;

        case 'response_chunk':
            // Append to current agent message
            appendAgentChunk(msg.text);
            break;

        case 'response_end':
            finalizeAgentMessage();
            break;

        case 'interrupt':
            stopAudioPlayback();
            setStatus('Listening...');
            updateUI('listening');
            break;

        case 'error':
            setStatus(msg.message);
            updateUI('listening');
            break;

        case 'pong':
            break;
    }
}

// ===== AUDIO PLAYBACK =====
async function playNextAudio() {
    if (audioQueue.length === 0) {
        isPlayingAudio = false;
        if (isCallActive) updateUI('listening');
        return;
    }

    isPlayingAudio = true;
    updateUI('speaking');

    const audioData = audioQueue.shift();

    try {
        // Edge-TTS returns MP3 — create a blob and play via Audio element
        const blob = new Blob([audioData], { type: 'audio/mp3' });
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);

        audio.onended = () => {
            URL.revokeObjectURL(url);
            playNextAudio();
        };

        audio.onerror = () => {
            URL.revokeObjectURL(url);
            playNextAudio();
        };

        await audio.play();

    } catch (err) {
        console.error('Playback error:', err);
        playNextAudio();
    }
}

function stopAudioPlayback() {
    audioQueue = [];
    isPlayingAudio = false;
}

// ===== UI UPDATES =====
let currentAgentMsgEl = null;
let currentAgentText = '';

function updateUI(state) {
    statusRing.className = 'status-ring';
    callBtn.classList.remove('active');

    switch (state) {
        case 'idle':
            statusText.textContent = 'Press the button to start a call';
            controlsHint.textContent = 'Tap to start call';
            break;

        case 'listening':
            statusRing.classList.add('listening');
            callBtn.classList.add('active');
            statusText.textContent = 'Listening...';
            controlsHint.textContent = 'Tap to end call';
            break;

        case 'processing':
            statusRing.classList.add('processing');
            callBtn.classList.add('active');
            statusText.textContent = 'Thinking...';
            controlsHint.textContent = 'Tap to end call';
            break;

        case 'speaking':
            statusRing.classList.add('speaking');
            callBtn.classList.add('active');
            statusText.textContent = 'Agent is speaking...';
            controlsHint.textContent = 'Tap to end call';
            break;
    }
}

function setStatus(text) {
    statusText.textContent = text;
}

function addMessage(text, sender) {
    const msgEl = document.createElement('div');
    msgEl.className = `message ${sender}`;

    const label = document.createElement('span');
    label.className = 'msg-label';
    label.textContent = sender === 'user' ? 'You' : 'Agent';

    const content = document.createElement('span');
    content.textContent = text;

    msgEl.appendChild(label);
    msgEl.appendChild(content);
    chatMessages.appendChild(msgEl);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function appendAgentChunk(text) {
    if (!currentAgentMsgEl) {
        // Create new agent message bubble
        currentAgentMsgEl = document.createElement('div');
        currentAgentMsgEl.className = 'message agent';

        const label = document.createElement('span');
        label.className = 'msg-label';
        label.textContent = 'Agent';

        const content = document.createElement('span');
        content.className = 'msg-content';
        content.textContent = '';

        currentAgentMsgEl.appendChild(label);
        currentAgentMsgEl.appendChild(content);
        chatMessages.appendChild(currentAgentMsgEl);
        currentAgentText = '';
    }

    currentAgentText += text;
    currentAgentMsgEl.querySelector('.msg-content').textContent = currentAgentText;
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function finalizeAgentMessage() {
    currentAgentMsgEl = null;
    currentAgentText = '';
}

function addSystemMessage(text) {
    const msgEl = document.createElement('div');
    msgEl.className = 'message system';
    msgEl.style.cssText = 'align-self: center; background: transparent; color: var(--text-muted); font-size: 12px; text-align: center;';
    msgEl.textContent = text;
    chatMessages.appendChild(msgEl);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// Language mapping for display
const LANG_NAMES = {
    'hi': '🇮🇳 Hindi',
    'ta': '🇮🇳 Tamil',
    'te': '🇮🇳 Telugu',
    'bn': '🇮🇳 Bengali',
    'mr': '🇮🇳 Marathi',
    'gu': '🇮🇳 Gujarati',
    'kn': '🇮🇳 Kannada',
    'ml': '🇮🇳 Malayalam',
    'pa': '🇮🇳 Punjabi',
    'ur': '🇮🇳 Urdu',
    'en': '🌐 English',
};

function updateLanguage(langCode) {
    const name = LANG_NAMES[langCode] || langCode;
    detectedLanguage.textContent = name;
    badgeDot.classList.add('active');
}
