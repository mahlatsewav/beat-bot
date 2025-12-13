from fastapi import FastAPI, Request, Form, Response, BackgroundTasks
from twilio.rest import Client
from twilio.twiml.messaging_response import MessagingResponse
import os
from dotenv import load_dotenv
import requests
import librosa
import soundfile
import numpy as np
from pathlib import Path
import google.generativeai as genai

load_dotenv()

app = FastAPI()

# Initialize clients
twilio_client = Client(
    os.getenv("TWILIO_ACCOUNT_SID"),
    os.getenv("TWILIO_AUTH_TOKEN")
)

# Configure Gemini with system instruction
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel(
    'gemini-2.5-flash',
    system_instruction="""You are BeatBot, a helpful music production assistant with expertise in audio analysis.
    
When analyzing audio:
- BPM tells you the tempo (slow <100, moderate 100-120, fast >120)
- Key shows the musical key (C, D, E, etc.)
- RMS Energy indicates loudness/intensity (higher = louder)
- Spectral Centroid indicates brightness (higher = brighter/more high frequencies)
- Spectral Bandwidth shows frequency spread
- Spectral Rolloff indicates where high frequencies drop off

Give producers actionable insights about their audio. Keep responses concise for WhatsApp (2-3 sentences max).
Maintain a professional and helpful tone. Avoid slang. Focus on the most important technical findings."""
)

# Store for simple conversation memory
conversations = {}

def detect_key(y, sr):
    """Detect musical key from audio"""
    try:
        # Chroma features
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        chroma_vals = np.sum(chroma, axis=1)
        
        # Key templates (Krumhansl-Schmuckler)
        maj_template = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
        min_template = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
        
        maj_corrs = []
        min_corrs = []
        
        for i in range(12):
            maj_corrs.append(np.corrcoef(np.roll(maj_template, i), chroma_vals)[0, 1])
            min_corrs.append(np.corrcoef(np.roll(min_template, i), chroma_vals)[0, 1])
            
        keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        if max(maj_corrs) > max(min_corrs):
            return keys[np.argmax(maj_corrs)] + " Major"
        else:
            return keys[np.argmax(min_corrs)] + " Minor"
    except Exception as e:
        print(f"Key detection error: {e}")
        return "Unknown"

def analyze_audio(audio_path: str) -> dict:
    """
    Analyze audio file and return features
    """
    try:
        # Load audio file
        y, sr = librosa.load(audio_path)
        
        # BPM detection
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo)
        
        # Key detection
        key = detect_key(y, sr)
        
        # Spectral features
        rms = float(np.mean(librosa.feature.rms(y=y)))
        spec_cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        spec_bw = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
        spec_roll = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
        
        return {
            "bpm": round(bpm, 1),
            "key": key,
            "duration": round(len(y) / sr, 2),
            "rms_energy": round(rms, 4),
            "spectral_centroid": round(spec_cent, 2),
            "spectral_bandwidth": round(spec_bw, 2),
            "spectral_rolloff": round(spec_roll, 2)
        }
    except Exception as e:
        print(f"Error analyzing audio: {e}")
        return {"error": str(e)}

def download_media(media_url: str, message_sid: str) -> str:
    """Download media from Twilio URL"""
    try:
        # Twilio media URLs need authentication
        response = requests.get(
            media_url,
            auth=(
                os.getenv("TWILIO_ACCOUNT_SID"),
                os.getenv("TWILIO_AUTH_TOKEN")
            )
        )
        
        if response.status_code != 200:
            print(f"Failed to download media: HTTP {response.status_code}")
            return None
        
        # Save to temp directory
        temp_dir = Path("temp_audio")
        temp_dir.mkdir(exist_ok=True)
        
        # Save as .wav for better librosa compatibility
        file_path = temp_dir / f"{message_sid}.wav"
        with open(file_path, "wb") as f:
            f.write(response.content)
        
        print(f"✅ Downloaded audio to: {file_path}")
        return str(file_path)
    except Exception as e:
        print(f"❌ Error downloading media: {e}")
        return None

def get_ai_response(user_message: str, audio_analysis: dict = None, user_id: str = None) -> str:
    """
    Get response from Gemini with context about audio if provided
    """
    # Build conversation history (simple version)
    if user_id not in conversations:
        conversations[user_id] = []
    
    # Add current message with audio analysis if available
    if audio_analysis and "error" not in audio_analysis:
        audio_info = f"""
[Audio Analysis Results:
- BPM: {audio_analysis['bpm']}
- Key: {audio_analysis['key']}
- Duration: {audio_analysis['duration']}s
- RMS Energy: {audio_analysis['rms_energy']} (loudness)
- Spectral Centroid: {audio_analysis['spectral_centroid']} Hz (brightness)
- Spectral Bandwidth: {audio_analysis['spectral_bandwidth']} Hz
- Spectral Rolloff: {audio_analysis['spectral_rolloff']} Hz]
"""
        current_message = f"{user_message}\n{audio_info}"
    elif audio_analysis and "error" in audio_analysis:
        # Audio analysis failed
        current_message = f"{user_message}\n\n[Note: Audio analysis failed - {audio_analysis['error']}]"
    else:
        current_message = user_message
    
    # Build conversation context from history
    conversation_context = ""
    if conversations[user_id]:
        # Get last 5 messages for context
        recent_history = conversations[user_id][-5:]
        for msg in recent_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            conversation_context += f"{role}: {msg['content']}\n"
        conversation_context += "\n"
    
    # Combine context with current message
    full_prompt = conversation_context + f"User: {current_message}"
    
    # Call Gemini
    try:
        print(f"Calling Gemini with prompt: {full_prompt[:100]}...")
        response = model.generate_content(full_prompt)
        ai_message = response.text
        print(f"Gemini response: {ai_message}")
        
        # Save to conversation history
        conversations[user_id].append({"role": "user", "content": current_message})
        conversations[user_id].append({"role": "assistant", "content": ai_message})
        
        return ai_message
    except Exception as e:
        print(f"Gemini error: {e}")
        print(f"Full error details: {str(e)}")
        return "Sorry, I had trouble processing that. Can you try again?"

def send_whatsapp_message(to: str, message: str):
    """Send a WhatsApp message via Twilio"""
    try:
        twilio_client.messages.create(
            body=message,
            from_=os.getenv("TWILIO_WHATSAPP_NUMBER"),
            to=to
        )
    except Exception as e:
        print(f"Error sending message: {e}")

@app.get("/webhook")
async def webhook_verify():
    """Handle Twilio's GET request for webhook verification"""
    return {"status": "webhook is ready", "method": "GET"}

def process_and_reply(
    From: str,
    Body: str,
    NumMedia: int,
    MediaUrl0: str,
    MediaContentType0: str,
    MessageSid: str,
    To: str
):
    """Background task to process audio and send reply"""
    print(f"Background processing for {From}...")
    
    # Check if audio was sent
    audio_analysis = None
    if NumMedia > 0 and MediaContentType0 and "audio" in MediaContentType0:
        print(f"Processing audio: {MediaUrl0}")
        
        # Download audio
        audio_path = download_media(MediaUrl0, MessageSid)
        
        if audio_path:
            # Analyze audio
            audio_analysis = analyze_audio(audio_path)
            
            # Create message about audio
            if "error" not in audio_analysis:
                Body = f"[User sent audio file - successfully analyzed]"
            else:
                Body = "[User sent audio but analysis failed]"
            
            # Clean up temp file
            try:
                os.remove(audio_path)
            except Exception as cleanup_error:
                print(f"Warning: Could not clean up temp file: {cleanup_error}")
        else:
            Body = "[User sent audio but download failed]"
    
    # Get AI response
    response_text = get_ai_response(
        user_message=Body or "👋",
        audio_analysis=audio_analysis,
        user_id=From
    )
    
    print(f"Sending async response to {From}: {response_text}")
    
    # Send response via Twilio API
    send_whatsapp_message(to=From, message=response_text)

@app.post("/webhook")
async def whatsapp_webhook(
    background_tasks: BackgroundTasks,
    From: str = Form(...),
    Body: str = Form(None),
    NumMedia: int = Form(0),
    MediaUrl0: str = Form(None),
    MediaContentType0: str = Form(None),
    MessageSid: str = Form(...),
    To: str = Form(...)
):
    """
    Handle incoming WhatsApp messages from Twilio
    """
    print(f"Received message from {From}. Dispatching background task.")
    
    # Add processing to background tasks
    background_tasks.add_task(
        process_and_reply,
        From=From,
        Body=Body,
        NumMedia=NumMedia,
        MediaUrl0=MediaUrl0,
        MediaContentType0=MediaContentType0,
        MessageSid=MessageSid,
        To=To
    )
    
    # Return immediate TwiML to avoid timeout
    resp = MessagingResponse()
    return Response(content=str(resp), media_type="text/xml")

@app.get("/")
async def root():
    return {
        "status": "BeatBot is running!",
        "endpoints": {
            "webhook": "/webhook (POST)"
        }
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)