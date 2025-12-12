from fastapi import FastAPI, Request, Form, Response
from twilio.rest import Client
from twilio.twiml.messaging_response import MessagingResponse
import os
from dotenv import load_dotenv
import requests
import librosa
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
Be friendly and use producer slang when appropriate. Focus on the most important findings."""
)

# Store for simple conversation memory
conversations = {}

def analyze_audio(audio_path: str) -> dict:
    """
    Analyze audio file and return features
    TODO: Add your existing audio analysis code from wav-detector here
    """
    try:
        # Load audio file
        y, sr = librosa.load(audio_path)
        
        # BPM detection
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(tempo)
        
        # TODO: Add key detection (if you have this from your project)
        # key = detect_key(y, sr)
        
        # TODO: Add RMS energy calculation
        # rms = librosa.feature.rms(y=y)[0].mean()
        
        return {
            "bpm": round(bpm, 1),
            "duration": round(len(y) / sr, 2),
            # Add more features as you build them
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
        
        # Save to temp directory
        temp_dir = Path("temp_audio")
        temp_dir.mkdir(exist_ok=True)
        
        file_path = temp_dir / f"{message_sid}.mp3"
        with open(file_path, "wb") as f:
            f.write(response.content)
        
        return str(file_path)
    except Exception as e:
        print(f"Error downloading media: {e}")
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

@app.post("/webhook")
async def whatsapp_webhook(
    From: str = Form(...),
    Body: str = Form(None),
    NumMedia: int = Form(0),
    MediaUrl0: str = Form(None),
    MediaContentType0: str = Form(None),
    MessageSid: str = Form(...)
):
    """
    Handle incoming WhatsApp messages from Twilio
    """
    print(f"Received message from {From}: {Body}")
    print(f"Media count: {NumMedia}")
    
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
                Body = f"[User sent audio file]"
            else:
                Body = "[User sent audio but analysis failed]"
            
            # Clean up temp file
            try:
                os.remove(audio_path)
            except:
                pass
    
    # Get AI response
    response_text = get_ai_response(
        user_message=Body or "👋",
        audio_analysis=audio_analysis,
        user_id=From
    )
    
    print(f"Sending response: {response_text}")
    
    # Send response back
    resp = MessagingResponse()
    resp.message(response_text)
    
    response_xml = str(resp)
    print(f"TwiML response: {response_xml}")
    
    # Return with correct Content-Type for Twilio
    return Response(content=response_xml, media_type="text/xml")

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