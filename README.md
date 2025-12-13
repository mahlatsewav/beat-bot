# BeatBot - AI Music Production Assistant

A WhatsApp-based conversational AI assistant for music producers, built with Google Gemini and audio analysis powered by Librosa.

## Features

- **Conversational AI**: Natural language interactions via WhatsApp
- **Audio Analysis**: Upload beats and get instant BPM, key, and energy analysis
- **Music Production Advice**: Ask questions about mixing, music theory, and production
- **Real-time Processing**: Asynchronous audio processing with immediate feedback

## Prerequisites

Before you begin, ensure you have the following:

- **Python 3.9+** installed
- A **Twilio Account** for WhatsApp Sandbox
- A **Google AI Studio API Key** (free tier available)

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/mahlatsewav/beat-bot.git
   cd beat-bot
   ```

2. **Create a virtual environment:**

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

Create a `.env` file in the root directory with your credentials:

```ini
# Twilio Configuration
TWILIO_ACCOUNT_SID=your_account_sid
TWILIO_AUTH_TOKEN=your_auth_token
TWILIO_WHATSAPP_NUMBER=whatsapp:+14155238886

# Google Gemini Configuration
GOOGLE_API_KEY=your_google_api_key
```

> **Note:** Never commit your `.env` file to version control.

## Running Locally

1. **Start the FastAPI server:**

   ```bash
   uvicorn main:app --reload
   ```

   The server will start at `http://localhost:8000`.

2. **Expose your local server:**
   Twilio needs to reach your local server. Use [ngrok](https://ngrok.com/) to create a tunnel:

   ```bash
   ngrok http 8000
   ```

3. **Configure Twilio Webhook:**
   - Go to your Twilio Console > Messaging > Try it out > Send a WhatsApp message.
   - Initialise the sandbox by sending the code provided.
   - Go to Sandbox Settings.
   - Set the "When a message comes in" URL to: `https://<your-ngrok-url>/webhook`

## How to Use

1. **Start a Conversation:**
   Send a message like "Hi" or "Can you help me mix vocals?" to the BeatBot WhatsApp number.

2. **Analyze Audio:**
   - Send an audio file (MP3, WAV, OGG) directly in the chat.
   - BeatBot will download it, analyze the BPM, Key, and Energy, and reply with technical details.

## Tech Stack

- **AI/LLM**: Google Gemini 2.5 Flash
- **Audio Processing**: Librosa, NumPy
- **Backend**: FastAPI, Python
- **Messaging**: Twilio WhatsApp API
- **Deployment**: Render

## Why I Built This

Created as part of learning conversational AI and LLM integration, combining my background in audio engineering with modern AI capabilities. This project demonstrates:

- LLM API integration and prompt engineering
- Multi-modal input handling (text + audio)
- Real-time webhook processing
- Production-ready deployment

## Future Enhancements

- Add LangChain for better conversation memory
- Implement LangGraph for multi-step agent workflows
- Add sample recommendation system using RAG
- Expand audio analysis (more features, key detection)

---

Built by [Mahlatse Lepako](https://wav.directory)
