from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
import time
from typing import Dict, List
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Store chat history per session
sessions: Dict[str, List[dict]] = {}

# -----------------------------
# Request Schemas
# -----------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: str

class ResetRequest(BaseModel):
    session_id: str


# -----------------------------
# Root Endpoint (optional)
# -----------------------------
@app.get("/")
def home():
    return {"message": "Chatbot API is running 🚀"}


# -----------------------------
# Chat Endpoint
# -----------------------------
@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        start_time = time.time()

        # Initialize session
        if req.session_id not in sessions:
            sessions[req.session_id] = [
                {"role": "system", "content": "You are a helpful chatbot."}
            ]

        # Add user message
        sessions[req.session_id].append({
            "role": "user",
            "content": req.message
        })

        # Call Groq API
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=sessions[req.session_id]
        )

        # Safe extraction
        reply = (
            response.choices[0].message.content
            if response.choices else "No response"
        )

        # Add assistant reply
        sessions[req.session_id].append({
            "role": "assistant",
            "content": reply
        })

        latency = time.time() - start_time

        return {
            "response": reply,
            "latency": round(latency, 3),
            "tokens_used": getattr(response.usage, "total_tokens", 0),
            "model": "llama-3.1-8b-instant",
            "session_id": req.session_id
        }

    except Exception as e:
        print("🔥 ERROR:", str(e))  # Check terminal
        return {
            "error": str(e)
        }


# -----------------------------
# Reset Endpoint
# -----------------------------
@app.post("/reset")
async def reset_session(req: ResetRequest):
    if req.session_id in sessions:
        del sessions[req.session_id]
    return {"message": f"Session {req.session_id} reset successful"}