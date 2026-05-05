from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import json

app = FastAPI()

# CRITICAL: Allow your Frontend to talk to this Backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, you'd specify your frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load your JSON Knowledge Base
with open('toxins.json') as f:
    toxin_data = json.load(f)

@app.get("/")
def home():
    return {"message": "ToxAlert API is Live", "status": "Ready"}

@app.post("/analyze")
async def analyze_toxins(user_input: list):
    # This is where you call your existing comparison logic
    # Example: Check user_input against toxin_data
    results = {"status": "success", "alerts": []}
    
    # Add your logic here...
    
    return results