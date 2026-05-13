from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from currency_detector import detect_currency
from ocr_assistant import ask_document
import uvicorn

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"status": "Taka Assistant API is running ✅"}

@app.post("/detect-currency")
async def detect_currency_endpoint(image: UploadFile = File(...)):
    try:
        image_bytes = await image.read()
        result = detect_currency(image_bytes)
        return result
    except Exception as e:
        return {
            "success": False,
            "bangla_speech": f"সমস্যা হয়েছে। আবার চেষ্টা করুন।",
            "detected_notes": [],
            "total_amount": 0,
            "error": str(e)
        }

@app.post("/ask-document")
async def ask_document_endpoint(
    image: UploadFile = File(...),
    question: str = Form(default="এই ডকুমেন্টে কী লেখা আছে?")
):
    try:
        image_bytes = await image.read()
        result = ask_document(image_bytes, question)
        return result
    except Exception as e:
        return {
            "success": False,
            "answer": "সমস্যা হয়েছে। আবার চেষ্টা করুন।",
            "language": "bangla",
            "error": str(e)
        }
import threading
import time
import requests

def keep_alive():
    while True:
        try:
            requests.get("https://taka-assistant-backend.onrender.com")
            print("✅ Keep alive ping sent")
        except:
            pass
        time.sleep(600)  # ping every 10 minutes

# Start keep alive thread
thread = threading.Thread(target=keep_alive, daemon=True)
thread.start()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)