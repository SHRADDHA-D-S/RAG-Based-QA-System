
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = os.getenv("NVIDIA_CHAT_MODEL")
URL = "https://integrate.api.nvidia.com/v1/chat/completions"

if not API_KEY:
    raise ValueError("NVIDIA_API_KEY is missing from .env")

if not MODEL:
    raise ValueError("NVIDIA_CHAT_MODEL is missing from .env")

print("Testing model:", MODEL)
print("Sending request to NVIDIA...")

try:
    response = requests.post(
        URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": "Reply with only: API working",
                }
            ],
            "max_tokens": 10,
            "temperature": 0,
            "stream": False,
        },
        timeout=(15, 180),
    )

    print("HTTP status:", response.status_code)

    if not response.ok:
        print("API error:", response.text)
    else:
        data = response.json()
        print("Answer:", data["choices"][0]["message"]["content"])

except requests.exceptions.ConnectTimeout:
    print("Connection timed out. Check your internet connection.")

except requests.exceptions.ReadTimeout:
    print("NVIDIA did not respond within 180 seconds.")
    print("The model service may be slow or unavailable.")

except requests.exceptions.RequestException as error:
    print("Request failed:", error)
