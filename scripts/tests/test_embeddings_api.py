
import os
import requests
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")

if not api_key:
    raise RuntimeError("NVIDIA_API_KEY is missing from .env")

url = "https://integrate.api.nvidia.com/v1/embeddings"

payload = {
    "input": ["This is a test sentence."],
    "model": "nvidia/nemotron-3.5-embed-1b",
    "input_type": "passage",
    "encoding_format": "float",
}

response = requests.post(
    url,
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    },
    json=payload,
    timeout=60,
)

print("Status:", response.status_code)

if not response.ok:
    print("Error:", response.text[:1500])
    response.raise_for_status()

result = response.json()
embedding = result["data"][0]["embedding"]

print("Embedding successful!")
print("Vector dimension:", len(embedding))
print("First 5 values:", embedding[:5])
