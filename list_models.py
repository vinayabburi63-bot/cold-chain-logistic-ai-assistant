import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

key = os.getenv("GEMINI_API_KEY")
if not key:
    raise SystemExit("GEMINI_API_KEY is missing in your .env file")

names = []
page_token = None
while True:
    url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100"
    if page_token:
        url += f"&pageToken={page_token}"
    req = urllib.request.Request(url, headers={"x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Error {e.code}: {e.read().decode('utf-8')[:300]}")
    for m in data.get("models", []):
        if "generateContent" in m.get("supportedGenerationMethods", []):
            names.append(m["name"].replace("models/", ""))
    page_token = data.get("nextPageToken")
    if not page_token:
        break

print("Models you can use (copy a name into .env):")
for n in sorted(names):
    if n.startswith("gemini"):
        print("  ", n)