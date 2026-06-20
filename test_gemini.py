import os
import google.generativeai as genai

# Read the API key from an environment variable instead of hardcoding it
api_key = os.environ.get("GEMINI_API_KEY", "")

if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")
response = model.generate_content("Suggest career option for a student who knows python and SQL.")
print(response.text)