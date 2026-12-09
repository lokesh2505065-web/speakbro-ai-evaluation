
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API keys
load_dotenv()

# Connect to Gemini
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Send a test prompt
response = model.invoke(
    "Explain subject-verb agreement in English with one simple example."
)

# Display response
print("\n========== GEMINI RESPONSE ==========\n")
print(response.content)

print("\n========== TEST COMPLETED ==========")
