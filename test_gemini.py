from google import genai

api_key = "AIzaSyDKKJaKRdCeHXWSfE-ev6yOIClTU4Mg33Y"
client = genai.Client(api_key=api_key)
response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=["Say 'Gemini 2.0 is working perfectly now!'"]
)
print(response.text)
