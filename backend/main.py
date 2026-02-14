from fastapi import FastAPI
from pydantic import BaseModel
from model import predict_next_word

app = FastAPI()

class TextInput(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "Next Word Prediction API is Running"}

@app.post("/predict")
def predict(input: TextInput):
    next_word = predict_next_word(input.text)
    return {"input_text": input.text, "predicted_word": next_word}
