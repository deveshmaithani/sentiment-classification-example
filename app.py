# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from text_cleaner import TextCleaner 

app = FastAPI(title="Sentiment Analysis API")

# Load model
model = joblib.load("sentiment_model.pkl")

# Request schema
class Paragraph(BaseModel):
    text: str

@app.post("/predict")
def predict_sentiment(data: Paragraph):
    prediction = model.predict([data.text])[0]
    return {"sentiment": prediction}