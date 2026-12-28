from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.predictor import predict_ticket

app = FastAPI(
    title="Ticket Router API",
    description="AI-powered customer support ticket classification",
    version="1.0"
)


class TicketRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "Ticket Router API is running!"}


@app.post("/predict")
def predict(request: TicketRequest):
    if not request.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Ticket text cannot be empty"
        )

    result = predict_ticket(request.text)
    return result
