"""
API FastAPI exposant l'agent de triage de tickets.

Usage:
    uvicorn src.main:app --reload
"""
from fastapi import FastAPI
from pydantic import BaseModel

from src import agent, db

app = FastAPI(title="Ticket Agent API")


class TicketRequest(BaseModel):
    ticket_text: str


@app.post("/tickets/process")
def process_ticket(request: TicketRequest):
    result = agent.process_ticket(request.ticket_text)
    return result


@app.get("/tickets/recent")
def recent_tickets(limit: int = 50):
    return db.get_recent_tickets(limit=limit)


@app.get("/health")
def health():
    return {"status": "ok"}
