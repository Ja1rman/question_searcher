from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from src.handler import QuestionsSearcher


class AnalyzeRequest(BaseModel):
    text: str
    channel_id: str = "3nzs8no1h7gjze6opninwnox5a"


searcher = QuestionsSearcher()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await searcher.start()
    try:
        yield
    finally:
        await searcher.stop()


app = FastAPI(lifespan=lifespan)


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    try:
        result = await searcher.analyze_text(
            "**Общий вопрос:**" + req.text,
            req.channel_id,
            "/api",
        )
        return {"text": result}
    except Exception as e:
        return {"text": str(e)}
