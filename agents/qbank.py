import os
import re
import time

from dotenv import load_dotenv
from groq import APIConnectionError, Groq, RateLimitError
from ingestion.loaders import load_document
from ingestion.pipeline import query_subject

load_dotenv()

_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"

MAX_QUESTIONS = 15        # per upload, keeps it fast and under the rate limit
MAX_CONTEXT_CHARS = 3000  # notes sent per question

SYSTEM_PROMPT = (
    "You are a study tutor. Answer the student's question clearly and "
    "completely, in simple English. Use the provided notes as your main "
    "source. If the notes do not cover the question, answer from your own "
    "knowledge and begin the answer with '(Not found in your notes)'. "
    "Keep the answer focused, around 80-150 words, unless the question "
    "asks for a long answer."
)


def extract_questions(text: str) -> list[str]:
    # Split on numbering like "1.", "2)", "Q3.", "Q4:"
    parts = re.split(r"(?m)^\s*(?:Q\.?\s*)?\d{1,3}\s*[\.\):]\s+", text)
    questions = [re.sub(r"\s+", " ", p).strip() for p in parts[1:]]
    questions = [q for q in questions if len(q) >= 8]

    # Fallback: lines that end with a question mark
    if len(questions) < 2:
        questions = [
            re.sub(r"\s+", " ", line).strip()
            for line in text.splitlines()
            if line.strip().endswith("?") and len(line.strip()) >= 8
        ]
    return questions


def _answer_one(subject: str, question: str) -> str:
    chunks = query_subject(subject, question, n_results=3)
    context = "\n\n".join(c["text"] for c in chunks)[:MAX_CONTEXT_CHARS]

    user_message = f"Notes:\n{context or '(no notes found)'}\n\nQuestion: {question}"

    for attempt in range(4):
        try:
            resp = _client.chat.completions.create(
                model=MODEL,
                max_tokens=700,
                reasoning_effort="low",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
            )
            return (resp.choices[0].message.content or "").strip()
        except (RateLimitError, APIConnectionError):
            time.sleep(5 * (attempt + 1))  # wait, then retry
    return "(Could not answer: could not reach Groq. Check your internet and try again.)"


def answer_question_bank(subject: str, file_path: str) -> dict:
    text = load_document(file_path)
    questions = extract_questions(text)
    if not questions:
        return {"error": "No questions found. Number them like '1.', '2.' or end them with '?'."}

    total_found = len(questions)
    questions = questions[:MAX_QUESTIONS]

    results = [{"question": q, "answer": _answer_one(subject, q)} for q in questions]
    return {"total_found": total_found, "answered": len(results), "results": results}