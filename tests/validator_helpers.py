"""Utilidades de prueba para agents/validator.py (sin fixtures de pytest, compatibles con @given)."""
import json
from contextlib import contextmanager
from langchain_core.messages import AIMessage
from agents import validator as V
from utils.config import settings

TASKS = ("plannify", "explain", "summarize")
STATUSES = ("ok", "retry", "forced_ok")


class FakeChain:
    """Sustituye a la cadena prompt|llm: devuelve lo que diga fn(n_llamada) y registra las entradas."""
    def __init__(self, fn):
        self.fn, self.calls, self.seen = fn, 0, []

    def invoke(self, inputs):
        self.calls += 1
        self.seen.append(inputs)
        r = self.fn(self.calls)
        if isinstance(r, Exception):
            raise r
        return r


@contextmanager
def chain(fn):
    """Parchea V.create_validator_agent mientras dura el bloque."""
    ch, old = FakeChain(fn), V.create_validator_agent
    V.create_validator_agent = lambda llm: ch
    try:
        yield ch
    finally:
        V.create_validator_agent = old


@contextmanager
def max_retries(n):
    old = settings.max_retries
    settings.max_retries = n
    try:
        yield
    finally:
        settings.max_retries = old


def says(raw):
    return lambda n: AIMessage(content=raw)


def verdict_json(status, failed=(), notes=None):
    return json.dumps({"validation_status": status, "validation_notes": notes or {}, "failed_tasks": list(failed)})


def base_state(**kw):
    s = {"messages": [], "detected_tasks": list(TASKS), "retry_counts": {},
         "plan": "p", "explanation": "e", "summary": "s"}
    s.update(kw)
    return s
