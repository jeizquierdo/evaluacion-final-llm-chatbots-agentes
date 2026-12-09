"""agents.validator

Validator agent: evaluates other agents' outputs using objective text-analysis
tools (section counts, quality metrics) and returns a JSON verdict indicating
whether outputs should be accepted, retried, or force-approved.

Refactor (hotspot #1): the parser is total, task names are checked against an
allow-list, the retry/forced_ok decision is made in code (decide_status) rather
than by the LLM, the router never returns an empty Send list, and node errors
become a controlled failure state instead of an exception.
"""

from utils.config import settings as config
from utils.utils import load_prompt
from utils.utils import extract_content
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Send
import json
from tools.text_analysis import analyze_output_quality, count_sections

VALIDATOR_TOOLS = [analyze_output_quality, count_sections]
TOOL_MAP = {tool.name: tool for tool in VALIDATOR_TOOLS}

# Lista blanca (ASVS 2.2.1): unicos nombres de nodo/tarea validos para Send
VALID_TASKS = ("plannify", "explain", "summarize")
VALID_STATUS = ("ok", "retry", "forced_ok")


def create_validator_agent(llm):
    validator_prompt = load_prompt(
        "prompts/validator_prompt.txt",
        ["messages", "detected_tasks", "plan", "explanation", "summary", "retry_counts"],
        config.file_encoding
    )
    llm_with_tools = llm.bind_tools(VALIDATOR_TOOLS)
    validator_chain = validator_prompt | llm_with_tools
    return validator_chain


def _run_tool_loop(chain, inputs: dict, max_iterations: int = 8) -> str:
    conversation_messages = []
    response: AIMessage = chain.invoke(inputs)
    conversation_messages.append(response)
    for _ in range(max_iterations):
        if not getattr(response, "tool_calls", None):
            break
        tool_results: list[ToolMessage] = []
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args  = tool_call["args"]
            tool_id    = tool_call["id"]
            if tool_name in TOOL_MAP:
                try:
                    result = TOOL_MAP[tool_name].invoke(tool_args)
                except Exception as e:
                    result = f"Tool '{tool_name}' failed: {str(e)}"
            else:
                result = f"Tool '{tool_name}' is not available for the validator."
            tool_results.append(
                ToolMessage(content=str(result), tool_call_id=tool_id)
            )
        conversation_messages.extend(tool_results)
        response = chain.invoke({
            **inputs,
            "messages": list(inputs.get("messages", [])) + conversation_messages,
        })
        conversation_messages.append(response)
    return extract_content(response)


def _fallback() -> dict:
    return {"validation_status": "forced_ok", "validation_notes": {}, "failed_tasks": []}


def _parse_validator_result(raw: str) -> dict:
    """Parsea el veredicto del LLM. Total: nunca lanza y siempre devuelve
    {status in VALID_STATUS, notes: dict, failed_tasks: list[str] en VALID_TASKS}."""
    try:
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        result = json.loads(clean)
    except (json.JSONDecodeError, AttributeError, TypeError):
        return _fallback()
    if not isinstance(result, dict) or result.get("validation_status") not in VALID_STATUS:
        return _fallback()
    notes = result.get("validation_notes")
    failed = result.get("failed_tasks")
    if not isinstance(notes, dict):
        notes = {}
    if not isinstance(failed, list):
        failed = []
    failed = list(dict.fromkeys(t for t in failed if isinstance(t, str) and t in VALID_TASKS))
    return {"validation_status": result["validation_status"],
            "validation_notes": notes, "failed_tasks": failed}


def decide_status(failed, detected, counts, max_retries):
    """Decision en codigo (no en el LLM). counts ya incluye el intento actual.
    Devuelve (status, tareas_a_reintentar)."""
    failed = list(dict.fromkeys(t for t in failed if t in VALID_TASKS and t in detected))
    if not failed:
        return "ok", []
    retryable = [t for t in failed if counts.get(t, 0) < max_retries]
    return ("retry", retryable) if retryable else ("forced_ok", [])


def validator_node_function(state: dict, llm) -> dict:
    counts = dict(state.get("retry_counts", {}))
    try:
        validator_chain = create_validator_agent(llm)
        raw_result = _run_tool_loop(
            chain=validator_chain,
            inputs={
                "messages":       state.get("messages", []),
                "detected_tasks": state.get("detected_tasks", []),
                "plan":           state.get("plan", ""),
                "explanation":    state.get("explanation", ""),
                "summary":        state.get("summary", ""),
                "retry_counts":   state.get("retry_counts", {}),
            },
        )
        parsed = _parse_validator_result(raw_result)
    except Exception as e:
        # Estado de fallo controlado: el grafo sigue hacia el finalizador
        return {"validation_status": "forced_ok",
                "validation_notes": {"_error": type(e).__name__},
                "failed_tasks": [], "retry_counts": counts}
    detected = state.get("detected_tasks", [])
    for t in parsed["failed_tasks"]:
        if t in detected:
            counts[t] = counts.get(t, 0) + 1
    status, retryable = decide_status(parsed["failed_tasks"], detected, counts, config.max_retries)
    return {"validation_status": status,
            "validation_notes": parsed["validation_notes"],
            "failed_tasks": retryable,
            "retry_counts": counts}


def route_tasks_validator(state):
    """Nunca devuelve una lista vacia: o Send validos o 'finalizer'."""
    if state.get("validation_status") == "retry":
        counts = state.get("retry_counts", {})
        notes = state.get("validation_notes", {})
        notes = notes if isinstance(notes, dict) else {}
        detected = state.get("detected_tasks", [])
        sends = [
            Send(t, {
                "messages":         state.get("messages", []),
                "context":          state.get("context", ""),
                "sources":          state.get("sources", []),
                "validation_notes": notes.get(t, ""),
                "detected_tasks":   detected,
            })
            for t in dict.fromkeys(x for x in state.get("failed_tasks", []) if isinstance(x, str))
            if t in VALID_TASKS and t in detected and counts.get(t, 0) < config.max_retries
        ]
        if sends:
            return sends
    return "finalizer"
