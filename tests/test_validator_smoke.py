"""Suite inicial (linea base): 8 pruebas de ejemplo. Deben pasar con el validador ORIGINAL y con el refactorizado."""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from agents import validator as V
from validator_helpers import chain, says, verdict_json, base_state


def test_parse_ok():
    assert V._parse_validator_result(verdict_json("ok"))["validation_status"] == "ok"

def test_parse_fenced():
    r = V._parse_validator_result("```json\n" + verdict_json("retry", ["explain"]) + "\n```")
    assert r["validation_status"] == "retry" and r["failed_tasks"] == ["explain"]

def test_parse_garbage():
    assert V._parse_validator_result("no es json")["validation_status"] == "forced_ok"

def test_route_ok():
    assert V.route_tasks_validator({"validation_status": "ok"}) == "finalizer"

def test_route_retry_sends():
    st = base_state(validation_status="retry", failed_tasks=["plannify"], retry_counts={"plannify": 1})
    assert [s.node for s in V.route_tasks_validator(st)] == ["plannify"]

def test_node_ok():
    with chain(says(verdict_json("ok"))):
        out = V.validator_node_function(base_state(), None)
    assert out["validation_status"] == "ok" and out["retry_counts"] == {}

def test_node_counts_failure():
    with chain(says(verdict_json("retry", ["explain"]))):
        out = V.validator_node_function(base_state(), None)
    assert out["retry_counts"] == {"explain": 1} and out["validation_status"] == "retry"

def test_bind_tools():
    class FakeLLM:
        def bind_tools(self, tools):
            self.names = [t.name for t in tools]
            return RunnableLambda(lambda x: AIMessage(content="ok"))
    llm = FakeLLM()
    V.create_validator_agent(llm)
    assert llm.names == ["analyze_output_quality", "count_sections"]
