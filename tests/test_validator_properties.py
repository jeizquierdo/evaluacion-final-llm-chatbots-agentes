"""Pruebas basadas en propiedades (Hypothesis) para agents/validator.py.
Cada propiedad describe un invariante que debe cumplirse para CUALQUIER entrada generada."""
import json
from hypothesis import example, given, strategies as st
from langchain_core.messages import AIMessage, ToolMessage
from agents import validator as V
from validator_helpers import TASKS, STATUSES, chain, max_retries, says, base_state

# ---------------------------------------------------------------- estrategias
junk = st.one_of(st.none(), st.integers(), st.text(max_size=8),
                 st.lists(st.integers(), max_size=2), st.dictionaries(st.text(max_size=3), st.integers(), max_size=2))
failed_list = st.lists(st.one_of(st.sampled_from(TASKS), junk), max_size=6)
status_st = st.one_of(st.sampled_from(["ok", "retry", "forced_ok", "RETRY", "banana"]), st.none(), st.integers())
notes_st = st.one_of(st.dictionaries(st.sampled_from(TASKS), st.text(max_size=10), max_size=3),
                     st.text(max_size=5), st.none(), st.lists(st.integers(), max_size=2))
verdict_obj = st.fixed_dictionaries({}, optional={
    "validation_status": status_st, "validation_notes": notes_st,
    "failed_tasks": st.one_of(failed_list, st.text(max_size=8), st.none(), st.integers())})

def fence(s, kind):
    return [s, "```json\n%s\n```" % s, "```%s```" % s, "  \n%s \n" % s][kind]

raw_st = st.one_of(
    st.text(max_size=60),
    st.sampled_from(["5", "null", "true", '"abc"', "[1,2]", "[]", "{}", "-0.5", ""]),
    verdict_obj.map(json.dumps),
    st.tuples(verdict_obj.map(json.dumps), st.integers(0, 3)).map(lambda t: fence(*t)),
)
counts_st = st.dictionaries(st.sampled_from(TASKS), st.integers(0, 5), max_size=3)
detected_st = st.lists(st.sampled_from(TASKS), min_size=1, unique=True)
subset_st = st.lists(st.sampled_from(TASKS), unique=True)


def _expected_retry(failed, detected, counts, mx):
    seen = [t for t in failed if isinstance(t, str) and t in TASKS and t in detected]
    return [t for t in dict.fromkeys(seen) if counts.get(t, 0) < mx]


# ---------------------------------------------------------------- propiedades
@example(raw='{"validation_status":"ok","failed_tasks":["banana","explain","Plannify"]}')
@given(raw=raw_st)
def test_p1_parser_total_y_bien_formado(raw):
    r = V._parse_validator_result(raw)
    assert r["validation_status"] in STATUSES
    assert isinstance(r["validation_notes"], dict)
    assert isinstance(r["failed_tasks"], list)
    assert all(isinstance(t, str) and t in TASKS for t in r["failed_tasks"])
    assert len(set(r["failed_tasks"])) == len(r["failed_tasks"])


@example(status="zzz", failed=["explain"], counts={}, detected=["explain"], mx=1)
@example(status="retry", failed=["explain"], counts={}, detected=["explain"], mx=1)
@example(status="retry", failed=["explain"], counts={}, detected=["explain"], mx=0)
@given(status=st.sampled_from(["retry", "ok", "forced_ok", "zzz", "RETRY", ""]), failed=failed_list,
       counts=counts_st, detected=detected_st, mx=st.integers(0, 4))
def test_p2_router_coincide_con_el_oraculo_y_nunca_devuelve_lista_vacia(status, failed, counts, detected, mx):
    status = "".join(list(status))          # copia no internada: el router debe comparar por valor, no por identidad
    state = base_state(validation_status=status, failed_tasks=failed, retry_counts=counts, detected_tasks=detected)
    with max_retries(mx):
        out = V.route_tasks_validator(state)
    exp = [] if status != "retry" else _expected_retry(failed, detected, counts, mx)
    if not exp:
        assert out == "finalizer"
    else:
        assert isinstance(out, list) and len(out) > 0
        assert [s.node for s in out] == exp


@given(raw=st.one_of(raw_st, st.none()), counts=counts_st, detected=detected_st)
def test_p3_nodo_total_ante_cualquier_salida_o_fallo_de_la_cadena(raw, counts, detected):
    state = base_state(detected_tasks=detected, retry_counts=counts)
    fn = (lambda n: RuntimeError("boom")) if raw is None else says(raw)
    with chain(fn):
        out = V.validator_node_function(state, None)
    assert out["validation_status"] in STATUSES
    assert isinstance(out["failed_tasks"], list) and isinstance(out["validation_notes"], dict)
    assert isinstance(out["retry_counts"], dict)
    if raw is None:
        assert out["validation_status"] == "forced_ok"
        assert out["validation_notes"] == {"_error": "RuntimeError"}
        assert out["retry_counts"] == counts and out["failed_tasks"] == []


@given(before=counts_st, detected=detected_st, failed=subset_st)
def test_p4_contadores_monotonos_solo_tareas_fallidas_y_detectadas(before, detected, failed):
    raw = json.dumps({"validation_status": "retry", "validation_notes": {}, "failed_tasks": failed})
    with chain(says(raw)):
        out = V.validator_node_function(base_state(detected_tasks=detected, retry_counts=before), None)
    for t in TASKS:
        inc = 1 if (t in failed and t in detected) else 0
        assert out["retry_counts"].get(t, 0) == before.get(t, 0) + inc


@given(status=st.sampled_from(["ok", "retry", "forced_ok"]), failed=failed_list, before=counts_st,
       detected=detected_st, mx=st.integers(1, 4))
def test_p5_el_estado_lo_decide_el_codigo_y_es_consistente(status, failed, before, detected, mx):
    raw = json.dumps({"validation_status": status, "validation_notes": {}, "failed_tasks": failed})
    state = base_state(detected_tasks=detected, retry_counts=before)
    with max_retries(mx):
        with chain(says(raw)):
            out = V.validator_node_function(state, None)
        routed = V.route_tasks_validator({**state, **out})
    if out["validation_status"] == "retry":
        assert out["failed_tasks"]
        assert all(t in TASKS and t in detected and out["retry_counts"][t] < mx for t in out["failed_tasks"])
        assert isinstance(routed, list) and {s.node for s in routed} == set(out["failed_tasks"])
    else:
        assert out["failed_tasks"] == []
        assert routed == "finalizer"


@given(plan=st.lists(failed_list, min_size=1, max_size=12), detected=detected_st, mx=st.integers(1, 4))
def test_p6_el_ciclo_de_reintentos_siempre_llega_al_finalizador(plan, detected, mx):
    state = base_state(detected_tasks=detected)
    with max_retries(mx):
        for rnd in range(3 * mx + 2):
            raw = json.dumps({"validation_status": "retry", "validation_notes": {}, "failed_tasks": plan[rnd % len(plan)]})
            with chain(says(raw)):
                state = {**state, **V.validator_node_function(state, None)}
            r = V.route_tasks_validator(state)
            assert not (isinstance(r, list) and not r), "ruta muerta: lista de Send vacia (el grafo terminaria sin finalizador)"
            if r == "finalizer":
                return
    raise AssertionError("el bucle de reintentos no termina")


@example(k=1, mx=None, names=["analyze_output_quality"] * 14, bad=[True] * 14, hist=["h"])
@given(k=st.integers(0, 14), mx=st.one_of(st.none(), st.integers(1, 10)),
       names=st.lists(st.sampled_from(["analyze_output_quality", "count_sections", "inexistente"]), min_size=14, max_size=14),
       bad=st.lists(st.booleans(), min_size=14, max_size=14),
       hist=st.lists(st.text(max_size=3), min_size=1, max_size=3))
def test_p7_bucle_de_herramientas_acotado_y_con_contrato(k, mx, names, bad, hist):
    good_args = {"analyze_output_quality": {"output_text": "t", "output_type": "plan"},
                 "count_sections": {"output_text": "t"}, "inexistente": {}}
    def args_for(i):                       # bad[i]: argumentos incompletos => la herramienta lanza una excepcion
        nm = names[i]
        return {} if (bad[i] and nm != "inexistente") else good_args[nm]
    limit = 8 if mx is None else mx          # 8 = valor por defecto de max_iterations
    def fn(n):
        if n <= k:
            return AIMessage(content="", tool_calls=[{"name": names[n - 1], "args": args_for(n - 1), "id": "i%d" % n}])
        return AIMessage(content="fin")
    inp = {"messages": list(hist), "x": 1}
    with chain(fn) as ch:
        out = V._run_tool_loop(ch, inp) if mx is None else V._run_tool_loop(ch, inp, max_iterations=mx)
    assert isinstance(out, str)
    assert ch.calls == min(k, limit) + 1
    assert (out == "fin") == (k <= limit)
    for n, seen in enumerate(ch.seen[1:], start=1):
        assert seen["x"] == 1
        assert seen["messages"][:len(hist)] == hist, "se perdio el historial"
        tms = [m for m in seen["messages"][len(hist):] if isinstance(m, ToolMessage)]
        assert len(tms) == n
        for i, m in enumerate(tms):
            nm = names[i]
            if nm == "inexistente":
                assert "not available" in m.content and "validator" in m.content
            elif bad[i]:
                assert m.content.startswith("Tool '%s' failed" % nm)   # el error de la herramienta no debe romper el bucle
            else:
                assert m.content == str(V.TOOL_MAP[nm].invoke(good_args[nm]))


@given(notes=st.dictionaries(st.sampled_from(TASKS), st.text(max_size=6), max_size=3), failed=subset_st,
       status=st.sampled_from(["ok", "retry", "forced_ok"]))
def test_p8_las_fences_no_cambian_el_resultado_y_las_notas_pasan_intactas(notes, failed, status):
    base = json.dumps({"validation_status": status, "validation_notes": notes, "failed_tasks": failed})
    ref = V._parse_validator_result(base)
    assert ref == {"validation_status": status, "validation_notes": notes, "failed_tasks": failed}
    for kind in (1, 2, 3):
        assert V._parse_validator_result(fence(base, kind)) == ref


def test_p9_contrato_de_entradas_del_llm_y_payload_de_send():
    with max_retries(3):
        st_ = base_state(messages=["m1", "m2"], context="ctx", sources=["s"], plan="PLAN", explanation="EXPL",
                         summary="SUM", retry_counts={"explain": 1}, detected_tasks=["explain", "plannify"])
        notes = {"explain": "falta ejemplo", "plannify": "corto"}
        raw = json.dumps({"validation_status": "retry", "validation_notes": notes, "failed_tasks": ["explain", "plannify"]})
        with chain(says(raw)) as ch:
            out = V.validator_node_function(st_, None)
        for key in ("messages", "detected_tasks", "plan", "explanation", "summary", "retry_counts"):
            assert ch.seen[0][key] == st_[key], key
        with chain(says(raw)) as ch2:
            V.validator_node_function({"messages": [], "detected_tasks": ["explain"]}, None)
        s0 = ch2.seen[0]
        assert (s0["plan"], s0["explanation"], s0["summary"], s0["retry_counts"]) == ("", "", "", {})
        sends = V.route_tasks_validator({**st_, **out})
        assert [s.node for s in sends] == ["explain", "plannify"]
        for s in sends:
            a = s.arg
            assert a["messages"] == ["m1", "m2"] and a["detected_tasks"] == ["explain", "plannify"]
            assert a["validation_notes"] == notes[s.node]
            assert set(a) == {"messages", "context", "sources", "validation_notes", "detected_tasks"}
        merged = {**st_, **out}
        no_notes = {k: v for k, v in merged.items() if k != "validation_notes"}
        assert all(s.arg["validation_notes"] == "" and s.arg["context"] == "ctx" for s in V.route_tasks_validator(no_notes))
        no_ctx = {k: v for k, v in merged.items() if k not in ("context", "sources")}
        assert all(s.arg["context"] == "" and s.arg["sources"] == [] for s in V.route_tasks_validator(no_ctx))


@example(failed=["explain"], detected=["explain"], counts={}, mx=0)
@given(failed=st.lists(st.sampled_from(TASKS), max_size=6), detected=st.lists(st.sampled_from(TASKS), unique=True),
       counts=counts_st, mx=st.integers(0, 4))
def test_p10_decide_status_coincide_con_el_oraculo(failed, detected, counts, mx):
    status, retry = V.decide_status(failed, detected, counts, mx)
    in_scope = [t for t in dict.fromkeys(failed) if t in detected]
    exp = [t for t in in_scope if counts.get(t, 0) < mx]
    assert retry == exp
    assert status == ("ok" if not in_scope else "retry" if exp else "forced_ok")


@example(status="ok", names=["banana", "explain", "Plannify", "explain"])
@given(status=st.sampled_from(["ok", "retry", "forced_ok"]),
       names=st.lists(st.one_of(st.sampled_from(TASKS), st.text(max_size=6)), max_size=6))
def test_p11_el_parser_conserva_exactamente_las_tareas_validas(status, names):
    raw = json.dumps({"validation_status": status, "validation_notes": {}, "failed_tasks": names})
    r = V._parse_validator_result(raw)
    assert r["validation_status"] == status
    assert r["failed_tasks"] == [t for t in dict.fromkeys(names) if t in TASKS]


@example(mxd=(2, {"explain": 0}), failed=["explain"], detected=["explain"])    # contador == tope: no se reintenta
@example(mxd=(2, {"explain": -1}), failed=["explain"], detected=["explain"])   # contador < tope: se reintenta
@example(mxd=(2, {"explain": 1}), failed=["explain"], detected=["explain"])    # contador > tope: no se reintenta
@example(mxd=(0, {}), failed=["explain"], detected=["explain"])                # tope 0 y sin contador: no se reintenta
@given(mxd=st.tuples(st.integers(0, 4), st.dictionaries(st.sampled_from(TASKS), st.integers(-2, 2))),
       failed=st.lists(st.sampled_from(TASKS), min_size=1, max_size=4), detected=detected_st)
def test_p12_frontera_del_tope_de_reintentos_en_el_router(mxd, failed, detected):
    mx, deltas = mxd
    counts = {t: max(0, mx + d) for t, d in deltas.items()}      # contadores justo en, antes y despues del tope
    state = base_state(validation_status="retry", failed_tasks=failed, retry_counts=counts, detected_tasks=detected)
    with max_retries(mx):
        out = V.route_tasks_validator(state)
    exp = _expected_retry(failed, detected, counts, mx)
    if not exp:
        assert out == "finalizer"
    else:
        assert [s.node for s in out] == exp
