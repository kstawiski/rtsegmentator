"""Exercise operand positions and mutate parsed JSON at the planner API boundary."""
from copy import deepcopy
import random

import pytest

from guideline_registry import resolve, validate_protocol
from guideline_registry.protocol_schema import check_schema
from test_guideline_protocol import SOURCES, TOPICS, VOCAB, always, case, protocol, states, variant_protocol


def positions():
    for op in ("union", "preserve", "subtract", "intersection", "slicewise_hull",
               "keep_components_touching", "split_side", "limit_extent"):
        yield op, ["Shape", "seed"]
        yield op, ["seed", "Shape"]
    yield "union", ["Shape"]
    yield "preserve", ["Shape", "Shape"]
    yield "subtract", ["seed", "Shape", "sample"]
    for op in ("expand", "contract", "wall", "fill_holes", "keep_largest_component"):
        yield op, ["Shape"]


@pytest.mark.parametrize("op,inputs", list(positions()))
def test_operand_matrix(op, inputs):
    currency = states()
    for mode in ("excluded", "unknown", "range", "blocked", "manual", "no_rule", "alternatives"):
        p = variant_protocol() if mode == "no_rule" else protocol()
        shape, trim, dot = p["volumes"]
        enabled = {"excluded": False, "no_rule": False, "unknown": "unknown"}.get(mode, True)
        trim["include_when"] = always(trim)
        ref = dict(trim["rule_refs"][0],
                   quote="Set the superior edge. Use 1 mm to trim, contract, wall and expand. "
                         "Keep the left side.")
        distance = dict(value=1, unit="mm", clauses=["1 mm"], rule_refs=[ref])
        extra = {"expand": dict(margin_mm=distance), "contract": dict(margin_mm=distance),
                 "wall": dict(thickness_mm=distance), "split_side": dict(side="left", side_clause="left"),
                 "fill_holes": dict(mode="3d"), "limit_extent": dict(
                     border="superior", border_clause="superior edge", landmark="centroid")}
        trim["steps"] = [dict(id="test", op=op, inputs=inputs, rule_refs=[ref], **extra.get(op, {}))]
        if mode == "manual":
            p["parameters"] = {}
            p["volumes"][0] = dict(dot, name="Shape")
        elif mode == "blocked":
            shape["steps"][0]["inputs"] = ["Dot"]
        elif mode == "range":
            param = p["parameters"]["size"]
            param.pop("options")
            param.update(clauses=["1 to 2 mm"], range=dict(min=1, max=2))
            param["rule_refs"][0]["quote"] = "Expand the square by 1 to 2 mm."
        if mode in ("blocked", "manual"):
            trim["rules_not_executed"][0]["anatomy"] = "seed"
        spec, plan = resolve(p, case(facts=dict(enabled=enabled), parameter_selections={}), SOURCES, currency)
        check_schema(plan, "target-plan")
        decision = plan["volumes"][1]
        if mode == "excluded":
            if op in ("limit_extent", "split_side") and inputs[1] == "Shape":
                assert decision["status"] == "blocked" and decision["reason"] == "reference_excluded"
            else:
                survives = "seed" in inputs and (op in ("union", "slicewise_hull") or
                                                  op in ("subtract", "preserve") and inputs[0] == "seed")
                assert decision["status"] == ("included" if survives else "excluded")
                assert decision["dropped_operands"] == ["Shape"]
        elif mode in ("unknown", "range"):
            assert decision["status"] == "unresolved"
            assert decision["unknown_facts"] == (["enabled"] if mode == "unknown" else [])
            assert decision["unresolved_parameters"] == (["size"] if mode == "range" else [])
        elif mode == "alternatives":
            assert decision["status"] == "included" and len(decision["outputs"]) == 2
        else:
            assert decision["status"] == "blocked" and decision["blocked_by"] == ["Shape"]
        assert bool(decision["outputs"]) == (decision["status"] == "included")
        if decision["outputs"]:
            assert {o["name"] for o in decision["outputs"]} <= {s["name"] for s in spec["structures"]}


def test_5000_mutations():
    rng = random.Random(20261215)
    bad = [None, True, False, 0, -1, 1.5, "", " ", "\n", "a\n", [], {}, [1, 1], {"x": 1}]
    currency = states()
    base = protocol()
    step = base["volumes"][1]["steps"][0]
    item = step.pop("margin_mm")
    step.update(op="limit_extent", inputs=["Shape", "seed"], border="left", border_clause="left",
                landmark="centroid", offset=dict(item, toward="left", clauses=["left by 1 mm"]))
    step["rule_refs"][0]["quote"] = step["offset"]["rule_refs"][0]["quote"] = "Set the left edge. Move left by 1 mm from the point."
    docs = [base, case(), SOURCES, TOPICS, currency]
    validate_protocol(base, SOURCES, TOPICS, VOCAB)
    resolve(base, case(), SOURCES, currency)
    rejected = 0
    for i in range(5000):
        target = i % len(docs)
        inputs = docs.copy()
        node = inputs[target] = deepcopy(docs[target])
        while True:
            key = rng.choice(list(node)) if isinstance(node, dict) else rng.randrange(len(node))
            child = node[key]
            if isinstance(child, (dict, list)) and child and rng.random() < 0.8:
                node = child
                continue
            action = rng.randrange(4)
            if action == 0:
                del node[key]
            elif action == 1:
                node[key] = rng.choice([v for v in bad if v != child])
            elif isinstance(node, dict):
                node["__extra__" if action == 2 else " "] = child
            else:
                node.append(child if action == 2 else rng.choice(bad))
            break
        p, facts, sources, topics, currency_input = inputs
        try:
            if target in (0, 2, 3):
                validate_protocol(p, sources, topics, VOCAB)
            if target != 3:
                _, plan = resolve(p, facts, sources, currency_input)
                check_schema(plan, "target-plan")
        except ValueError:
            rejected += 1
    # Some changes are legal, e.g. removing optional fields. Reject at least 80%.
    assert rejected >= 4000
