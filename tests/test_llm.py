"""LLM client, cache, policy (c), and the contamination probe.

Every test uses FakeProvider, a fake SDK client, or an httpx MockTransport. No test calls a
network service, and no test writes to cache/llm (conftest checks that at session end).
"""

from __future__ import annotations

import dataclasses
import json
import re
from types import SimpleNamespace

import httpx
import jsonschema
import pytest
from fakes import FakeProvider

from backcast.leakage.contamination_probe import requests_for, score
from backcast.llm.client import (
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicMessages,
    CachedLLM,
    JsonlCache,
    LLMConfigError,
    LLMRequest,
    OpenAICompatible,
    prompt_hash,
    provider_from_env,
)
from backcast.policies import llm as llm_policy
from backcast.policies.base import evidence_validity, fact_known_at_index

REQ = LLMRequest(
    system="You answer in JSON.",
    user="Masked profile text.",
    schema={
        "type": "object",
        "properties": {"company_guess": {"type": "string"}},
        "required": ["company_guess"],
        "additionalProperties": False,
    },
    schema_name="contamination_identification",
)


# ---- cache -----------------------------------------------------------------------------------


def test_prompt_hash_is_stable_and_covers_every_input() -> None:
    h = prompt_hash("anthropic", "m", REQ, {"effort": "medium"})
    assert h == prompt_hash("anthropic", "m", REQ, {"effort": "medium"})
    assert h != prompt_hash("anthropic", "m2", REQ, {"effort": "medium"})
    assert h != prompt_hash("other", "m", REQ, {"effort": "medium"})
    assert h != prompt_hash("anthropic", "m", REQ, {"effort": "high"})
    assert h != prompt_hash("anthropic", "m", dataclasses.replace(REQ, user="x"), {})
    assert re.fullmatch(r"[0-9a-f]{64}", h)


def test_replay_mode_never_calls_the_provider(tmp_path) -> None:
    fake = FakeProvider()
    path = tmp_path / "cache.jsonl"
    assert CachedLLM(fake, JsonlCache(path), record=False).complete(REQ) is None
    assert fake.calls == 0
    assert not path.exists()


def test_record_then_replay_from_the_jsonl_cache(tmp_path) -> None:
    path = tmp_path / "cache.jsonl"
    fake = FakeProvider()
    rec = CachedLLM(fake, JsonlCache(path), record=True).complete(REQ)
    assert fake.calls == 1
    for key in (
        "prompt_hash",
        "provider",
        "model_id",
        "settings",
        "served_model",
        "run_date",
        "created_at",
        "response_text",
        "stop_reason",
    ):
        assert key in rec, key
    assert rec["model_id"] == "fake-model-0"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", rec["run_date"])
    # Replay in a fresh process view: same record, no call.
    other = FakeProvider()
    assert CachedLLM(other, JsonlCache(path), record=False).complete(REQ) == rec
    # Record mode on a hit does not call or append.
    assert CachedLLM(other, JsonlCache(path), record=True).complete(REQ) == rec
    assert other.calls == 0
    assert len(path.read_text("utf-8").splitlines()) == 1


def test_a_different_model_id_misses_the_cache(tmp_path) -> None:
    path = tmp_path / "cache.jsonl"
    CachedLLM(FakeProvider(), JsonlCache(path), record=True).complete(REQ)
    assert CachedLLM(FakeProvider("fake-model-1"), JsonlCache(path)).complete(REQ) is None


# ---- providers ---------------------------------------------------------------------------------


class _FakeMessages:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            model=kwargs["model"],
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text='{"company_guess": "unknown"}'),
            ],
            usage=SimpleNamespace(input_tokens=12, output_tokens=7),
        )


def test_anthropic_adapter_request_shape(monkeypatch) -> None:
    monkeypatch.delenv("BACKCAST_ANTHROPIC_MODEL", raising=False)
    monkeypatch.delenv("BACKCAST_ANTHROPIC_EFFORT", raising=False)
    msgs = _FakeMessages()
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs), messages=msgs)
    p = AnthropicMessages(client=client)
    resp = p.complete(REQ)
    kw = msgs.kwargs
    assert kw["model"] == DEFAULT_ANTHROPIC_MODEL == "claude-opus-5-5"
    assert kw["system"] == REQ.system
    assert kw["messages"] == [{"role": "user", "content": REQ.user}]
    assert kw["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": REQ.schema},
    }
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    assert kw["max_tokens"] == 16000
    for absent in ("temperature", "top_p", "top_k", "thinking"):
        assert absent not in kw
    assert resp.text == '{"company_guess": "unknown"}'
    assert resp.served_model == "claude-opus-5-5"
    assert resp.usage == {"input_tokens": 12, "output_tokens": 7}


def test_anthropic_model_and_effort_come_from_env(monkeypatch) -> None:
    monkeypatch.setenv("BACKCAST_ANTHROPIC_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("BACKCAST_ANTHROPIC_EFFORT", "low")
    p = provider_from_env("anthropic")
    assert p.model == "claude-sonnet-5-5"
    assert p.request_kwargs(REQ)["output_config"]["effort"] == "low"
    assert p.settings()["effort"] == "low"


def test_openai_compatible_adapter_over_a_mock_transport() -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "served-model",
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 3},
            },
        )

    p = OpenAICompatible(
        model="some-model",
        base_url="https://llm.example.invalid/v1",
        api_key="placeholder",
        transport=httpx.MockTransport(handler),
    )
    resp = p.complete(REQ)
    assert seen["url"] == "https://llm.example.invalid/v1/chat/completions"
    assert seen["auth"] == "Bearer placeholder"
    fmt = seen["body"]["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["schema"] == REQ.schema
    assert seen["body"]["messages"][0] == {"role": "system", "content": REQ.system}
    assert resp.served_model == "served-model" and resp.stop_reason == "stop"


def test_openai_compatible_needs_a_model_and_a_key() -> None:
    with pytest.raises(LLMConfigError):
        OpenAICompatible(model="", api_key="k").complete(REQ)
    with pytest.raises(LLMConfigError):
        OpenAICompatible(model="m", api_key="").complete(REQ)
    with pytest.raises(LLMConfigError):
        provider_from_env("nobody")


# ---- policy (c) --------------------------------------------------------------------------------

VALID = {
    "risk_flags": [{"code": "no_decision", "fact_ids": ["sg_1"]}],
    "action": "agree_mutual_action_plan",
    "action_fact_ids": ["sg_1"],
    "what_would_change": "A mutual action plan on record.",
}


@pytest.mark.parametrize(
    "body, ok",
    [
        (VALID, True),
        ({**VALID, "extra": 1}, False),
        ({**VALID, "action": "dance"}, False),
        ({**VALID, "risk_flags": [{"code": "weather", "fact_ids": []}]}, False),
        ({k: v for k, v in VALID.items() if k != "what_would_change"}, False),
    ],
)
def test_output_schema_and_pydantic_model_agree(body, ok) -> None:
    v = jsonschema.Draft202012Validator(llm_policy.OUTPUT_SCHEMA)
    assert v.is_valid(body) == ok
    parsed, status = llm_policy.parse(json.dumps(body))
    assert (status == "ok") == ok
    assert (parsed is not None) == ok


def test_parse_statuses() -> None:
    assert llm_policy.parse("not json")[1] == "invalid_json"
    assert llm_policy.parse('{"action": "no_action"}')[1] == "schema_error"


@pytest.fixture(scope="module")
def sampled(run):
    return llm_policy.sample_decisions(run.led.action_log, run.led.deals)


def test_sample_is_300_decisions_on_resolved_deals(run, sampled) -> None:
    assert len(sampled) == llm_policy.N_DECISIONS == 300
    assert len(set(sampled)) == 300
    opps = set(run.led.action_log.iloc[sampled]["opportunity_id"])
    out = run.led.deals.set_index("opportunity_id").loc[sorted(opps), "outcome"]
    assert out.isin(["closed_won", "closed_lost", "slipped_out_of_period"]).all()


def test_prompt_masks_the_account(run, pub, sampled) -> None:
    names = [n.lower() for n in pub.universe["name"]]
    al = run.led.action_log
    for i in sampled[:80]:
        d = al.iloc[int(i)]
        snap = run.sb.snapshot(d["opportunity_id"], d["decision_time"])
        text = llm_policy.render_snapshot(snap)
        low = text.lower()
        assert snap.account_pseudonym in text
        assert not any(n in low for n in names)
        assert "sec.gov" not in low and "http" not in low
        assert snap.entity_id.split(":")[1] not in text  # the 10-digit CIK
        assert not re.search(r"\d{10}-\d{2}-\d{6}", text)  # accession numbers
        for f in snap.facts:
            if f.kind == "sec_xbrl_fact":
                assert f"{f.value:.0f}" not in text  # no dollar revenue


def test_policy_c_on_a_fake_provider(run, sampled, tmp_path) -> None:
    al = run.led.action_log
    idx = sampled[:25]
    known = fact_known_at_index(run.led.stage_history, run.led.signals, run.pub, "known_at")
    times = al.iloc[idx]["decision_time"]

    good = CachedLLM(FakeProvider(), JsonlCache(tmp_path / "good.jsonl"), record=True)
    out = llm_policy.run(good, run.sb, al, idx)
    assert (out["status"] == "ok").all()
    assert (out["unknown_citations"] == 0).all()
    valid, total = evidence_validity(out, times, known)
    assert total > 0 and valid == total

    bad = CachedLLM(
        FakeProvider(cite_unknown=True), JsonlCache(tmp_path / "bad.jsonl"), record=True
    )
    out = llm_policy.run(bad, run.sb, al, idx)
    assert (out["unknown_citations"] == 1).all()
    valid, total = evidence_validity(out, times, known)
    assert valid < total, "an invented fact id must fail evidence validity"


def test_policy_c_without_a_cache_is_pending(run, sampled, tmp_path) -> None:
    llm = CachedLLM(FakeProvider(), JsonlCache(tmp_path / "empty.jsonl"), record=False)
    out = llm_policy.run(llm, run.sb, run.led.action_log, sampled[:10])
    assert (out["status"] == "pending").all()
    assert llm.provider.calls == 0


def test_refusal_and_truncation_are_statuses(run, sampled, tmp_path) -> None:
    al = run.led.action_log
    i = sampled[:1]
    d = al.iloc[int(i[0])]
    req = llm_policy.build_request(run.sb.snapshot(d["opportunity_id"], d["decision_time"]))
    for stop, status in (("refusal", "refusal"), ("max_tokens", "truncated")):
        fake = FakeProvider()
        cache = JsonlCache(tmp_path / f"{stop}.jsonl")
        h = prompt_hash(fake.name, fake.model, req, fake.settings())
        cache.put(
            {"prompt_hash": h, "response_text": "", "stop_reason": stop, "served_model": fake.model}
        )
        out = llm_policy.run(CachedLLM(fake, cache), run.sb, al, i)
        assert out["status"].tolist() == [status]


def test_make_llm_refuses_without_record() -> None:
    assert llm_policy.main([]) == 2


# ---- contamination probe ---------------------------------------------------------------------


def test_probe_scores_a_fake_run(pub, ledger, tmp_path) -> None:
    llm = CachedLLM(FakeProvider(), JsonlCache(tmp_path / "probe.jsonl"), record=True)
    answers = {
        (eid, probe): llm.complete(req) for eid, probe, req in requests_for(pub, ledger.accounts)
    }
    s = score(pub, answers)
    n = len(pub.universe)
    assert s["identification"] == {"answered": n, "correct": 0, "pending": 0}
    assert s["recall"]["pending"] == 0
    assert s["recall"]["answered"] + s["recall"]["unknown"] == 8 * n


def test_llm_score_splits_clean_and_identified_accounts(run, sampled) -> None:
    """After `make llm`, the LLM policy is scored apart on accounts the probe identified."""
    from backcast.pipeline import llm_by_probe, split_by_probe
    from backcast.results import llm_clean_subset

    al = run.led.action_log.iloc[sampled].reset_index(drop=True)
    recs = run.recs["rules"].iloc[sampled].reset_index(drop=True)
    acct = al["opportunity_id"].map(run.led.deals.set_index("opportunity_id")["account_entity_id"])
    seen = sorted(acct.unique())
    probe = {"identified_entities": seen[:3], "clean_entities": seen[3:-2]}
    masks = split_by_probe(run.led.deals, al["opportunity_id"], probe)
    assert sum(int(m.sum()) for m in masks.values()) == len(al)
    assert not (masks["clean"] & masks["identified"]).any()
    assert masks["unprobed"].sum() == int(acct.isin(seen[-2:]).sum())
    bp = llm_by_probe(run, al, recs, probe)
    assert bp["decisions"]["identified"] == int(acct.isin(seen[:3]).sum())
    assert "recall" in bp["clean"] and "recall" in bp["identified"]
    text = llm_clean_subset({"command": "make llm", "clean_subset_pending": False, "by_probe": bp})
    assert "clean" in text and "identified" in text and "pending" not in text
    pending = llm_clean_subset({"command": "make llm", "clean_subset_pending": True})
    assert "pending run" in pending


def test_make_llm_stops_before_any_work_without_credentials(monkeypatch, capsys) -> None:
    """No key: one plain line, exit 2, no ledger built, nothing written."""
    import backcast.generator.ledger as ledger_mod

    monkeypatch.setenv("BACKCAST_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("BACKCAST_OPENAI_MODEL", "some-model")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def boom(*a, **k):
        raise AssertionError("the ledger must not be built without credentials")

    monkeypatch.setattr(ledger_mod, "generate", boom)
    assert llm_policy.main(["--record"]) == 2
    out = capsys.readouterr().out
    assert "make llm needs credentials: set OPENAI_API_KEY" in out
    assert "Nothing was called or written" in out


def test_anthropic_credentials_check_makes_no_call(monkeypatch) -> None:
    import anthropic

    class NoCreds:
        api_key = auth_token = credentials = None

    class WithKey(NoCreds):
        api_key = "test-key-not-real"

    monkeypatch.setattr(anthropic, "Anthropic", NoCreds)
    assert "ant auth login" in AnthropicMessages().credentials_error()
    monkeypatch.setattr(anthropic, "Anthropic", WithKey)
    assert AnthropicMessages().credentials_error() is None
    assert AnthropicMessages(client=object()).credentials_error() is None
