"""Test doubles. FakeProvider is used ONLY in tests: it never calls a network service, and
its outputs are deterministic functions of the prompt, never presented as model output.
"""

from __future__ import annotations

import hashlib
import json
import re

from backcast.llm.client import LLMRequest, LLMResponse


class FakeProvider:
    """Answers every request with a fixed, schema-valid JSON object built from the prompt."""

    name = "fake"

    def __init__(self, model: str = "fake-model-0", cite_unknown: bool = False) -> None:
        self.model = model
        self.calls = 0
        self.cite_unknown = cite_unknown

    def settings(self) -> dict:
        return {"fake": True}

    def credentials_error(self) -> str | None:
        return None

    def complete(self, req: LLMRequest) -> LLMResponse:
        self.calls += 1
        if req.schema_name == "deal_recommendation":
            ids = re.findall(r"^- (\S+) \|", req.user, flags=re.M)
            cited = ids[-1:] + (["not_a_fact_id"] if self.cite_unknown else [])
            body = {
                "risk_flags": [{"code": "no_decision", "fact_ids": cited}] if ids else [],
                "action": "agree_mutual_action_plan" if ids else "no_action",
                "action_fact_ids": cited,
                "what_would_change": "A mutual action plan on record.",
            }
        elif req.schema_name == "contamination_identification":
            body = {"company_guess": "unknown", "ticker_guess": "unknown", "confidence": "low"}
        else:
            digest = hashlib.sha256(req.user.encode()).digest()
            quarters = req.schema["properties"]["quarters"]["items"]["properties"]["quarter"]
            body = {
                "quarters": [
                    {"quarter": q, "item_502_filed": ("yes", "no", "unknown")[digest[i] % 3]}
                    for i, q in enumerate(quarters["enum"])
                ]
            }
        return LLMResponse(json.dumps(body), served_model=self.model, stop_reason="end_turn")
