import os
from collections import Counter


class LLM:
    """Thin wrapper around the OpenAI client. Any OpenAI-compatible server works (OPENAI_BASE_URL)."""

    def __init__(self, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.usage = Counter()

    def _track(self, resp):
        if resp.usage:
            self.usage["prompt_tokens"] += resp.usage.prompt_tokens
            self.usage["completion_tokens"] += resp.usage.completion_tokens
        self.usage["calls"] += 1

    def structured(self, system: str, user: str, schema):
        # .parse moved out of .beta in recent versions of the sdk
        parse = getattr(self.client.chat.completions, "parse", None) or self.client.beta.chat.completions.parse
        resp = parse(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=schema,
        )
        self._track(resp)
        msg = resp.choices[0].message
        if msg.parsed is None:
            raise ValueError(f"model did not return a valid {schema.__name__}: {msg.refusal}")
        return msg.parsed

    def text(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        self._track(resp)
        return resp.choices[0].message.content
