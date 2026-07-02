"""Amazon Bedrock backend for C2SaferRust.

This backend targets OpenAI models served through Amazon Bedrock's
OpenAI-compatible `bedrock-mantle` endpoint (e.g. gpt-5.4), which supports the
Responses API only (Chat Completions is not available for these models on
Bedrock). It deliberately does NOT depend on the `openai` SDK: it speaks to the
`/openai/v1/responses` endpoint directly with `requests` (already a project
dependency). This keeps the upstream `openai_gen.py` backend untouched and
avoids coupling the Bedrock path to a specific `openai` SDK version.

Configuration via environment variables:
  BEDROCK_BASE_URL   e.g. https://bedrock-mantle.us-west-2.api.aws/openai/v1
                     (falls back to OPENAI_BASE_URL for convenience)
  BEDROCK_API_KEY    Bedrock bearer token (falls back to OPENAI_API_KEY)

The public interface (class name aside) mirrors the other backends: a `gen()`
method taking chat-style messages and returning a list[str] of length top_k,
so translate.py needs no changes beyond selecting this model by name.
"""

import os
import time
import json
import requests


class BedrockGen:

    def __init__(self, model):
        self.model = model
        self.base_url = (
            os.environ.get("BEDROCK_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
        )
        self.api_key = (
            os.environ.get("BEDROCK_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        if not self.base_url:
            raise RuntimeError(
                "BEDROCK_BASE_URL (or OPENAI_BASE_URL) must be set, e.g. "
                "https://bedrock-mantle.us-west-2.api.aws/openai/v1"
            )
        if not self.api_key:
            raise RuntimeError("BEDROCK_API_KEY (or OPENAI_API_KEY) must be set")

    @staticmethod
    def _to_responses_payload_input(messages):
        """Map chat-style messages -> (instructions, input_text).

        System turns become `instructions`; the remaining turns are flattened
        into a single `input` string in order. The tool only ever sends a
        system message followed by a linear user/assistant/user exchange, so a
        faithful in-order flattening preserves the conversation.
        """
        instructions_parts = []
        convo_parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if role == "system":
                instructions_parts.append(content)
            elif role == "assistant":
                convo_parts.append("[assistant]\n" + content)
            else:
                convo_parts.append("[user]\n" + content)
        instructions = "\n\n".join(instructions_parts) if instructions_parts else None
        input_text = "\n\n".join(convo_parts)
        return instructions, input_text

    @staticmethod
    def _extract_text(data):
        """Pull assistant text out of a Responses API JSON result."""
        # Prefer the convenience field if the endpoint provides it.
        if isinstance(data.get("output_text"), str) and data["output_text"]:
            return data["output_text"]
        chunks = []
        for item in data.get("output", []) or []:
            if item.get("type") == "message":
                for c in item.get("content", []) or []:
                    if c.get("type") == "output_text":
                        chunks.append(c.get("text", ""))
        return "".join(chunks)

    def gen(self, messages, temperature=0, seed=True, top_k=1):
        from models import ModelException

        if top_k != 1 and temperature == 0:
            raise ModelException("Top k sampling requires a non-zero temperature")

        instructions, input_text = self._to_responses_payload_input(messages)

        payload = {"model": self.model, "input": input_text}
        if instructions is not None:
            payload["instructions"] = instructions
        if temperature and temperature != 0:
            payload["temperature"] = temperature

        url = self.base_url.rstrip("/") + "/responses"
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }

        count = 0
        while True:
            try:
                resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=600)
            except requests.RequestException as e:
                count += 1
                if count >= 5:
                    raise ModelException("Bedrock API: too many network errors: %s" % e)
                print("Bedrock network error. Waiting 10 seconds and retrying")
                time.sleep(10)
                continue

            if resp.status_code == 200:
                data = resp.json()
                text = self._extract_text(data)
                return [text for _ in range(top_k)]

            # 429/5xx are transient -> retry with backoff; others are fatal.
            if resp.status_code in (429, 500, 502, 503, 504):
                count += 1
                if count >= 5:
                    raise ModelException("Bedrock API: too many retries (HTTP %d)" % resp.status_code)
                print("Bedrock HTTP %d. Waiting 10 seconds and retrying" % resp.status_code)
                time.sleep(10)
                continue

            raise ModelException("Bedrock API error HTTP %d: %s" % (resp.status_code, resp.text[:500]))
