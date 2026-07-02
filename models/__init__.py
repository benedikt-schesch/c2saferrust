from dotenv import load_dotenv

load_dotenv()

class ModelException(Exception):
    pass


def get_model_from_name(name):

    # Backends are imported lazily so that selecting one backend does not
    # require the SDKs of the others to be installed. In particular, the
    # Bedrock backend depends only on `requests` and must not pull in the
    # `openai`, `google-generativeai`, or `anthropic` packages.
    if name == "gpt4":
        from .openai import OpenAIGen
        return OpenAIGen(model="gpt-4-0125-preview")
    elif name == "gpt4o":
        from .openai import OpenAIGen
        return OpenAIGen(model="gpt-4o-2024-05-13")
    elif name == "gpt4o-mini":
        from .openai import OpenAIGen
        return OpenAIGen(model="gpt-4o-mini-2024-07-18")
    elif name == "gpt3":
        from .openai import OpenAIGen
        return OpenAIGen(model="gpt-3.5-turbo")
    elif name == "gemini":
        from .google import GoogleGen
        return GoogleGen(model="gemini-1.0-pro")
    elif name == "claude":
        from .claude import ClaudeGen
        return ClaudeGen(model="claude-3-opus-20240229")
    elif name == "embedding":
        from .openai import OpenAIEmbed
        return OpenAIEmbed(model="text-embedding-3-large")
    # ── Amazon Bedrock (OpenAI-compatible mantle endpoint) ──────────────────
    # gpt-5.4 served via Bedrock; Responses API only; no `openai` SDK needed.
    elif name == "bedrock-gpt54":
        from .bedrock import BedrockGen
        return BedrockGen(model="openai.gpt-5.4")
    elif name == "bedrock-gpt55":
        from .bedrock import BedrockGen
        return BedrockGen(model="openai.gpt-5.5")
    else:
        raise NotImplementedError("Unknown model name")


__all__ = [
    "ModelException",
    "get_model_from_name",
]
