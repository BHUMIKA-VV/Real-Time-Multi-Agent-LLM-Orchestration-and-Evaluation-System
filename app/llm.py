import json
import os
import re
from typing import Any

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def _extract_json(text: str) -> str:
    if not text:
        raise ValueError("Empty LLM response")
    match = re.search(r"```json\s*(.*?)```", text, re.S | re.I)
    if match:
        return match.group(1).strip()
    match = re.search(r"```(.*?)```", text, re.S)
    if match:
        return match.group(1).strip()
    return text.strip()


def _parse_json(text: str) -> dict[str, Any]:
    body = _extract_json(text)
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        body = body.strip()
        if body.startswith("{") and body.endswith("}"):
            body = body.replace("\n", " ").replace("\"\"", "\"")
        return json.loads(body)


def call_llm(messages: list[dict[str, str]], model: str | None = None, temperature: float = 0.0, max_tokens: int = 512) -> str:
    model = model or OPENAI_MODEL
    if OPENAI_API_KEY is None:
        raise RuntimeError("OPENAI_API_KEY is required for LLM planning.")
    try:
        import openai
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc
    openai.api_key = OPENAI_API_KEY
    response = openai.ChatCompletion.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def call_llm_stream(messages: list[dict[str, str]], model: str | None = None, temperature: float = 0.0, max_tokens: int = 512):
    """Simulated streaming: yields tokens one by one."""
    full_response = call_llm(messages, model=model, temperature=temperature, max_tokens=max_tokens)
    for token in full_response.split():
        yield token + " "  # Add space back


def _safe_tool_result(tool_result: Any) -> str:
    try:
        return json.dumps(tool_result)
    except Exception:
        return json.dumps({"error": "Tool result not JSON serializable"})


def _extract_tool_calls(assistant_message: Any) -> list[Any]:
    # OpenAI legacy SDK returns message.tool_calls; some wrappers may use tool_calls directly.
    if not assistant_message:
        return []
    tool_calls = getattr(assistant_message, "tool_calls", None)
    if tool_calls is None:
        tool_calls = assistant_message.get("tool_calls") if isinstance(assistant_message, dict) else None
    return list(tool_calls or [])


def call_llm_json(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    tools: list[dict[str, Any]] | None = None,
    tool_registry: dict[str, Any] | None = None,
    max_tool_iterations: int = 5,
) -> dict[str, Any]:
    """Call model and (optionally) execute OpenAI tool calls.

    - If `tools` and `tool_registry` are provided and the model returns `tool_calls`,
      this function will execute tools and append `role='tool'` messages with `tool_call_id`.
    - Uses a bounded loop (`max_tool_iterations`) to avoid infinite recursion.
    """

    model = model or OPENAI_MODEL
    if OPENAI_API_KEY is None:
        raise RuntimeError("OPENAI_API_KEY is required for LLM planning.")

    try:
        import openai
    except ImportError as exc:
        raise RuntimeError("openai package is not installed") from exc

    openai.api_key = OPENAI_API_KEY

    tool_registry = tool_registry or {}

    # Ensure caller can pass tuples or other mapping types; normalize to expected structure.
    chat_messages: list[dict[str, Any]] = list(messages)

    for _ in range(max_tool_iterations):
        response = openai.ChatCompletion.create(
            model=model,
            messages=chat_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
        )

        assistant_message = response.choices[0].message

        tool_calls = _extract_tool_calls(assistant_message)
        if not tool_calls:
            # No tool calls: parse final JSON response
            content = getattr(assistant_message, "content", None) or (assistant_message.get("content") if isinstance(assistant_message, dict) else None)
            return _parse_json(content or "{}")

        # Append assistant message (content may be empty in tool-call responses)
        chat_messages.append({
            "role": "assistant",
            "content": getattr(assistant_message, "content", None) or "",
            "tool_calls": [
                {
                    "id": getattr(tc, "id", None) or (tc.get("id") if isinstance(tc, dict) else None),
                    "type": getattr(tc, "type", None) or (tc.get("type") if isinstance(tc, dict) else None),
                    "function": {
                        "name": getattr(getattr(tc, "function", None), "name", None)
                        or (tc.get("function", {}).get("name") if isinstance(tc, dict) else None),
                        "arguments": getattr(getattr(tc, "function", None), "arguments", None)
                        or (tc.get("function", {}).get("arguments") if isinstance(tc, dict) else None),
                    },
                }
                for tc in tool_calls
            ],
        })

        # Execute tools (support multiple tool calls)
        for tc in tool_calls:
            tc_id = getattr(tc, "id", None) if not isinstance(tc, dict) else tc.get("id")
            fn_obj = getattr(tc, "function", None) if not isinstance(tc, dict) else tc.get("function", {})
            fn_name = getattr(fn_obj, "name", None) if not isinstance(fn_obj, dict) else fn_obj.get("name")
            fn_args_raw = getattr(fn_obj, "arguments", None) if not isinstance(fn_obj, dict) else fn_obj.get("arguments")

            # Parse arguments (OpenAI provides JSON string)
            fn_args: dict[str, Any]
            if isinstance(fn_args_raw, str):
                try:
                    fn_args = json.loads(fn_args_raw)
                except Exception:
                    fn_args = {"_raw": fn_args_raw}
            elif isinstance(fn_args_raw, dict):
                fn_args = fn_args_raw
            else:
                fn_args = {"_raw": fn_args_raw}

            tool_fn = tool_registry.get(fn_name)
            if not tool_fn:
                tool_output = {"status": "UNAVAILABLE", "error": f"Unknown tool: {fn_name}", "args": fn_args}
            else:
                try:
                    # Tool functions may accept either (input:str) or **kwargs
                    tool_output = tool_fn(**fn_args)
                except TypeError:
                    tool_output = tool_fn(fn_args)
                except Exception as exc:
                    tool_output = {"status": "ERROR", "error": str(exc), "args": fn_args}

            chat_messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": _safe_tool_result(tool_output),
            })

        # Continue loop: next completion request will use updated messages

    # If we exhausted tool iterations, fail safely
    return {"error": "Tool call loop exceeded max_tool_iterations"}

