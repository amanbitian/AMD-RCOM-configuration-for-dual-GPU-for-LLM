"""Qualify split inference with deterministic prompts and known answers."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any
from urllib import request as urlrequest

CASES = {
    "sum": ("What is 12 plus 15? Reply with just the number.", "27"),
    "copy": ("Repeat the text inside the brackets exactly, without the brackets: [maple-river-41]", "maple-river-41"),
    "order": ("Sort these letters in alphabetical order and reply with only the three letters, without spaces: C A B", "abc"),
}
REFERENCE_VERSION = 1


def _ask(base_url: str, model: str, timeout: float, prompt: str) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "top_k": 1, "seed": 1, "max_tokens": 96, "stream": False, "cache_prompt": False,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urlrequest.Request(f"{base_url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urlrequest.urlopen(req, timeout=timeout) as response:  # noqa: S310 - loopback llama-server
        message = json.loads(response.read().decode("utf-8"))["choices"][0]["message"]
    return str(message.get("content") or "")


def degenerate(text: str) -> str | None:
    """Why this answer looks like corrupt output, or None."""
    if not text.strip():
        return "empty answer"
    printable = sum(1 for c in text if c.isprintable() or c in "\n\t")
    if printable / len(text) < 0.9:
        return "mostly non-text characters"
    tokens = re.findall(r"\S+", text)
    if len(tokens) >= 8 and len(set(tokens)) <= max(1, len(tokens) // 8):
        return "one token repeated"
    if len(text) >= 8 and len(set(text)) == 1:
        return "one character repeated"
    return None


def _normalized(answer: str) -> str:
    return answer.strip().strip("`'\".").strip().casefold()


def run_split_canary(base_url: str, model: str, timeout: float = 60.0,
                     reference: Path | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"ok": False, "expected_answer_seen": False, "detail": "",
                              "reference": str(reference) if reference else "known answers"}
    try:
        expected = {key: answer for key, (_, answer) in CASES.items()}
        if reference:
            data = json.loads(reference.read_text(encoding="utf-8"))
            if data.get("version") != REFERENCE_VERSION or data.get("model") != model:
                raise ValueError("Reference version or model does not match this split.")
            if not isinstance(data.get("answers"), dict) or data["answers"].keys() != CASES.keys():
                raise ValueError("Reference does not cover the current canary prompts.")
            expected = data["answers"]
        for key, (prompt, _) in CASES.items():
            first = _ask(base_url, model, timeout, prompt)
            second = _ask(base_url, model, timeout, prompt)
            problem = degenerate(first) or degenerate(second)
            if problem or first != second or _normalized(first) != _normalized(expected[key]):
                result["sample"] = first[:120]
                result["detail"] = f"{key}: " + (problem or (
                    "greedy output changed between repeated requests" if first != second
                    else "output disagrees with the reference"))
                return result
    except Exception as exc:  # noqa: BLE001 - an unreachable or erroring server fails the canary
        result["detail"] = f"canary failed: {type(exc).__name__}: {exc}"
        return result
    result.update(ok=True, expected_answer_seen=True, detail="All prompts matched the reference twice.")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture canary outputs from a known-good local llama-server.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    answers = {}
    for key, (prompt, _) in CASES.items():
        first = _ask(args.url.rstrip("/"), args.model, 60, prompt)
        second = _ask(args.url.rstrip("/"), args.model, 60, prompt)
        if degenerate(first) or first != second:
            parser.error(f"The reference server returned unstable or unreadable output for {key}.")
        answers[key] = first
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"version": REFERENCE_VERSION, "model": args.model, "answers": answers}, stream, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
