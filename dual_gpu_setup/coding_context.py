"""The coding agent's working memory: how much of a conversation is sent, when it is compacted, and loop detection.

Two rules keep a long task moving on a small context window:
  * The conversation only ever grows, until it is compacted in one step. Rewriting old messages on every turn made the
    model forget what it had just read (so it read it again, forever) and made the server re-process the whole prompt.
  * Compaction keeps facts the harness knows for certain -- the request, the task list, the files and what they define,
    command results -- and adds the model's own notes. The model never has to re-read a file to learn what it did.

Everything here is pure: no disk, no database, no model calls.
"""
from __future__ import annotations

import json
import re
import zlib
from collections import Counter

CHARS_PER_TOKEN = 3.2  # a cautious first guess; replaced by the model's own measured ratio after the first reply
MIN_RATIO, MAX_RATIO = 1.5, 6.0
READ_TOOLS = ("read_file", "list_files", "search_files")
REVIEW_TAG, MEMORY_TAG, NUDGE_TAG = "_review", "_memory", "_nudge"
MAX_PLAN_ITEMS = 40
PLAN_STATES = ("pending", "in_progress", "done")
ALREADY_SHOWN = ("[Unchanged since you last called this. The result is already above in this conversation, so it is not "
                 "repeated. Use it and take the next step.]")

NO_ROOM = ("[Not done: your context window is almost full, and reading more now would push out what you have just read. Act on "
           "what you have first, such as editing those files. Then read the next one.]")


# --------------------------------------------------------------------- a reply that repeats itself

class Echo:
    """Notices a reply that has got stuck repeating itself, which would otherwise run on to its output limit.

    Text that repeats compresses to almost nothing. Measured over 8,000 characters: a stuck reviewer 4%, ordinary thinking
    33% or more, ordinary code 22% or more. Files get a lower limit than thinking, as generated data can repeat a lot."""
    WINDOW, EVERY = 8000, 1000
    LIMITS = {"reasoning": 0.10, "content": 0.05, "tool": 0.03}

    def __init__(self):
        self._kind, self._text, self._unchecked = "", "", 0

    def heard(self, kind: str, text: str) -> bool:
        """Add the next piece of a reply. True when it is repeating itself."""
        if kind != self._kind:
            self._kind, self._text, self._unchecked = kind, "", 0
        self._text = (self._text + text)[-self.WINDOW:]
        self._unchecked += len(text)
        if self._unchecked < self.EVERY or len(self._text) < self.WINDOW:
            return False
        self._unchecked = 0
        data = self._text.encode("utf-8", errors="replace")
        return len(zlib.compress(data)) < len(data) * self.LIMITS[kind]


# --------------------------------------------------------------------- size of a conversation

def output_reserve(window: int) -> int:
    """Tokens kept free for the model's reply: 30% of the window, at most 24K (a long file plus its thinking)."""
    return max(1024, min(24_576, int(window * 0.3)))


def prompt_limit(window: int) -> int:
    """The prompt size, in tokens, at which a conversation is compacted."""
    return max(1024, window - output_reserve(window))


def outgoing(messages: list[dict]) -> list[dict]:
    """What is sent to the model: without the harness's own tags, and without thinking from before the last user
    message. The result only changes at its end from one turn to the next, so the server can reuse its prompt cache."""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    result: list[dict] = []
    for index, message in enumerate(messages):
        clean = {k: v for k, v in message.items() if not k.startswith("_")}
        if index < last_user:
            clean.pop("reasoning_content", None)
        if result and clean.get("role") == "user" == result[-1].get("role"):
            # some chat templates refuse two user messages in a row
            result[-1] = {**result[-1], "content": f"{result[-1]['content']}\n\n{clean['content']}"}
        else:
            result.append(clean)
    return result


def size_chars(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)


def filling(messages: list[dict], tools: list[dict], system: object, prompt_tokens: int, reply_tokens: int) -> dict:
    """What fills the context window, in tokens: the model server counts the whole prompt, and it is shared out here by
    length. Understands both OpenAI and Anthropic messages."""
    sizes = {"messages": 0, "results": 0, "tools": len(json.dumps(tools, ensure_ascii=False)) if tools else 0,
             "system": len(json.dumps(system, ensure_ascii=False)) if system else 0}
    for message in messages:
        size = len(json.dumps(message, ensure_ascii=False))
        role, content = message.get("role"), message.get("content")
        if role in ("system", "developer"):
            sizes["system"] += size
        elif role == "tool":
            sizes["results"] += size
        else:
            found = sum(len(json.dumps(block, ensure_ascii=False)) for block in content
                        if isinstance(block, dict) and block.get("type") == "tool_result") \
                if isinstance(content, list) else 0
            sizes["results"] += found
            sizes["messages"] += size - found
    total = sum(sizes.values()) or 1
    parts = {name: round(prompt_tokens * size / total) for name, size in sizes.items()}
    parts["messages"] += prompt_tokens + reply_tokens - sum(parts.values())
    return parts


class Meter:
    """Estimates prompt tokens from characters, calibrated with the token counts the model server reports."""

    def __init__(self, tools_chars: int = 0):
        self.ratio = CHARS_PER_TOKEN
        self.tools_chars = tools_chars
        self._sent = 0

    def tokens(self, messages: list[dict]) -> int:
        return int((size_chars(outgoing(messages)) + self.tools_chars) / self.ratio) + 1

    def sending(self, sent: list[dict]) -> int:
        self._sent = size_chars(sent) + self.tools_chars
        return int(self._sent / self.ratio) + 1

    def reported(self, input_tokens) -> None:
        # a very small prompt is mostly template text, which says little about code and prose
        if isinstance(input_tokens, (int, float)) and input_tokens >= 500 and self._sent:
            self.ratio = max(MIN_RATIO, min(MAX_RATIO, self._sent / input_tokens))


# --------------------------------------------------------------------- compaction

NOTES_REQUEST = (
    "Your context window is almost full, so this conversation is about to be replaced by a summary. Write hand-off notes "
    "for yourself. The request, the task list, the list of files and what they define, and recent command results are "
    "kept for you; do not repeat them. Cover: design decisions and why, conventions and interfaces the remaining work "
    "must follow, commands that work here, problems found and how they were solved, and the exact next step. "
    "At most 300 words, plain text, no tool calls.")


def clip(text: str, limit: int) -> str:
    """Shorten the middle: the start says what something is, the end usually says what is wanted."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    return f"{text[:head]}\n[... {len(text) - limit} characters left out ...]\n{text[-(limit - head):]}"


_PROBLEM = re.compile(r"\b(error|fail(ed|ure)?|exception|fatal|panic|assert\w*|cannot|undefined|unresolved)\b|^E  "
                      r"|\w+(Error|Exception)\b", re.IGNORECASE)
_PASSED = re.compile(r"(\.\.\. ok|\bPASSED\b.*)$")
_RULER = re.compile(r"^[-=_~*.\s]*$")


def condense(text: str, limit: int) -> str:
    """A long command output, as its distinct problem lines and its end. Fifty copies of one traceback would push the
    work itself out of the context window."""
    if len(text) <= limit:
        return text
    seen: Counter = Counter()
    for line in text.splitlines():
        line = line.strip()[:240]
        if _PROBLEM.search(line) and not _RULER.match(line) and not _PASSED.search(line):
            seen[line] += 1
    kept, used = [], 0
    for line, count in seen.items():
        line += f"  (x{count})" if count > 1 else ""
        used += len(line) + 1
        if used > limit * 0.6:
            kept.append("[... more problem lines ...]")
            break
        kept.append(line)
    tail = text[-(limit - min(used, int(limit * 0.6))):]
    head = "Problem lines found in the output:\n" + "\n".join(kept) + "\n\n" if kept else ""
    return f"[The output was long and is shortened here.]\n{head}The end of the output:\n{tail}"


def clip_list(texts: list[str], limit: int) -> list[str]:
    """The user's messages within `limit` characters: the first (the task) and the latest matter most."""
    if sum(map(len, texts)) <= limit or not texts:
        return texts
    if len(texts) == 1:
        return [clip(texts[0], limit)]
    first, last = clip(texts[0], int(limit * 0.6)), clip(texts[-1], int(limit * 0.3))
    middle, left = [], limit - len(first) - len(last)
    for text in reversed(texts[1:-1]):
        if len(text) > left:
            middle.append("[an earlier message is left out]")
            break
        middle.append(text)
        left -= len(text)
    return [first, *reversed(middle), last]


def plan_text(plan: list[dict]) -> str:
    marks = {"done": "[x]", "in_progress": "[>]", "pending": "[ ]"}
    return "\n".join(f"{marks[i['status']]} {i['step']}" for i in plan)


def memory_message(requests: list[str], window_chars: int, *, plan: list[dict] | None = None, files: list[str] | None = None,
                   commands: list[str] | None = None, findings: str = "", notes: str = "") -> dict:
    """One user message that stands in for everything that was compacted."""
    parts = ["[The earlier conversation was compacted to free up context. This summary replaces it; the files on disk "
             "are the source of truth.]"]
    asked = clip_list(requests, int(window_chars * 0.25))
    if asked:
        parts.append("## What the user asked for\n" + "\n\n".join(asked))
    if plan:
        parts.append("## Task list\n" + clip(plan_text(plan), int(window_chars * 0.05)))
    if files:
        parts.append("## Files written so far, and what they define\n" + clip("\n".join(files), int(window_chars * 0.12)))
    if commands:
        parts.append("## Latest commands\n" + clip("\n".join(commands), int(window_chars * 0.04)))
    if findings:
        parts.append("## Open review findings\n" + clip(findings, int(window_chars * 0.06)))
    if notes:
        parts.append("## Your notes\n" + clip(notes, int(window_chars * 0.06)))
    parts.append("Continue with the next unfinished step. Read a file only when you need its exact text to edit it or "
                 "to call into it.")
    return {"role": "user", "content": "\n\n".join(parts), MEMORY_TAG: True}


def recent_tail(messages: list[dict], limit_chars: int) -> list[dict]:
    """The latest complete exchanges within `limit_chars`. Never starts with a tool result, whose call would be gone."""
    start = len(messages)
    used = 0
    for index in range(len(messages) - 1, 0, -1):
        used += len(json.dumps(messages[index], ensure_ascii=False))
        if used > limit_chars:
            break
        if messages[index].get("role") in ("assistant", "user"):
            start = index
    # the previous summary is folded into the new one, never carried along as if it were a message
    return [m for m in messages[start:] if not m.get(MEMORY_TAG)]


def compact(messages: list[dict], window: int, ratio: float, requests: list[str], *, keep_tail: bool = True,
            **facts) -> list[dict]:
    """[system, summary, latest exchanges]: well under the limit, so there is room to work before the next time."""
    window_chars = int(window * ratio)
    tail = recent_tail(messages, int(window_chars * 0.28)) if keep_tail else []
    in_tail = {m["content"] for m in tail if m.get("role") == "user"}
    system = [m for m in messages[:1] if m.get("role") == "system"]
    return system + [memory_message([r for r in requests if r not in in_tail], window_chars, **facts)] + tail


# --------------------------------------------------------------------- task list

def read_plan(value) -> list[dict]:
    """The model's task list, tolerating the shapes small models produce. Raises ValueError with advice."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [line.strip("-*[] \t") for line in value.splitlines() if line.strip("-*[] \t")]
    if not isinstance(value, list) or not value:
        raise ValueError('items must be a list such as [{"step": "Create the API", "status": "pending"}].')
    plan = []
    for item in value[:MAX_PLAN_ITEMS]:
        step, status = (item, "pending") if isinstance(item, str) else ("", "pending")
        if isinstance(item, dict):
            step = str(item.get("step") or item.get("content") or item.get("task") or item.get("title") or "")
            status = str(item.get("status") or "pending").strip().lower().replace("-", "_").replace(" ", "_")
        status = {"completed": "done", "complete": "done", "doing": "in_progress", "active": "in_progress"}.get(status, status)
        if step.strip():
            plan.append({"step": step.strip()[:300], "status": status if status in PLAN_STATES else "pending"})
    if not plan:
        raise ValueError("Every item needs a step.")
    return plan


# --------------------------------------------------------------------- loop detection

class Progress:
    """Notices a model going in circles: repeating calls it has already made, with no change in between.

    `note` is called once per tool call and returns what the loop should do now: "" (carry on), "nudge" (say so),
    "reset" (start again from a fresh summary) or "stop"."""

    NUDGE, RESET, MAX_RESETS = 6, 12, 2

    def __init__(self) -> None:
        self.calls: Counter = Counter()
        self.stale = 0
        self.resets = 0
        self.idle_compactions = 0
        self._visible: set = set()

    @staticmethod
    def key(name: str, arguments: str) -> tuple[str, str]:
        try:
            return name, json.dumps(json.loads(arguments or "{}"), sort_keys=True)
        except (json.JSONDecodeError, TypeError):
            return name, str(arguments)

    def shown(self, name: str, arguments: str) -> bool:
        """Is this read's result still in the conversation, with nothing changed since?"""
        return name in READ_TOOLS and self.key(name, arguments) in self._visible

    def note(self, name: str, arguments: str, ok: bool, changed: bool) -> str:
        key = self.key(name, arguments)
        if changed:
            self.calls.clear()
            self._visible.clear()
            self.stale = 0
            self.idle_compactions = 0
            return ""
        self.calls[key] += 1
        if name == "run_command":
            self._visible.clear()  # a command may have rewritten any file
        elif ok and name in READ_TOOLS:
            self._visible.add(key)
        if self.calls[key] == 1:
            return ""
        self.stale += 1
        if self.stale == self.NUDGE:
            return "nudge"
        if self.stale >= self.RESET:
            self.resets += 1
            self.stale = 0
            return "reset" if self.resets <= self.MAX_RESETS else "stop"
        return ""

    def compacted(self) -> None:
        """Earlier results are no longer in the conversation, so reading them again is legitimate -- but the counts stay:
        a loop that spans compactions is still a loop. So is filling the context again and again without changing
        anything, however varied the reading."""
        self._visible.clear()
        self.idle_compactions += 1
