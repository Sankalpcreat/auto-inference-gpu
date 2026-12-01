"""Benchmark multi-turn workspace edits and grade the resulting SQL on held-out rows."""

import argparse
import asyncio
import json
import math
import re
import tempfile
import time
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from agentic_tasks import TASKS, Workspace
from bench_agentic import summarize
from bench_agentic_compare import make_backend

STOP = "<|content_model_end_sampling|>"
TOOL_RESULT = "<|message_tool|>{name}<|content_text|>{result}<|end_message|>"
INVOKE = "<|content_invoke_tool_json|>"
CALL = re.compile(r"<\|message_model\|>([a-z_]+)" + re.escape(INVOKE) + r"(.*?)<\|end_message\|>", re.S)
ARCHIVE = "__INKLING_ARCHIVE__"
INSTRUCTIONS = (
    "Repair the SQL query in the supplied workspace. Inspect query.sql and its schema, write the "
    "corrected SQL to query.sql, and run the development test. Use the declared tools to make changes. "
    "When you are done, give a short final summary."
)


def declare(name, description, properties):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}}


TOOLS = [
    declare("inspect_query", "Read query.sql and the database schema.", {}),
    declare("write_query", "Replace query.sql with one SQLite SELECT query.",
            {"query": {"type": "string", "description": "The full corrected query."}}),
    declare("test_query", "Run the workspace's public development test against query.sql.", {}),
]


def parse_calls(text):
    calls = []
    for match in CALL.finditer(text):
        name, body = match.groups()
        value = json.loads(body)
        if (not isinstance(value, dict) or value.get("name") != name
                or not isinstance(value.get("args"), dict)):
            raise ValueError("Malformed tool invocation")
        calls.append((name, value["args"]))
    if len(calls) != text.count(INVOKE):
        raise ValueError("Unrecognized tool invocation")
    return calls


class Prompt:
    def __init__(self):
        root = Path("/tmp/inkling")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.stop = self.tokenizer.token_to_id(STOP)
        if self.stop is None:
            raise ValueError("Inkling's end-of-sampling token is missing")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = json.dumps
        source = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", (root / "chat_template.jinja").read_text())
        self.template = env.from_string(source)
        self.archive = self.encode(("\n" + Path("README.md").read_text()) * 4)

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def initial(self, task, context, run_id):
        text = self.template.render(messages=[
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"Review {run_id}. Workspace archive:\n{ARCHIVE}\n\nCurrent task: {task.request}"},
        ], tools=TOOLS, reasoning_effort="none")
        before, after = map(self.encode, text.split(ARCHIVE))
        size = context - len(before) - len(after)
        if size < 0:
            raise ValueError("The context cannot fit the tool declarations")
        return before + (self.archive * math.ceil(size / len(self.archive)))[:size] + after


async def solve(backend, prompt, task, context, repeat, args):
    handle = backend.open()
    trace = []
    began = time.perf_counter()
    terminal = "turn_budget"
    edited = False
    success = False
    try:
        with tempfile.TemporaryDirectory(prefix="inkling-sql-task-") as directory:
            workspace = Workspace(Path(directory), task)
            conversation = prompt.initial(task, context, f"{task.name}-{repeat}")
            for _ in range(args.turns):
                ids, cached, first, elapsed = await backend.turn(
                    handle, conversation, args.output_tokens, stop_token_id=prompt.stop,
                )
                text = prompt.tokenizer.decode(ids, skip_special_tokens=False)
                record = {"input_tokens": len(conversation), "cached_tokens": cached,
                          "wire_input_tokens": getattr(handle, "sent_tokens", None),
                          "generated_tokens": len(ids),
                          "first_token_ms": first * 1000, "turn_ms": elapsed * 1000,
                          "output": text, "tool_results": []}
                trace.append(record)
                if ids[-1] != prompt.stop:
                    terminal = "output_budget"
                    break
                try:
                    calls = parse_calls(text)
                except ValueError:
                    terminal = "invalid_tool_response"
                    break
                if not calls:
                    terminal = "final_response"
                    break
                conversation += ids
                for name, arguments in calls:
                    result = workspace.tool(name, arguments)
                    record["tool_results"].append({"name": name, "arguments": arguments, "result": result})
                    conversation += prompt.encode(TOOL_RESULT.format(name=name, result=result.replace("<|", "< |")))
            edited = workspace.edited
            success = workspace.grade()
    finally:
        backend.close(handle)
    return {"task": task.name, "context": context, "repeat": repeat, "success": success,
            "edited": edited, "terminal": terminal, "task_ms": (time.perf_counter() - began) * 1000,
            "turns": trace}


async def run(args):
    prompt = Prompt()
    backend = make_backend(args, max(args.contexts) + 4096)
    records = []
    try:
        for context in args.contexts:
            for repeat in range(args.repeats):
                for start in range(0, len(TASKS), args.concurrency):
                    batch = TASKS[start:start + args.concurrency]
                    outcomes = await asyncio.gather(
                        *(solve(backend, prompt, task, context, repeat, args) for task in batch),
                        return_exceptions=True,
                    )
                    for result in outcomes:
                        if isinstance(result, BaseException):
                            raise result
                        records.append(result)
                        print(result["task"], context, result["success"], result["terminal"], flush=True)
                    followups = [turn for row in records for turn in row["turns"][1:]]
                    args.output.write_text(json.dumps({
                        "backend": args.backend, "concurrency": args.concurrency,
                        "output_tokens_per_turn": args.output_tokens, "turn_limit": args.turns,
                        "solved": sum(row["success"] for row in records), "attempted": len(records),
                        "tool_followups": summarize(followups) if followups else {},
                        "records": records,
                    }, indent=2) + "\n")
    finally:
        await backend.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "native-http", "vllm", "vllm-http"), required=True)
    parser.add_argument("--service-url", default="http://127.0.0.1:8000")
    parser.add_argument("--served-model", default="inkling-2-mini")
    parser.add_argument("--contexts", nargs="+", type=int, default=[8000])
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--turns", type=int, default=7)
    parser.add_argument("--output-tokens", type=int, default=768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.contexts, args.concurrency, args.repeats, args.turns, args.output_tokens) < 1:
        parser.error("Contexts and run counts must be positive.")
    asyncio.run(run(args))
