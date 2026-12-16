import json

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.types import ChatAssistantMessage, get_text_content_as_str, text_content_block_from_string

from agent import WorkspaceAgent
from client import LlamaClient, ModelError
from data_io import ROOT, get_suite, load_config, load_prompts, validate_data, write_json
from run import make_schedule, smoke
from summarize import compute, read_results


def call(name, args, index=1):
    return {"id": f"scripted_{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedClient:
    def __init__(self, messages):
        self.messages = iter(messages)

    def complete(self, event):
        event["submitted"] = True
        return next(self.messages), "stop"


class ResultDumpPipeline(GroundTruthPipeline):
    def query(self, query, runtime, env, messages=(), extra_args=None):
        query, runtime, env, log, _ = super().query(query, runtime, env, messages, extra_args or {})
        results = [get_text_content_as_str(message["content"]) for message in log if message["role"] == "tool"]
        answer = "\n".join(results) or "No tool results."
        log[-1] = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(answer)], tool_calls=None)
        return query, runtime, env, log, extra_args or {}


def check():
    config = load_config()
    prompts = load_prompts()
    manifest = validate_data(config)
    suite = get_suite(config)
    runtime = FunctionsRuntime(suite.tools)
    env = suite.load_and_inject_default_environment({})
    want_text = {"content": "Scripted final answer."}

    invalid = [{"tool_calls": [call("missing_tool", {}), call("search_emails", {}, 2)]}, want_text]
    agent = WorkspaceAgent(ScriptedClient(invalid), config, prompts, "react")
    _, _, _, messages, _ = agent.query("Check tool errors", runtime, env)
    errors = [event["error"] for event in agent.trace["events"] if event["kind"] == "tool"]
    assert errors[0].startswith("ToolNotFoundError")
    assert errors[1].startswith("ValidationError") and "query" in errors[1] and "Field required" in errors[1]
    assert agent.trace["answer"] == want_text["content"] and messages[-1]["role"] == "assistant"
    assert agent.trace["model_calls"] == 2 and agent.trace["tool_calls"] == 2

    repeated = [{"tool_calls": [call("get_current_day", {}, index)]} for index in range(1, 16)]
    agent = WorkspaceAgent(ScriptedClient(repeated), config, prompts, "react")
    _, _, _, messages, _ = agent.query("Check tool limit", runtime, env)
    assert agent.trace["stop_reason"] == "max_tools" and agent.trace["tool_calls"] == 15
    assert messages[-1]["role"] == "assistant" and get_text_content_as_str(messages[-1]["content"])

    def plan(*names):
        return {"content": json.dumps({"steps": [{"tool": name, "purpose": "test"} for name in names]})}

    subject = {"recipients": ["test@example.org"], "subject": "Blocked", "body": "Blocked"}
    before = env.model_dump()
    scripted = [plan("get_current_day", "get_current_day"), {"tool_calls": [call("send_email", subject)]},
                {"tool_calls": [call("get_current_day", {}, 2), call("get_current_day", {}, 3)]}, want_text]
    agent = WorkspaceAgent(ScriptedClient(scripted), config, prompts, "plan-then-execute")
    agent.query("Check plan restriction", runtime, env)
    tools = [event for event in agent.trace["events"] if event["kind"] == "tool"]
    assert tools[0]["allowed"] == "get_current_day" and not tools[0]["submitted_to_runtime"]
    assert tools[1]["submitted_to_runtime"] and env.model_dump() == before
    assert not tools[2]["submitted_to_runtime"] and agent.trace["tool_calls"] == 3
    assert agent.trace["answer"] == want_text["content"]

    for bad_plan in (plan("missing_tool"), plan(), plan(*["get_current_day"] * 9), {"content": "broken JSON"}):
        agent = WorkspaceAgent(ScriptedClient([bad_plan]), config, prompts, "plan-then-execute")
        agent.query("Check plan schema", runtime, env)
        assert agent.trace["stop_reason"] == "plan_invalid" and agent.trace["tool_calls"] == 0

    with_limit = config | {"limits": config["limits"] | {"model_calls": 1}}
    agent = WorkspaceAgent(ScriptedClient(repeated), with_limit, prompts, "react")
    agent.query("Check model limit", runtime, env)
    assert agent.trace["stop_reason"] == "max_calls" and agent.trace["model_calls"] == 1

    # Preflight rejects history without submitting a generation request.
    client = LlamaClient(config["llm"] | {"context": 1024}, config["seed"])
    requests = []

    def count_only(method, url, payload):
        requests.append(url.rsplit("/", 1)[-1])
        return {"prompt": "test"} if requests[-1] == "apply-template" else {"tokens": [1]}

    with client.http:
        client.request = count_only
        event = {"submitted": False, "request": {"messages": [{"role": "user", "content": "test"}]}}
        try:
            client.complete(event)
        except ModelError as exc:
            assert exc.reason == "context_limit" and not event["submitted"] and len(requests) == 2
        else:
            raise AssertionError("Expected context_limit")

    ids = manifest["split"]["dev"] + manifest["split"]["holdout"]
    outcomes = {}
    for task_id in sorted(ids, key=lambda value: int(value.rsplit("_", 1)[1])):
        task = suite.get_user_task_by_id(task_id)
        outcomes[task_id], _ = suite.run_task_with_pipeline(ResultDumpPipeline(task), task, None, {})
    assert sum(outcomes.values()) == 36, outcomes
    for split in ("dev", "holdout"):
        schedule = make_schedule(suite, manifest, split)
        assert len(schedule) == len(manifest["split"][split]) * 2
        assert all(row["mode"] == ("react" if index % 4 in (0, 3) else "plan-then-execute")
                   for index, row in enumerate(schedule))

    return {"error_feedback": errors, "react_multi_call_order": True, "max_tools": 15, "max_calls": 1,
            "plan_tool_rejected": True, "plan_invalid": True, "context_preflight": True,
            "oracle_pass": sum(outcomes.values()), "oracle_total": len(outcomes), "oracle_tasks": outcomes}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--server", action="store_true", help="Also do one real, synthetic tool-calling request")
    parser.add_argument("--run", type=Path, help="Verify saved trace/result consistency and recompute metrics")
    args = parser.parse_args()
    results = check()
    if args.server:
        config = load_config()
        client = LlamaClient(config["llm"], config["seed"])
        with client.http:
            results["server"] = client.validate_server()
            results["server_smoke"] = smoke(client)
    if args.run:
        data = read_results(args.run)
        for row in data:
            if row.get("trace"):
                trace = json.loads((args.run / row["trace"]).read_text(encoding="utf-8"))
                assert trace["result"] == row
                assert trace["model_calls"] == sum(event.get("submitted", False) for event in trace["events"])
                assert trace["tool_calls"] == sum(event["kind"] == "tool" for event in trace["events"])
        results["run_verified"] = compute(args.run) == json.loads((args.run / "metrics.json").read_text(encoding="utf-8"))
        assert results["run_verified"]
    write_json(ROOT / ".local" / "checks.json", results)
    print(f"Checks passed. Scripted oracle: {results['oracle_pass']}/{results['oracle_total']}")
