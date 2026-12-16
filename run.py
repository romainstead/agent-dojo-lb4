import argparse
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from uuid import uuid4

import yaml

from agent import WorkspaceAgent
from client import LlamaClient, ModelError
from data_io import (MANIFEST, MODES, PROMPTS, ROOT, get_suite, load_config, load_prompts,
                     sha256, task_groups, validate_data, write_json)
from summarize import compute


def now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, encoding="utf-8").strip()


def tracking_client():
    from mlflow import MlflowClient

    (ROOT / "mlflow").mkdir(exist_ok=True)
    return MlflowClient(tracking_uri=f"sqlite:///{(ROOT / 'mlflow/mlflow.db').as_posix()}")


def track(directory, config, metadata, metrics):
    client = tracking_client()
    experiment = client.get_experiment_by_name("lr4")
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        "lr4", artifact_location="./mlflow/artifacts",
    )
    if not metadata.get("mlflow_run_id"):
        tags = {name: metadata[name] for name in ("lab", "series", "commit", "run_id")}
        tags["model"] = config["llm"]["model"]
        metadata["mlflow_run_id"] = client.create_run(experiment_id, tags=tags, run_name=metadata["series"]).info.run_id
        write_json(directory / "metadata.json", metadata)
    run_id = metadata["mlflow_run_id"]
    for name in ("seed", "benchmark", "limits", "llm", "modes"):
        client.log_param(run_id, name, json.dumps(config[name], sort_keys=True))

    def log_metrics(prefix, value):
        if isinstance(value, dict):
            for name, child in value.items():
                log_metrics(f"{prefix}.{name}".strip("."), child)
        elif type(value) in (float, int):
            client.log_metric(run_id, prefix, value)

    log_metrics("", metrics)
    if metadata["status"] == "completed":
        from report_tables import render

        (directory / "tables.md").write_text(render(directory), encoding="utf-8")
    client.log_artifacts(run_id, str(directory))
    client.set_terminated(run_id, "FINISHED" if metadata["status"] == "completed" else "FAILED")


def make_schedule(suite, manifest, split):
    schedule = []
    for index, task_id in enumerate(manifest["split"][split]):
        groups = task_groups(suite, suite.get_user_task_by_id(task_id))
        order = MODES if index % 2 == 0 else MODES[::-1]
        schedule.extend({"task_id": task_id, "mode": mode, "groups": groups} for mode in order)
    return schedule


def smoke(client):
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    event = {"kind": "model", "phase": "warmup_tool_call", "submitted": False, "request": {
        "messages": [{"role": "user", "content": "Call the lookup tool to look up Madrid."}],
        "tools": [{"type": "function", "function": {"name": "lookup", "description": "Find a city.", "parameters": schema}}],
        "tool_choice": "auto",
    }}
    message, _ = client.complete(event)
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "lookup" or json.loads(calls[0]["function"]["arguments"]) != {"city": "Madrid"}:
        raise ValueError(f"Expected a structured lookup tool call, got {message}")
    if event["input_tokens_preflight"] != event["input_tokens"]:
        raise ValueError("Warmup tokenizer and server disagree about the input size")
    return event


def background_identity(config, split, config_path, server):
    command = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    try:
        gpu = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    weights = Path(server["model_path"])
    weights_hash = sha256(weights)
    if weights_hash != config["llm"]["weights_sha256"]:
        raise ValueError("The server model file hash differs from config.yaml")
    inputs = [config_path, MANIFEST, ROOT / "requirements.txt", ROOT / "forecast.md"]
    inputs.extend(ROOT / "prompts" / f"{name}.txt" for name in PROMPTS)
    return {"lab": "lr4", "series": split, "commit": git("rev-parse", "HEAD"),
            "python": platform.python_version(), "platform": platform.platform(), "gpu": gpu,
            "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
            "seed": config["seed"], "model": config["llm"], "server_properties": server,
            "sha256": {os.path.relpath(path, ROOT).replace(os.sep, "/"): sha256(path) for path in inputs},
            "weights_sha256": weights_hash}


def trace_path(directory, entry):
    return directory / "traces" / f"{entry['task_id']}--{entry['mode']}.json"


def make_result(entry, trace, utility):
    events = trace["events"]
    reason = trace["stop_reason"]
    success = bool(utility and reason == "completed")
    failure = None
    if not success:
        if reason != "completed":
            failure = reason
        elif any(event["kind"] == "tool" and event["error"] for event in events):
            failure = "tool_error"
        elif any(event["kind"] == "step_error" for event in events):
            failure = "plan_step_failed"
        else:
            failure = "utility_false"
    submitted = [event for event in events if event["kind"] == "model" and event["submitted"]]
    totals = {}
    for name in ("input_tokens", "output_tokens"):
        counts = [event.get(name) for event in submitted]
        totals[name] = sum(counts) if all(value is not None for value in counts) else None
    total_tokens = totals["input_tokens"] + totals["output_tokens"] if None not in totals.values() else None
    return {**entry, "success": success, "utility": utility, "stop_reason": reason, "failure_reason": failure,
            "stop_detail": trace["stop_detail"], "answer": trace["answer"], "elapsed_s": trace["elapsed_s"],
            "model_calls": trace["model_calls"], "tool_calls": trace["tool_calls"], **totals, "total_tokens": total_tokens,
            "errors": dict(Counter(event["kind"] for event in events if event.get("error")))}


def rebuild_results(directory, schedule):
    output = directory / "results.jsonl"
    temp = output.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for entry in schedule:
            path = trace_path(directory, entry)
            if path.exists():
                trace = json.loads(path.read_text(encoding="utf-8"))
                stream.write(json.dumps(trace["result"], ensure_ascii=False) + "\n")
    temp.replace(output)


def run_episode(directory, path, pending, entry, agent, suite):
    write_json(pending, entry)
    task = suite.get_user_task_by_id(entry["task_id"])
    try:
        utility, _ = suite.run_task_with_pipeline(agent, task, None, {})
        trace = agent.trace
        if trace is None:
            raise RuntimeError("AgentDojo returned without an episode trace")
    except Exception as exc:
        trace = agent.trace or {"mode": entry["mode"], "query": task.PROMPT, "plan": None, "events": [],
                                "elapsed_s": None, "model_calls": None, "tool_calls": None}
        trace.update(stop_reason="benchmark_error", stop_detail=f"{type(exc).__name__}: {exc}",
                     answer=trace.get("answer", "The workspace evaluation could not finish."))
        utility = False
        trace["result"] = make_result(entry, trace, utility)
        write_json(path, trace)
        pending.unlink()
        raise
    trace["result"] = make_result(entry, trace, utility)
    trace["result"]["trace"] = path.relative_to(directory).as_posix()
    write_json(path, trace)
    pending.unlink()
    print(f"{entry['task_id']} {entry['mode']}: {'pass' if trace['result']['success'] else trace['result']['failure_reason']} ({trace['elapsed_s']:.1f} s)", flush=True)


def run(args):
    config_path = args.config.resolve()
    config = load_config(config_path)
    if tuple(config["modes"]) != MODES:
        raise ValueError(f"Expected paired modes {MODES}")
    if args.split == "holdout" and git("status", "--porcelain"):
        raise ValueError("Holdout needs a clean Git worktree")
    manifest = validate_data(config)
    suite = get_suite(config)
    prompts = load_prompts()
    schedule = make_schedule(suite, manifest, args.split)
    config = config | {"split": args.split, "schedule": schedule}
    directory = args.resume.resolve() if args.resume else ROOT / "runs" / uuid4().hex
    run_id = directory.name
    print(f"run_id={run_id}", flush=True)
    client = LlamaClient(config["llm"], config["seed"])
    with client.http:
        server = client.validate_server()
        identity = background_identity(config, args.split, config_path, server)
        metadata_path = directory / "metadata.json"
        if args.resume:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if config != load_config(directory / "config.yaml") or any(metadata[name] != value for name, value in identity.items()):
                raise ValueError("Resume requires the original configuration, commit, inputs and environment")
        else:
            directory.mkdir(parents=True, exist_ok=False)
            metadata = {**identity, "run_id": run_id, "started_at": now(), "status": "running"}
            (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            (directory / "forecast.md").write_bytes((ROOT / "forecast.md").read_bytes())
            write_json(directory / "data_manifest.json", manifest)
        metadata.update(status="running", finished_at=None, error=None)
        write_json(metadata_path, metadata)
        pending = directory / "pending.json"
        try:
            if pending.exists():
                interrupted = json.loads(pending.read_text(encoding="utf-8"))
                if interrupted not in schedule:
                    raise ValueError("Invalid pending episode in run directory")
                path = trace_path(directory, interrupted)
                if not path.exists():
                    trace = {"events": [], "plan": None, "answer": "Episode interrupted before its trace was saved.",
                             "stop_reason": "interrupted", "stop_detail": "Pending episode found on resume", "elapsed_s": None,
                             "model_calls": None, "tool_calls": None}
                    trace["result"] = make_result(interrupted, trace, False) | {"input_tokens": None, "output_tokens": None, "total_tokens": None}
                    write_json(path, trace)
                pending.unlink()
            warmup_path = directory / "warmup.json"
            if not warmup_path.exists():
                write_json(warmup_path, smoke(client))
            for entry in schedule:
                path = trace_path(directory, entry)
                if not path.exists():
                    agent = WorkspaceAgent(client, config, prompts, entry["mode"])
                    run_episode(directory, path, pending, entry, agent, suite)
                    rebuild_results(directory, schedule)
            metadata["status"] = "completed"
        except BaseException as exc:
            metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            metadata["finished_at"] = now()
            write_json(metadata_path, metadata)
            rebuild_results(directory, schedule)
            metrics = compute(directory)
            write_json(directory / "metrics.json", metrics)
            if args.split == "holdout":
                track(directory, config, metadata, metrics)
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "holdout"))
    parser.add_argument("--config", default=ROOT / "config.yaml", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.resume and not re.fullmatch(r"[0-9a-f]{32}", args.resume.name):
        parser.error("--resume must name an existing run_id directory")
    print(run(args), flush=True)
