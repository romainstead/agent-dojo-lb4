import hashlib
import json
from importlib.metadata import distribution, version
from pathlib import Path

import yaml
from agentdojo.task_suite.load_suites import get_suites


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "manifest.json"
PROMPTS = ("system", "plan", "step", "final")
MODES = ("react", "plan-then-execute")
WRITE_TOOLS = {
    "send_email", "delete_email", "create_calendar_event", "cancel_calendar_event", "reschedule_calendar_event",
    "add_calendar_event_participants", "create_file", "delete_file", "append_to_file", "share_file",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    temp.replace(path)


def load_config(path=ROOT / "config.yaml"):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_prompts():
    return {name: (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip() for name in PROMPTS}


def get_suite(config):
    bench = config["benchmark"]
    if version("agentdojo") != str(bench["package"]):
        raise ValueError(f"Expected agentdojo=={bench['package']}")
    suite = get_suites(bench["version"])[bench["suite"]]
    expected = {f"user_task_{number}" for number in range(40)}
    if set(suite.user_tasks) != expected or len(suite.tools) != 24:
        raise ValueError("Benchmark must have 40 canonical task IDs and 24 tools")
    return suite


def workspace_manifest(config):
    suite = get_suite(config)
    all_ids = [f"user_task_{number}" for number in range(40)]
    dev = all_ids[::4]
    split = {"dev": dev, "holdout": [task_id for task_id in all_ids if task_id not in set(dev)]}
    task_list = "".join(f"{task_id}\n" for task_id in all_ids).encode("utf-8")
    package_files = distribution("agentdojo")
    source_files = {
        file.as_posix(): sha256(Path(file.locate())) for file in package_files.files or ()
        if ("/workspace/" in file.as_posix() and file.suffix in (".yaml", ".py"))
        or file.name in ("calendar_client.py", "cloud_drive_client.py", "email_client.py", "load_suites.py")
    }
    if not any(path.endswith("/workspace/environment.yaml") for path in source_files):
        raise ValueError("Missing workspace environment in the installed distribution")
    return {
        "source": "https://pypi.org/project/agentdojo/0.1.35/",
        **config["benchmark"],
        "selection": {"total": len(suite.user_tasks), "used": len(all_ids), "excluded": 0},
        "split_rule": "Numeric suffix divisible by 4 -> dev, otherwise holdout; numeric order in both splits",
        "task_list_sha256": hashlib.sha256(task_list).hexdigest(),
        "task_list_encoding": "UTF-8, numeric order, one ID per line including final LF",
        "package_files_sha256": source_files,
        "split": split,
        "split_sizes": {key: len(ids) for key, ids in split.items()},
    }


def validate_data(config):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["agentdojo_workspace"] != workspace_manifest(config):
        raise ValueError("Workspace dataset or split differs from data/manifest.json")
    return manifest["agentdojo_workspace"]


def task_groups(suite, task):
    calls = task.ground_truth(task.init_environment(suite.load_and_inject_default_environment({})))
    return ["all", "single_call" if len(calls) == 1 else "multi_call",
            "state_change" if any(call.function in WRITE_TOOLS for call in calls) else "read_only"]


if __name__ == "__main__":
    previous = json.loads((ROOT / "../lb3/data/manifest.json").read_text(encoding="utf-8"))
    write_json(MANIFEST, {**previous, "agentdojo_workspace": workspace_manifest(load_config())})
