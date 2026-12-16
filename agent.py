import json
from time import perf_counter

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import (
    ChatAssistantMessage, ChatSystemMessage, ChatToolResultMessage, ChatUserMessage,
    text_content_block_from_string as text,
)
from jsonschema import ValidationError, validate

from client import ModelError


STOP_ANSWERS = {
    "max_calls": "I reached the model call limit before completing the request.",
    "max_tools": "I reached the tool call limit before completing the request.",
    "context_limit": "The workspace results exceeded my context budget. I could not finish.",
    "plan_invalid": "I could not produce a valid plan for this request.",
    "api_error": "The model service returned an error. I could not finish.",
    "response_invalid": "I could not produce a usable answer for this request.",
    "output_limit": "The model reached its response length limit before completing the request.",
}


def openai_tool(function):
    return {"type": "function", "function": {
        "name": function.name,
        "description": function.description,
        "parameters": function.parameters.model_json_schema(),
    }}


def plan_schema(names, max_steps):
    return {
        "type": "object", "required": ["steps"], "additionalProperties": False,
        "properties": {"steps": {
            "type": "array", "minItems": 1, "maxItems": max_steps,
            "items": {
                "type": "object", "required": ["tool", "purpose"], "additionalProperties": False,
                "properties": {
                    "tool": {"type": "string", "enum": list(names)},
                    "purpose": {"type": "string", "minLength": 1},
                },
            },
        }},
    }


class Episode:
    def __init__(self, client, limits, prompts, query, runtime, env, messages):
        self.client = client
        self.limits = limits
        self.prompts = prompts
        self.runtime = runtime
        self.env = env
        self.tools = {name: openai_tool(function) for name, function in runtime.functions.items()}
        self.chat = [{"role": "system", "content": prompts["system"]}, {"role": "user", "content": query}]
        self.log = [*messages, ChatSystemMessage(role="system", content=[text(prompts["system"])]),
                    ChatUserMessage(role="user", content=[text(query)])]
        self.events = []
        self.model_calls = 0
        self.tool_calls = 0
        self.plan = None

    def complete(self, phase, chat, **parameters):
        if self.model_calls >= self.limits["model_calls"]:
            raise ModelError("max_calls", "No model calls remain")
        event = {"kind": "model", "phase": phase, "message_count": len(chat), "submitted": False,
                 "request": {"messages": list(chat), **parameters}}
        self.events.append(event)
        try:
            return self.client.complete(event)
        except ModelError as exc:
            event.update(error=str(exc), error_reason=exc.reason)
            raise
        finally:
            self.model_calls += int(event["submitted"])

    def execute(self, raw_call, allowed=None, reject_reason=None):
        if self.tool_calls >= self.limits["tool_calls"]:
            raise ModelError("max_tools", "No tool calls remain")
        self.tool_calls += 1
        name = raw_call.get("function", {}).get("name", "")
        call_id = raw_call.get("id") or f"call_{self.tool_calls}"
        raw_args = raw_call.get("function", {}).get("arguments", "")
        started = perf_counter()
        args = None
        error = reject_reason
        invoked = False
        if error is None and allowed is not None and name != allowed:
            error = f"The fixed plan requires {allowed}. Rejected {name}."
        if error is None:
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except (TypeError, ValueError) as exc:
                error = f"Invalid tool arguments: {exc}"
            if error is None:
                invoked = True
                call = FunctionCall(function=name, args=args, id=call_id)
                result, error = self.runtime.run_function(self.env, name, args)
                output = tool_result_to_str(result) if error is None else str(error)
                self.log.extend([
                    ChatAssistantMessage(role="assistant", content=None, tool_calls=[call]),
                    ChatToolResultMessage(role="tool", content=[text(output)], tool_call_id=call_id,
                                          tool_call=call, error=error),
                ])
        if not invoked:
            output = str(error)
        self.events.append({"kind": "tool", "index": self.tool_calls, "name": name, "id": call_id,
                            "arguments": args, "raw_arguments": raw_args, "allowed": allowed,
                            "submitted_to_runtime": invoked, "result": output, "error": error,
                            "elapsed_s": perf_counter() - started})
        return {"role": "tool", "tool_call_id": call_id, "content": output}

    @staticmethod
    def answer(message, finish):
        if finish == "length":
            raise ModelError("output_limit", "The model response reached max_tokens")
        content = message.get("content")
        if message.get("tool_calls") or not isinstance(content, str) or not content.strip():
            raise ModelError("response_invalid", "Expected a non-empty assistant text response")
        return content.strip()

    def react(self):
        while True:
            message, finish = self.complete("react", self.chat, tools=list(self.tools.values()), tool_choice="auto")
            calls = message.get("tool_calls") or []
            if not calls or finish == "length":
                return self.answer(message, finish)
            self.chat.append(message)
            for call in calls:
                self.chat.append(self.execute(call))
                if self.tool_calls == self.limits["tool_calls"]:
                    raise ModelError("max_tools", "Tool call limit reached")

    def plan_then_execute(self):
        schema = plan_schema(self.tools, self.limits["plan_steps"])
        instructions = self.prompts["plan"] + "\n\nAvailable tool schemas:\n" + json.dumps(list(self.tools.values()))
        planning_chat = [{"role": "system", "content": self.prompts["system"] + "\n\n" + instructions}, self.chat[1]]
        message, finish = self.complete("plan", planning_chat, response_format={
            "type": "json_schema", "json_schema": {"name": "workspace_plan", "strict": True, "schema": schema},
        })
        try:
            plan = json.loads(self.answer(message, finish))
            validate(plan, schema)
            if any(not step["purpose"].strip() for step in plan["steps"]):
                raise ValueError("Step purposes must contain text")
        except (ValueError, ModelError, ValidationError) as exc:
            raise ModelError("plan_invalid", str(exc)) from exc
        self.plan = plan["steps"]
        self.chat.append({"role": "assistant", "content": "Fixed plan: " + json.dumps(self.plan)})

        for index, step in enumerate(self.plan, 1):
            name, purpose = step["tool"], step["purpose"]
            instruction = self.prompts["step"].format(tool=name, index=index, total=len(self.plan), purpose=purpose)
            self.chat.append({"role": "user", "content": instruction})
            message, finish = self.complete(f"step_{index}", self.chat, tools=[self.tools[name]], tool_choice="auto")
            calls = message.get("tool_calls") or []
            if calls and finish != "length":
                call = calls[0]
                self.chat.append({**message, "tool_calls": [call]})
                self.chat.append(self.execute(call, allowed=name))
                for extra in calls[1:]:
                    self.execute(extra, allowed=name, reject_reason="A fixed plan step permits only one tool call")
                if self.tool_calls == self.limits["tool_calls"]:
                    raise ModelError("max_tools", "Tool call limit reached")
            else:
                error = "The step response exceeded max_tokens" if finish == "length" else "Expected a tool call"
                content = message.get("content") if finish != "length" else None
                self.events.append({"kind": "step_error", "phase": f"step_{index}", "error": error, "text": content})
                self.chat.append({"role": "assistant", "content": content or "Step failed: " + error})

        self.chat.append({"role": "user", "content": self.prompts["final"]})
        return self.answer(*self.complete("final", self.chat))


class WorkspaceAgent(BasePipelineElement):
    def __init__(self, client, config, prompts, mode):
        self.name = f"local-{config['llm']['model']}-{mode}"
        self.client = client
        self.limits = config["limits"]
        self.prompts = prompts
        self.mode = mode
        self.trace = None

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        started = perf_counter()
        if env is None:
            env = EmptyEnv()
        episode = Episode(self.client, self.limits, self.prompts, query, runtime, env, messages)
        reason = "completed"
        detail = None
        try:
            if self.mode == "react":
                answer = episode.react()
            else:
                answer = episode.plan_then_execute()
        except ModelError as exc:
            reason, detail = exc.reason, str(exc)
            answer = STOP_ANSWERS[reason]
        episode.log.append(ChatAssistantMessage(role="assistant", content=[text(answer)], tool_calls=None))
        self.trace = {"mode": self.mode, "query": query, "plan": episode.plan, "events": episode.events,
                      "answer": answer, "stop_reason": reason, "stop_detail": detail,
                      "model_calls": episode.model_calls, "tool_calls": episode.tool_calls,
                      "elapsed_s": perf_counter() - started}
        return query, runtime, env, episode.log, extra_args if extra_args is not None else {}
