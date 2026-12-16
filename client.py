import os
from time import perf_counter

import httpx


class ModelError(Exception):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


class LlamaClient:
    """One generation request per call. Native endpoints count its exact input."""

    def __init__(self, config, seed):
        self.config = config
        self.base_url = config["base_url"].rstrip("/")
        self.root = self.base_url.removesuffix("/v1")
        key = os.getenv("OPENAI_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = httpx.Client(timeout=config["timeout_s"], headers=headers, trust_env=False)
        self.defaults = {"model": config["model"], "seed": seed, **config["generation"]}

    def request(self, method, url, payload=None):
        try:
            response = self.http.request(method, url, json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text
            reason = "context_limit" if "exceed_context_size" in detail else "api_error"
            raise ModelError(reason, detail) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise ModelError("api_error", str(exc)) from exc

    def validate_server(self):
        props = self.request("GET", self.root + "/props")
        context = props["default_generation_settings"]["n_ctx"]
        if context != self.config["context"] or props["model_alias"] != self.config["model"]:
            raise ValueError(f"Unexpected server properties: context={context}, model={props['model_alias']}")
        return {key: props[key] for key in ("build_info", "model_alias", "model_ftype", "model_path", "total_slots")} | {"context": context}

    def complete(self, event):
        payload = self.defaults | event["request"]
        event["request"] = payload
        started = perf_counter()
        try:
            formatted = self.request("POST", self.root + "/apply-template", payload)
            tokenized = self.request("POST", self.root + "/tokenize", {
                "content": formatted["prompt"], "add_special": True, "parse_special": True,
            })
            count = len(tokenized["tokens"])
            event["input_tokens_preflight"] = count
            if count + payload["max_tokens"] > self.config["context"]:
                raise ModelError("context_limit", f"{count} input + {payload['max_tokens']} reserved output tokens exceed {self.config['context']}")

            event["submitted"] = True
            response = self.request("POST", self.base_url + "/chat/completions", payload)
            event["response"] = response
            event["input_tokens"] = response.get("usage", {}).get("prompt_tokens")
            event["output_tokens"] = response.get("usage", {}).get("completion_tokens")
            if response.get("system_fingerprint") != self.config["fingerprint"]:
                raise ModelError("api_error", f"Unexpected server fingerprint: {response.get('system_fingerprint')}")
            try:
                return response["choices"][0]["message"], response["choices"][0]["finish_reason"]
            except (KeyError, IndexError, TypeError) as exc:
                raise ModelError("response_invalid", "Chat response is missing a message or finish reason") from exc
        finally:
            event["elapsed_s"] = perf_counter() - started
