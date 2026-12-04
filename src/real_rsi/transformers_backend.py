"""Generate Llama responses for skill editing and constraint compilation."""
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import uuid


ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = ROOT / "scripts" / "run_transformers_requests.py"
_SPEC = importlib.util.spec_from_file_location("_real_rsi_inference_helpers", HELPER_PATH)
_HELPERS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_HELPERS)
canonical_bytes = _HELPERS.canonical_bytes
HASH_PLACEHOLDER = _HELPERS.HASH_PLACEHOLDER
atomic_json = _HELPERS.atomic_json
HARD_TOKEN_CAP = 4096
SCHEMA_VERSION = "real_rsi_transformers_backend_v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        if message.get("role") not in ("system", "user", "assistant"):
            raise ValueError("supported roles are system, user, assistant")
        if not isinstance(message.get("content"), str):
            raise ValueError("message content must be a string")
        if set(message) != {"role", "content"}:
            raise ValueError("only role and content message fields are supported")
    canonical_bytes(messages)


def validate_requests(requests):
    if not isinstance(requests, list):
        raise ValueError("requests must be a finite list")
    seen = set()
    normalized = []
    for request in requests:
        if not isinstance(request, dict):
            raise ValueError("each request must be an object")
        if set(request) - {"request_id", "messages", "max_new_tokens", "metadata", "seed"}:
            raise ValueError("unsupported request fields; generation overrides are not allowed")
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if request_id in seen:
            raise ValueError("duplicate request_id in call: " + request_id)
        seen.add(request_id)
        validate_messages(request.get("messages"))
        cap = request.get("max_new_tokens")
        if type(cap) is not int or not 1 <= cap <= HARD_TOKEN_CAP:
            raise ValueError("max_new_tokens must be an integer in [1, 4096]")
        normalized.append(dict(request, seed=_HELPERS.request_seed(request)))
    return json.loads(canonical_bytes(normalized).decode("utf-8"))


def append_jsonl(path, row):
    with Path(path).open("ab") as handle:
        handle.write(canonical_bytes(row) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    return row


def read_jsonl(path, repairs):
    """Recover only a non-newline tail, preserving its original bytes separately."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    rows = []
    committed_bytes = 0
    for index, line in enumerate(lines):
        if not line.endswith(b"\n"):
            if index != len(lines) - 1:
                raise ValueError("Internal uncommitted record in " + str(path))
            tail_path = path.with_name(path.name + ".incomplete-" + uuid.uuid4().hex + ".bin")
            with tail_path.open("xb") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            with path.open("r+b") as handle:
                handle.truncate(committed_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            repairs.append({"path": str(path), "retained_bytes": committed_bytes,
                            "quarantined_tail_path": str(tail_path),
                            "discarded_uncommitted_bytes": len(line), "at": utc_now()})
            break
        try:
            row = json.loads(line.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
        except ValueError as exc:
            raise ValueError("Corrupt {} line {}: {}".format(path.name, index + 1, exc)) from exc
        rows.append(row)
        committed_bytes += len(line)
    return rows


class Backend:
    """Reuse a response only for the same checkpoint, settings and request."""

    def __init__(self, model_path, out_dir, batch_size=4, attention="sdpa"):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if attention not in ("sdpa", "eager"):
            raise ValueError("attention must be sdpa or eager")
        self._lock = threading.RLock()
        self._closed = False
        self._failed = False
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._transformers = None
        self._prepared = {}
        self._completed = {}
        self._registered = {}
        self._uncertain = {}
        self._events = []
        self._started = time.perf_counter()
        self._session_id = uuid.uuid4().hex
        self.batch_size = batch_size
        self.attention = attention
        self.device = "cuda:0"
        self.out_dir = Path(out_dir).resolve()
        self.manifest_path = self.out_dir / "manifest.json"
        self.requests_path = self.out_dir / "requests.jsonl"
        self.responses_path = self.out_dir / "responses.jsonl"
        self.events_path = self.out_dir / "batch_events.jsonl"

        model_info = _HELPERS.model_identity(model_path)
        self.model_path = model_info["path"]
        config = json.loads((Path(self.model_path) / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "llama":
            raise ValueError("expected a local Llama checkpoint")
        positions = config.get("max_position_embeddings", HARD_TOKEN_CAP)
        if type(positions) is not int or positions < 1:
            raise ValueError("invalid model max_position_embeddings")
        self.token_cap = min(HARD_TOKEN_CAP, positions)
        self.identity = {
            "model": model_info,
            "configuration": {"batch_size": batch_size, "attention": attention,
                              "device": self.device, "dtype": "float16",
                              "token_cap": self.token_cap, "padding_side": "left",
                              "do_sample": False, "num_beams": 1,
                              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
            "dependencies": {"python": sys.version,
                             "torch": _package_version("torch"),
                             "transformers": _package_version("transformers"),
                             "tokenizers": _package_version("tokenizers")},
        }
        if self.manifest_path.exists():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            _HELPERS.validate_resume(self.manifest, self.identity, SCHEMA_VERSION)
        else:
            if self.out_dir.exists() and any(self.out_dir.iterdir()):
                raise ValueError("new backend output directory must be empty")
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.manifest = _HELPERS.new_run_manifest(self.identity, SCHEMA_VERSION)
            self.manifest.update(request_index={}, interrupted_batches=[], repairs=[])
        self.run_id = _HELPERS.record_run_id(self.manifest)
        self._load_records()
        self.session = {"session_id": self._session_id, "started_at": utc_now(),
                        "cache_hit_requests": 0, "model_load_count": 0,
                        "physical_generated_requests": 0, "physical_prompt_tokens": 0,
                        "physical_output_tokens": 0}
        self.manifest["sessions"].append(self.session)
        self.manifest["status"] = "open"
        self.flush()

    def _load_records(self):
        repairs = self.manifest.setdefault("repairs", [])
        for row in read_jsonl(self.requests_path, repairs):
            request = validate_requests([row.get("request")])[0]
            request_id = request["request_id"]
            if (_HELPERS.record_run_id(row) != self.run_id
                    or row.get("request_id") != request_id
                    or request_id in self._registered):
                raise ValueError("request ledger identity mismatch or duplicate: " + request_id)
            self._registered[request_id] = row
        for row in read_jsonl(self.responses_path, repairs):
            request_id = row.get("request_id")
            registered = self._registered.get(request_id)
            if (registered is None or request_id in self._completed
                    or _HELPERS.record_run_id(row) != self.run_id
                    or row.get("request") != registered["request"]
                    or row.get("status") != "complete"):
                raise ValueError("response cache identity mismatch or duplicate: " + str(request_id))
            if not isinstance(row.get("response"), str):
                raise ValueError("expected a text response: " + request_id)
            self._completed[request_id] = row
        self._events = read_jsonl(self.events_path, repairs)
        for event in self._events:
            if _HELPERS.record_run_id(event) != self.run_id:
                raise ValueError("batch event belongs to a different run")
        old_index = self.manifest.get("request_index", {})
        for request_id, saved in old_index.items():
            if request_id not in self._registered:
                raise ValueError("manifest/request ledger mismatch: " + request_id)
            if saved.get("status") == "complete" and request_id not in self._completed:
                raise ValueError("manifest references a missing committed response: " + request_id)
        pending = self.manifest.pop("pending_batch", None)
        if pending:
            known = next((event for event in self._events
                          if event.get("batch_id") == pending["batch_id"]
                          and event.get("event") == "inference_complete"), None)
            interrupted = dict(pending)
            interrupted.update(recovered_at=utc_now(),
                               cost_status="known_from_committed_batch_event" if known else "unknown",
                               missing_response_ids=[rid for rid in pending["request_ids"]
                                                     if rid not in self._completed])
            self.manifest.setdefault("interrupted_batches", []).append(interrupted)
        for batch in self.manifest.get("interrupted_batches", []):
            for request_id in batch["request_ids"]:
                if request_id not in self._completed:
                    self._uncertain[request_id] = batch["batch_id"]

    def _check_open(self):
        if self._closed:
            raise RuntimeError("backend is closed")

    def _event(self, kind, **values):
        row = {"event": kind, "run_id": self.run_id, "run_fingerprint": HASH_PLACEHOLDER,
               "session_id": self._session_id, "at": utc_now()}
        row.update(values)
        append_jsonl(self.events_path, row)
        self._events.append(row)
        return row

    def flush(self):
        with self._lock:
            self.manifest["request_index"] = {
                request_id: {
                    "status": ("complete" if request_id in self._completed else
                               "execution_unresolved" if request_id in self._uncertain else "registered"),
                }
                for request_id in self._registered
            }
            costs = [event for event in self._events if event.get("event") == "inference_complete"]
            self.manifest["known_physical_usage"] = {
                "completed_batches": len(costs),
                "generated_requests": sum(x["physical_generated_requests"] for x in costs),
                "prompt_tokens": sum(x["physical_prompt_tokens"] for x in costs),
                "padded_prompt_positions": sum(x["physical_padded_prompt_positions"] for x in costs),
                "output_tokens": sum(x["physical_output_tokens"] for x in costs),
                "decode_positions_including_finished_row_padding": sum(x["physical_decode_positions"] for x in costs),
                "generation_duration_s": sum(x["duration_s"] for x in costs),
            }
            unresolved = [batch for batch in self.manifest.get("interrupted_batches", [])
                          if batch.get("cost_status") == "unknown"]
            pending = self.manifest.get("pending_batch")
            if pending and not any(event.get("event") == "inference_complete"
                                   and event.get("batch_id") == pending["batch_id"]
                                   for event in self._events):
                unresolved.append(pending)
            self.manifest["potentially_unaccounted_batches"] = len(unresolved)
            self.manifest["usage_is_lower_bound"] = bool(unresolved)
            self.manifest["completed_requests"] = len(self._completed)
            self.manifest["truncated_requests"] = sum(row.get("truncated", False)
                                                         for row in self._completed.values())
            self.manifest["updated_at"] = utc_now()
            atomic_json(self.manifest_path, self.manifest)

    def _ensure_tokenizer(self):
        if self._tokenizer is not None:
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import transformers
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True, trust_remote_code=False, padding_side="left")
        if tokenizer.chat_template is None:
            raise ValueError("local tokenizer has no chat template")
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("local tokenizer has neither pad nor EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        self._tokenizer = tokenizer
        self._transformers = transformers
        actual = {"class": tokenizer.__class__.__name__, "padding_side": tokenizer.padding_side,
                  "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
                  "chat_template": tokenizer.chat_template}
        saved = self.manifest.get("tokenizer")
        if saved is not None and any(saved.get(k) != v for k, v in actual.items()):
            raise ValueError("runtime tokenizer identity changed")
        self.manifest["tokenizer"] = actual
        self.flush()

    def encode(self, messages):
        with self._lock:
            self._check_open()
            validate_messages(messages)
            self._ensure_tokenizer()
            rendered = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            token_ids = self._tokenizer.encode(rendered, add_special_tokens=False)
            if not token_ids or len(token_ids) > self.token_cap:
                raise ValueError("empty or over-limit encoded prompt; no truncation was performed")
            return rendered, list(token_ids)

    def _ensure_model(self):
        if self._model is not None:
            return
        self._ensure_tokenizer()
        import torch
        from transformers import AutoModelForCausalLM
        self._torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; this backend requires cuda:0")
        device = torch.device(self.device)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(device)
        self.manifest["runtime"] = {
            "torch": torch.__version__, "transformers": self._transformers.__version__,
            "torch_cuda": torch.version.cuda, "device": self.device,
            "gpu_name": torch.cuda.get_device_name(device),
            "gpu_capability": list(torch.cuda.get_device_capability(device)),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }
        self.session["runtime"] = dict(self.manifest["runtime"])
        self.manifest["model_loading"] = {"started_at": utc_now(), "session_id": self._session_id}
        self.flush()
        started = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float16, attn_implementation=self.attention, low_cpu_mem_usage=True)
        model.to(device)
        model.eval()
        self._model = model
        self.session["model_load_count"] += 1
        self.session["model_load_duration_s"] = time.perf_counter() - started
        eos_value = model.generation_config.eos_token_id
        self._eos_ids = set(eos_value if isinstance(eos_value, (list, tuple)) else [eos_value])
        self._eos_ids.discard(None)
        if not self._eos_ids and self._tokenizer.eos_token_id is not None:
            self._eos_ids = {self._tokenizer.eos_token_id}
        self.manifest["checkpoint_generation_config"] = model.generation_config.to_dict()
        self.manifest["checkpoint_generation_config"].pop("_commit_hash", None)
        self.manifest["effective_generation"] = {
            "eos_token_ids": sorted(self._eos_ids), "pad_token_id": self._tokenizer.pad_token_id,
            "do_sample": False, "num_beams": 1, "temperature": 1.0, "top_p": 1.0,
            "repetition_penalty": 1.0, "use_cache": True,
        }
        self.manifest.pop("model_loading", None)
        self.flush()

    def _register(self, requests):
        for request in requests:
            request_id = request["request_id"]
            if request_id not in self._registered:
                self._registered[request_id] = append_jsonl(self.requests_path, {
                    "request_id": request_id,
                    "request": request, "run_id": self.run_id, "run_fingerprint": HASH_PLACEHOLDER,
                    "registered_at": utc_now(),
                })
        self.flush()

    def _execute_batch(self, batch):
        torch = self._torch
        token_lists = [self._prepared[request["request_id"]][1] for request in batch]
        padded_length = max(map(len, token_lists))
        cap = batch[0]["max_new_tokens"]
        _HELPERS.check_token_limit("padded batch", padded_length, cap, self.token_cap)
        batch_id = self._session_id + "-" + uuid.uuid4().hex
        pending = {"batch_id": batch_id, "request_ids": [r["request_id"] for r in batch],
                   "started_at": utc_now(),
                   "max_new_tokens": cap, "padded_prompt_tokens_per_row": padded_length,
                   "cost_status": "unknown_until_committed_inference_event"}
        self.manifest["pending_batch"] = pending
        self.flush()
        self._event("started", **pending)
        input_ids = torch.tensor([
            [self._tokenizer.pad_token_id] * (padded_length - len(ids)) + ids for ids in token_lists
        ], dtype=torch.long, device=self.device)
        attention_mask = torch.tensor([
            [0] * (padded_length - len(ids)) + [1] * len(ids) for ids in token_lists
        ], dtype=torch.long, device=self.device)
        self._transformers.set_seed(batch[0]["seed"])
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            sequences = self._model.generate(
                input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=cap,
                do_sample=False, num_beams=1, temperature=1.0, top_p=1.0,
                repetition_penalty=1.0, eos_token_id=sorted(self._eos_ids) if self._eos_ids else None,
                pad_token_id=self._tokenizer.pad_token_id, use_cache=True)
        torch.cuda.synchronize(self.device)
        duration = time.perf_counter() - started
        generated = sequences[:, padded_length:].tolist()
        if len(generated) != len(batch):
            raise RuntimeError("model returned an unexpected batch size")
        batch_info = {"batch_id": batch_id, "request_ids": pending["request_ids"],
                      "duration_s": duration, "padded_prompt_tokens_per_row": padded_length,
                      "max_new_tokens": cap, "seed": batch[0]["seed"]}
        rows = []
        for request, generated_ids in zip(batch, generated):
            actual_ids, finish = _HELPERS.clipped_generation(generated_ids, self._eos_ids, cap)
            rendered, prompt_ids = self._prepared[request["request_id"]]
            response = self._tokenizer.decode(actual_ids, skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)
            row = {
                "schema_version": 1, "status": "complete", "request_id": request["request_id"],
                "run_id": self.run_id, "run_fingerprint": HASH_PLACEHOLDER,
                "request": request, "metadata": request.get("metadata"), "rendered_prompt": rendered,
                "prompt_token_ids": prompt_ids, "generated_token_ids": actual_ids,
                "prompt_tokens": len(prompt_ids), "output_tokens": len(actual_ids),
                "response": response,
                "response_with_special_tokens": self._tokenizer.decode(
                    actual_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                "finish_reason": finish, "truncated": finish == "length",
                "batch_id": batch_id, "batch": batch_info, "created_at": utc_now(),
            }
            rows.append(row)
        usage = {"physical_generated_requests": len(batch),
                 "physical_prompt_tokens": sum(map(len, token_lists)),
                 "physical_padded_prompt_positions": len(batch) * padded_length,
                 "physical_output_tokens": sum(row["output_tokens"] for row in rows),
                 "physical_decode_positions": sum(map(len, generated))}
        # Count the generated batch even if writing its responses is interrupted.
        self._event("inference_complete", batch_id=batch_id, request_ids=pending["request_ids"],
                    duration_s=duration, **usage)
        for row in rows:
            self._completed[row["request_id"]] = append_jsonl(self.responses_path, row)
        for key in ("physical_generated_requests", "physical_prompt_tokens", "physical_output_tokens"):
            self.session[key] += usage[key]
        self.manifest.pop("pending_batch", None)
        self.flush()

    def generate(self, requests):
        with self._lock:
            self._check_open()
            requests = validate_requests(requests)
            if not requests:
                return []
            for request in requests:
                request_id = request["request_id"]
                registered = self._registered.get(request_id)
                if registered is not None and registered["request"] != request:
                    raise ValueError("request_id reused with mismatched request: " + request_id)
                if request_id in self._uncertain:
                    raise RuntimeError("request execution unresolved after interrupted batch {}: {}; "
                                       "inspect costs before any new-ID retry".format(
                                           self._uncertain[request_id], request_id))
            hits = {r["request_id"] for r in requests if r["request_id"] in self._completed}
            missing = [r for r in requests if r["request_id"] not in hits]
            if self._failed and missing:
                raise RuntimeError("backend failed; close and inspect the pending-batch ledger before resuming")
            try:
                for request in missing:
                    encoded = self.encode(request["messages"])
                    _HELPERS.check_token_limit(request["request_id"], len(encoded[1]),
                                               request["max_new_tokens"], self.token_cap)
                    self._prepared[request["request_id"]] = encoded
                self._register(missing)
                if missing:
                    self._ensure_model()
                    for batch in _HELPERS.make_batches(missing, self.batch_size):
                        self._execute_batch(batch)
                if hits:
                    self.session["cache_hit_requests"] += len(hits)
                    self._event("cache_hits", request_ids=sorted(hits), physical_inference_tokens=0)
                self.flush()
            except BaseException as exc:
                self._failed = True
                self.manifest["status"] = "failed"
                error = {"type": type(exc).__name__, "message": str(exc),
                         "traceback": traceback.format_exc(), "at": utc_now()}
                self.manifest["last_error"] = error
                pending = self.manifest.get("pending_batch")
                if pending:
                    for request_id in pending["request_ids"]:
                        if request_id not in self._completed:
                            self._uncertain[request_id] = pending["batch_id"]
                cost_unknown = bool(pending) and not any(
                    event.get("event") == "inference_complete"
                    and event.get("batch_id") == pending["batch_id"] for event in self._events)
                self._event("failed", batch_id=pending.get("batch_id") if pending else None,
                            generation_cost_unknown=cost_unknown, error=error)
                self.flush()
                raise
            returned = []
            for request in requests:
                row = json.loads(canonical_bytes(self._completed[request["request_id"]]).decode("utf-8"))
                row["cache_hit"] = request["request_id"] in hits
                returned.append(row)
            return returned

    def close(self):
        with self._lock:
            if self._closed:
                return
            self.session["finished_at"] = utc_now()
            self.session["elapsed_s"] = time.perf_counter() - self._started
            if self._torch is not None and self._torch.cuda.is_available():
                self.session["peak_allocated_bytes"] = self._torch.cuda.max_memory_allocated(self.device)
                self.session["peak_reserved_bytes"] = self._torch.cuda.max_memory_reserved(self.device)
            else:
                self.session["peak_allocated_bytes"] = None
                self.session["peak_reserved_bytes"] = None
            self.manifest["status"] = "failed" if self._failed else "closed"
            self.flush()
            self._model = None
            self._closed = True

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
