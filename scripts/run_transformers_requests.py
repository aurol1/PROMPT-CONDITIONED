"""Run batched greedy decoding with a local Transformers checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment_settings import HASH_PLACEHOLDER, SEED_PLACEHOLDER, experiment_seed

SCHEMA_VERSION = 1
HARD_TOKEN_CAP = 4096


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def request_seed(request):
    return experiment_seed("generation", request.get("seed", SEED_PLACEHOLDER))


def new_run_manifest(identity, schema=SCHEMA_VERSION):
    return {"schema_version": schema, "run_id": str(uuid.uuid4()), "fingerprint": HASH_PLACEHOLDER,
            "identity": identity, "created_at": utc_now(), "sessions": []}


def record_run_id(record):
    value = record.get("run_id", record.get("run_fingerprint", record.get("fingerprint")))
    if not isinstance(value, str) or not value.strip() or value == HASH_PLACEHOLDER:
        raise ValueError("missing run identifier")
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_requests(path):
    requests = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("request must be an object")
                request_id = request.get("request_id")
                if not isinstance(request_id, str) or not request_id.strip():
                    raise ValueError("request_id must be a nonempty string")
                if request_id in seen:
                    raise ValueError("duplicate request_id: " + request_id)
                messages = request.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a nonempty list")
                for message in messages:
                    if not isinstance(message, dict):
                        raise ValueError("each message must be an object")
                    if message.get("role") not in ("system", "user", "assistant"):
                        raise ValueError("supported roles are system, user, assistant")
                    if not isinstance(message.get("content"), str):
                        raise ValueError("message content must be a string")
                cap = request.get("max_new_tokens")
                if type(cap) is not int or not 1 <= cap <= HARD_TOKEN_CAP:
                    raise ValueError("max_new_tokens must be an integer in [1, 4096]")
                request_seed(request)
                canonical_bytes(request)  # Reject nonfinite metadata too.
                seen.add(request_id)
                requests.append(request)
            except (ValueError, TypeError) as exc:
                raise ValueError("input line {}: {}".format(line_number, exc)) from exc
    if not requests:
        raise ValueError("input contains no requests")
    return requests


def check_token_limit(request_id, prompt_tokens, max_new_tokens, cap):
    if prompt_tokens < 1 or prompt_tokens + max_new_tokens > cap:
        raise ValueError("{}: {} prompt + {} requested output tokens exceeds {} "
                         "or prompt is empty; no truncation was performed".format(
                             request_id, prompt_tokens, max_new_tokens, cap))


def make_batches(requests, batch_size):
    """Contiguous groups preserve file order and share output cap and seed."""
    batches = []
    current = []
    key = None
    for request in requests:
        new_key = (request["max_new_tokens"], request_seed(request))
        if current and (new_key != key or len(current) >= batch_size):
            batches.append(current)
            current = []
        current.append(request)
        key = new_key
    if current:
        batches.append(current)
    return batches


def model_identity(model_path):
    model_path = Path(model_path).resolve(strict=True)
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise ValueError("--model must be a local model directory with config.json")
    assets = []
    suffixes = (".json", ".safetensors", ".bin", ".model", ".tiktoken", ".txt")
    for path in sorted(model_path.iterdir()):
        if path.name.endswith(suffixes) and path.is_file():
            stat = path.stat()
            assets.append({"file": path.name, "size_bytes": stat.st_size,
                           "mtime_ns": stat.st_mtime_ns, "sha256": HASH_PLACEHOLDER})
    if not any(item["file"].endswith((".safetensors", ".bin")) for item in assets):
        raise ValueError("no model weight files found in --model directory")
    return {"path": str(model_path), "files": assets,
            "weight_verification": "path_size_mtime_only"}


def validate_resume(manifest, identity, schema=SCHEMA_VERSION):
    if manifest.get("schema_version") != schema:
        raise ValueError("resume refused: manifest schema mismatch")
    recorded = manifest["identity"]
    record_run_id(manifest)
    for key, expected in identity.items():
        value = recorded.get(key)
        if key in ("model", "tokenizer") and isinstance(value, dict):
            value = {field: value.get(field) for field in expected}
        if value != expected:
            raise ValueError("resume refused: {} changed".format(key))


def load_responses(path, requests, run_id):
    """A trailing line without a newline is an uncommitted response."""
    path = Path(path)
    if not path.exists():
        return {}, None
    requested = {r["request_id"]: r for r in requests}
    completed = {}
    valid_bytes = 0
    repair = None
    with path.open("rb") as handle:
        lines = handle.readlines()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            if number == len(lines) and not line.endswith(b"\n"):
                repair = {"discarded_incomplete_tail_bytes": len(line),
                          "retained_bytes": valid_bytes}
                break
            raise ValueError("response file corruption at line {}".format(number)) from exc
        request_id = row.get("request_id")
        if request_id not in requested or request_id in completed:
            raise ValueError("response file has unknown or duplicate request_id")
        if (record_run_id(row) != run_id or
                row.get("request") != requested[request_id] or
                row.get("status") != "complete"):
            raise ValueError("response identity or status mismatch: " + request_id)
        if not isinstance(row.get("response"), str):
            raise ValueError("expected a text response: " + request_id)
        if not line.endswith(b"\n"):
            repair = {"discarded_incomplete_tail_bytes": len(line),
                      "retained_bytes": valid_bytes}
            break
        completed[request_id] = row
        valid_bytes += len(line)
    return completed, repair


def clipped_generation(token_ids, eos_ids, max_new_tokens):
    for index, token_id in enumerate(token_ids):
        if token_id in eos_ids:
            return token_ids[:index + 1], "eos"
    if len(token_ids) == max_new_tokens:
        return token_ids, "length"
    return token_ids, "unknown"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest", help="default: OUTPUT.manifest.json")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-sequence-tokens", type=int, default=HARD_TOKEN_CAP)
    return parser


def run(args):
    started = time.perf_counter()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if not 1 <= args.max_sequence_tokens <= HARD_TOKEN_CAP:
        raise ValueError("--max-sequence-tokens must be in [1, 4096]")
    if not args.device.startswith("cuda:"):
        raise ValueError("this runner requires an explicit CUDA device, e.g. cuda:0")
    input_path = Path(args.input).resolve(strict=True)
    output_path = Path(args.output).resolve()
    manifest_path = Path(args.manifest or (str(output_path) + ".manifest.json")).resolve()
    if len({input_path, output_path, manifest_path}) != 3:
        raise ValueError("input, output and manifest paths must be distinct")
    requests = load_requests(input_path)
    if output_path.exists() and output_path.stat().st_size and not manifest_path.exists():
        raise ValueError("existing response file has no identity manifest; refusing to append")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model_info = model_identity(args.model)
    config = AutoConfig.from_pretrained(model_info["path"], local_files_only=True,
                                        trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_info["path"], local_files_only=True,
                                              trust_remote_code=False, padding_side="left")
    if tokenizer.chat_template is None:
        raise ValueError("model tokenizer has no chat template")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer requires a pad token or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    cap = min(args.max_sequence_tokens,
              getattr(config, "max_position_embeddings", args.max_sequence_tokens))
    prepared = {}
    for request in requests:
        rendered = tokenizer.apply_chat_template(request["messages"], tokenize=False,
                                                   add_generation_prompt=True)
        token_ids = tokenizer.encode(rendered, add_special_tokens=False)
        check_token_limit(request["request_id"], len(token_ids), request["max_new_tokens"], cap)
        prepared[request["request_id"]] = (rendered, token_ids)
    tokenizer_info = {"class": tokenizer.__class__.__name__, "padding_side": tokenizer.padding_side,
                      "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
                      "chat_template": tokenizer.chat_template}
    identity = {"input_sha256": HASH_PLACEHOLDER,
                "input_requests": [dict(r, seed=request_seed(r)) for r in requests], "model": model_info,
                "tokenizer": tokenizer_info,
                "config": {"batch_size": args.batch_size, "attention": args.attention,
                           "device": args.device, "dtype": "float16", "token_cap": cap,
                           "do_sample": False, "num_beams": 1,
                           "torch": torch.__version__, "transformers": transformers.__version__,
                           "torch_cuda": torch.version.cuda,
                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                           "gpu_name": torch.cuda.get_device_name(device),
                           "gpu_capability": list(torch.cuda.get_device_capability(device)),
                           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_resume(manifest, identity)
    else:
        manifest = new_run_manifest(identity)
    run_id = record_run_id(manifest)
    completed, repair = load_responses(output_path, requests, run_id)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if repair:
        with output_path.open("r+b") as handle:
            handle.truncate(repair["retained_bytes"])
        manifest.setdefault("repairs", []).append(dict(repair, at=utc_now()))
    if len(completed) == len(requests) and manifest.get("status") == "complete":
        print("All {} requests already complete; verified resume identity.".format(len(completed)), flush=True)
        return
    session = {"started_at": utc_now(), "already_complete": len(completed),
               "physical_generated_requests": 0, "physical_prompt_tokens": 0,
               "physical_output_tokens": 0, "batches": []}
    manifest["sessions"].append(session)
    if manifest.get("pending_batch"):
        manifest.setdefault("interrupted_batches", []).append(manifest.pop("pending_batch"))
    manifest.update(status="running", total_requests=len(requests), completed_requests=len(completed))
    atomic_json(manifest_path, manifest)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        print("Loading {} in FP16 on {}...".format(model_info["path"], device), flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_info["path"], local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.float16, attn_implementation=args.attention,
            low_cpu_mem_usage=True)
        model.to(device)
        model.eval()
        eos_value = model.generation_config.eos_token_id
        eos_ids = set(eos_value if isinstance(eos_value, (list, tuple)) else [eos_value])
        eos_ids.discard(None)
        if not eos_ids and tokenizer.eos_token_id is not None:
            eos_ids = {tokenizer.eos_token_id}
        manifest["checkpoint_generation_config"] = model.generation_config.to_dict()
        manifest["checkpoint_generation_config"].pop("_commit_hash", None)
        manifest["effective_generation"] = {"eos_token_ids": sorted(eos_ids),
                                             "pad_token_id": tokenizer.pad_token_id,
                                             "do_sample": False, "num_beams": 1,
                                             "temperature": 1.0, "top_p": 1.0,
                                             "repetition_penalty": 1.0}
        for batch_index, batch in enumerate(make_batches(requests, args.batch_size)):
            if all(request["request_id"] in completed for request in batch):
                continue
            token_lists = [prepared[r["request_id"]][1] for r in batch]
            padded_length = max(map(len, token_lists))
            batch_cap = batch[0]["max_new_tokens"]
            if padded_length + batch_cap > cap:
                raise ValueError("padded batch exceeds sequence cap")
            input_ids = torch.tensor([[tokenizer.pad_token_id] * (padded_length - len(ids)) + ids
                                      for ids in token_lists], dtype=torch.long, device=device)
            attention_mask = torch.tensor([[0] * (padded_length - len(ids)) + [1] * len(ids)
                                           for ids in token_lists], dtype=torch.long, device=device)
            seed = request_seed(batch[0])
            transformers.set_seed(seed)
            manifest["pending_batch"] = {"batch_index": batch_index,
                                         "request_ids": [r["request_id"] for r in batch],
                                         "started_at": utc_now(),
                                         "completion_and_cost_unknown_if_interrupted": True}
            atomic_json(manifest_path, manifest)
            torch.cuda.synchronize(device)
            batch_started = time.perf_counter()
            with torch.inference_mode():
                sequences = model.generate(
                    input_ids=input_ids, attention_mask=attention_mask,
                    max_new_tokens=batch_cap, do_sample=False, num_beams=1,
                    temperature=1.0, top_p=1.0, repetition_penalty=1.0,
                    eos_token_id=sorted(eos_ids) if eos_ids else None,
                    pad_token_id=tokenizer.pad_token_id, use_cache=True)
            torch.cuda.synchronize(device)
            duration = time.perf_counter() - batch_started
            generated = sequences[:, padded_length:].tolist()
            batch_info = {"batch_index": batch_index, "request_ids": [r["request_id"] for r in batch],
                          "duration_s": duration, "padded_prompt_tokens_per_row": padded_length,
                          "max_new_tokens": batch_cap, "seed": seed}
            rows = []
            physical_output = 0
            for request, generated_ids in zip(batch, generated):
                request_id = request["request_id"]
                actual_ids, finish_reason = clipped_generation(generated_ids, eos_ids, batch_cap)
                physical_output += len(actual_ids)
                if request_id in completed:
                    continue
                rendered, prompt_ids = prepared[request_id]
                row = {"schema_version": SCHEMA_VERSION, "status": "complete",
                       "request_id": request_id,
                       "run_id": run_id, "run_fingerprint": HASH_PLACEHOLDER, "request": request,
                       "metadata": request.get("metadata"), "rendered_prompt": rendered,
                       "prompt_token_ids": prompt_ids, "generated_token_ids": actual_ids,
                       "prompt_tokens": len(prompt_ids), "output_tokens": len(actual_ids),
                       "response": tokenizer.decode(actual_ids, skip_special_tokens=True,
                                                    clean_up_tokenization_spaces=False),
                       "response_with_special_tokens": tokenizer.decode(actual_ids, skip_special_tokens=False,
                                                                        clean_up_tokenization_spaces=False),
                       "finish_reason": finish_reason, "truncated": finish_reason == "length",
                       "batch": batch_info, "created_at": utc_now()}
                rows.append(row)
            # Accounting counts the complete recomputed batch, including resume overlap.
            session["physical_generated_requests"] += len(batch)
            session["physical_prompt_tokens"] += sum(map(len, token_lists))
            session["physical_output_tokens"] += physical_output
            session["batches"].append(batch_info)
            with output_path.open("a", encoding="utf-8", newline="\n") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    completed[row["request_id"]] = row
            manifest["completed_requests"] = len(completed)
            manifest.pop("pending_batch", None)
            atomic_json(manifest_path, manifest)
            print("{}/{} requests; batch {} {:.2f}s".format(
                len(completed), len(requests), batch_index, duration), flush=True)
        manifest["status"] = "complete"
        manifest["logical_prompt_tokens"] = sum(row["prompt_tokens"] for row in completed.values())
        manifest["logical_output_tokens"] = sum(row["output_tokens"] for row in completed.values())
        manifest["truncated_requests"] = sum(row["truncated"] for row in completed.values())
        manifest.pop("last_error", None)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["last_error"] = {"type": type(exc).__name__, "message": str(exc),
                                  "traceback": traceback.format_exc(), "at": utc_now()}
        raise
    finally:
        session["finished_at"] = utc_now()
        session["elapsed_s"] = time.perf_counter() - started
        session["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        session["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        session["gpu_total_memory_bytes"] = torch.cuda.get_device_properties(device).total_memory
        manifest["completed_requests"] = len(completed)
        manifest["updated_at"] = utc_now()
        manifest["total_session_elapsed_s"] = sum(s.get("elapsed_s", 0) for s in manifest["sessions"])
        atomic_json(manifest_path, manifest)


if __name__ == "__main__":
    try:
        run(build_parser().parse_args())
    except Exception as exc:
        print("{}: {}".format(type(exc).__name__, exc), file=sys.stderr, flush=True)
        sys.exit(1)
