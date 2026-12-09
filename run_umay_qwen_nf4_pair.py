#!/usr/bin/env python3
"""Run one offline, frozen Qwen 4B NF4 base/LoRA comparison; never train."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from generate_umay_chat_predictions import (
    QWEN_4B_MODEL, QWEN_4B_REVISION, tree_sha256, validate_qwen_adapter_metadata,
)
from umay_chat_eval import load_jsonl

ROOT = Path(__file__).resolve().parent
MODE = "qwen_nf4_double_quant_bfloat16_cuda0_sdpa"
MAX_NEW_TOKENS = 32
OFFLINE = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_sha(value):
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("expected a lowercase 64-character SHA-256")
    return value


def fixture_info(cases):
    by_id = {}
    versions = set()
    for row in cases:
        case_id = row.get("case_id")
        category = row.get("category", "")
        if not isinstance(case_id, str) or not case_id or case_id in by_id:
            raise ValueError("fixture requires unique, nonempty case IDs")
        if not isinstance(category, str) or category.partition("_")[0] not in {"tr", "en"}:
            raise ValueError("fixture case categories must start with tr_ or en_")
        by_id[case_id] = category
        versions.add(row.get("benchmark_version"))
    if set(value.partition("_")[0] for value in by_id.values()) != {"tr", "en"}:
        raise ValueError("fixture must have both Turkish and English cases")
    if len(versions) != 1 or None in versions or "" in versions:
        raise ValueError("fixture must declare one benchmark_version")
    return by_id, versions.pop()


def preflight(args):
    fixture, adapter, output = (path.resolve() for path in (args.cases, args.adapter, args.output_dir))
    if output.exists() or output.is_symlink():
        raise ValueError("output directory must be new; previous or partial runs are never resumed")
    if output.is_relative_to(ROOT):
        raise ValueError("use an output directory outside the research checkout")
    if not output.parent.is_dir():
        raise ValueError("output directory's parent must already exist")
    for name in ("generate_umay_chat_predictions.py", "umay_chat_eval.py"):
        if not (ROOT / name).is_file():
            raise ValueError(f"required companion script is missing: {name}")
    if not fixture.is_file() or digest(fixture) != args.cases_sha256:
        raise ValueError("frozen fixture is missing or its SHA-256 does not match")
    cases, fixture_version = fixture_info(load_jsonl(fixture))
    if not adapter.is_dir() or not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("a local adapter directory with adapter_model.safetensors is required")
    if any(item.is_symlink() for item in adapter.rglob("*")) or (adapter / "adapter_model.bin").exists():
        raise ValueError("adapter must be a self-contained SafeTensors directory without links or a pickle fallback")
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    validate_qwen_adapter_metadata(config)
    if config.get("peft_type") != "LORA":
        raise ValueError("adapter must declare PEFT type LORA")
    adapter_hash = tree_sha256(adapter)
    if args.adapter_sha256 and args.adapter_sha256 != adapter_hash:
        raise ValueError("adapter SHA-256 does not match")
    if not args.plan and not args.adapter_sha256:
        raise ValueError("provide the approved --adapter-sha256 for execution (find it with --plan)")
    return fixture, adapter, output, cases, fixture_version, adapter_hash


def arm_commands(fixture, adapter, output):
    common = [
        sys.executable, str(ROOT / "generate_umay_chat_predictions.py"),
        "--model", QWEN_4B_MODEL, "--revision", QWEN_4B_REVISION,
        "--qwen-nf4", "--disable-thinking", "--max-new-tokens", str(MAX_NEW_TOKENS),
        "--cases", str(fixture),
    ]
    result = {}
    for arm in ("base", "adapted"):
        predictions, scores = output / f"{arm}.jsonl", output / f"{arm}-score.json"
        generate = common + (["--adapter", str(adapter)] if arm == "adapted" else [])
        result[arm] = {
            "predictions": predictions, "scores": scores,
            "generate": generate + ["--output", str(predictions)],
            "score": [sys.executable, str(ROOT / "umay_chat_eval.py"), "--cases", str(fixture),
                      "--predictions", str(predictions), "--output", str(scores)],
        }
    return result


def checked_predictions(rows, cases, fixture_sha, expected_adapter, max_new_tokens=MAX_NEW_TOKENS):
    ids = [row.get("case_id") for row in rows]
    if len(ids) != len(cases) or set(ids) != set(cases):
        raise ValueError("missing, duplicate or unexpected prediction IDs")
    fixed = {"model": QWEN_4B_MODEL, "revision": QWEN_4B_REVISION,
             "cases_sha256": fixture_sha, "adapter_sha256": expected_adapter,
             "inference_mode": MODE, "max_new_tokens": max_new_tokens,
             "disable_thinking": True, "do_sample": False}
    comparable = None
    for row in rows:
        if any(key not in row or row[key] != val for key, val in fixed.items()):
            raise ValueError("prediction provenance does not match the approved configuration")
        stamp = row.get("chat_template_sha256")
        runtime = row.get("runtime")
        if (not isinstance(stamp, str) or not re.fullmatch("[0-9a-f]{64}", stamp)
                or not isinstance(runtime, dict) or not all(runtime.get(key) for key in ("torch", "transformers"))
                or not isinstance(row.get("output"), str)):
            raise ValueError("prediction is missing template, runtime or output metadata")
        if comparable is not None and comparable != (stamp, runtime):
            raise ValueError("template or runtime changed inside an arm")
        comparable = stamp, runtime
    return comparable


def checked_scores(path, predictions, cases, fixture_sha):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if (obj.get("cases_sha256") != fixture_sha or obj.get("predictions_sha256") != digest(predictions)
            or obj.get("case_count") != len(cases) or any(obj.get(key) != [] for key in
            ("missing_predictions", "duplicate_prediction_ids", "extra_prediction_ids"))):
        raise ValueError("incomplete or inconsistent scorer output")
    result = {}
    for row in obj["case_results"]:
        case_id = row.get("case_id")
        if (case_id not in cases or case_id in result or cases[case_id] != row.get("category")
                or type(row.get("automated_screen_pass")) is not bool):
            raise ValueError("invalid per-case scorer output")
        result[case_id] = row["automated_screen_pass"]
    if set(result) != set(cases):
        raise ValueError("scorer output is missing cases")
    return result


def paired_counts(cases, base, adapted):
    groups = {}
    for lang in ("tr", "en"):
        ids = [key for key, category in cases.items() if category.startswith(lang + "_")]
        groups[lang] = {
            "cases": len(ids), "base_pass": sum(base[key] for key in ids),
            "adapted_pass": sum(adapted[key] for key in ids),
            "improved": sum(adapted[key] and not base[key] for key in ids),
            "regressed": sum(base[key] and not adapted[key] for key in ids),
        }
    return groups


def run_pair(args, prepared):
    fixture, adapter, output, cases, version, adapter_hash = prepared
    arms = arm_commands(fixture, adapter, output)
    record = {
        "status": "plan" if args.plan else "complete", "offline": True,
        "fixture_version": version, "cases_sha256": args.cases_sha256,
        "adapter_sha256": adapter_hash, "case_count": len(cases),
        "model": QWEN_4B_MODEL, "revision": QWEN_4B_REVISION, "inference_mode": MODE,
        "limitation": "Small automated paired smoke test; not a conversational quality claim.",
    }
    if args.plan:
        return {**record, "commands": {arm: [spec["generate"], spec["score"]] for arm, spec in arms.items()}}
    lock = Path(tempfile.gettempdir()) / "umay-qwen-nf4-cuda0.lock"
    try:
        lock.mkdir(mode=0o700)
    except FileExistsError as error:
        raise ValueError("CUDA:0 paired runner lock exists; check active/stale ownership manually") from error
    try:
        output.mkdir(mode=0o700)
        env = {**os.environ, **OFFLINE}
        template_runtime = None
        results = {}
        for arm, spec in arms.items():
            if digest(fixture) != args.cases_sha256 or tree_sha256(adapter) != adapter_hash:
                raise ValueError("fixture or adapter changed between runs")
            subprocess.run(spec["generate"], cwd=ROOT, env=env, check=True, timeout=args.timeout_seconds)
            found = checked_predictions(load_jsonl(spec["predictions"]), cases, args.cases_sha256,
                                        adapter_hash if arm == "adapted" else None)
            if template_runtime is not None and found != template_runtime:
                raise ValueError("template/runtime digest mismatch between base and adapted")
            template_runtime = found
            if digest(fixture) != args.cases_sha256 or tree_sha256(adapter) != adapter_hash:
                raise ValueError("fixture or adapter mutated during generation")
            subprocess.run(spec["score"], cwd=ROOT, env=env, check=True, timeout=60)
            results[arm] = checked_scores(spec["scores"], spec["predictions"], cases, args.cases_sha256)
        if digest(fixture) != args.cases_sha256 or tree_sha256(adapter) != adapter_hash:
            raise ValueError("fixture or adapter changed before paired comparison completed")
        record["chat_template_sha256"], record["runtime"] = template_runtime
        record["by_language"] = paired_counts(cases, results["base"], results["adapted"])
        with (output / "paired-summary.json").open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        return record
    finally:
        lock.rmdir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--cases-sha256", required=True, type=require_sha)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--adapter-sha256", type=require_sha)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=900, help="Time limit per offline generation arm")
    parser.add_argument("--plan", action="store_true", help="Inspect local inputs and print argv without executing or writing")
    args = parser.parse_args(argv)
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")
    try:
        print(json.dumps(run_pair(args, preflight(args)), ensure_ascii=False))
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.error(str(error))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        parser.error("offline generation/scoring failed or timed out; inspect the stage above and verify local model cache/CUDA. No resume or retry was started.")


if __name__ == "__main__":
    main()
