from __future__ import annotations

import json
import math
import time

from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord
from flwr.serverapp import Grid, ServerApp

from fedacm_ids.config import as_bool, resolve_method_settings
from fedacm_ids.strategy import FedACMStrategy
from fedacm_ids.wire import configure_threads
from fedacm_ids.task import (
    evaluate_global,
    get_model,
    load_and_preprocess_dataset,
    parse_class_stages,
    resolve_device,
    set_random_seed,
)


def _as_int(config: dict, key: str, default: int) -> int:
    return int(config.get(key, default))


def _as_float(config: dict, key: str, default: float) -> float:
    return float(config.get(key, default))


def make_strategy(context: Context) -> tuple[FedACMStrategy, ArrayRecord, int]:
    configure_threads(context)
    run_config = dict(context.run_config)
    settings = resolve_method_settings(run_config)
    dataset_path = str(run_config["dataset-path"])
    seed = _as_int(run_config, "seed", 42)
    set_random_seed(seed)
    test_fraction = _as_float(run_config, "test-fraction", 0.2)
    validation_fraction = _as_float(run_config, "validation-fraction", 0.0)
    evaluation_split = str(run_config.get("evaluation-split", "test"))
    embedding_dim = _as_int(run_config, "embedding-dim", 32)

    print(f"[Server] Loading dataset metadata for method={settings.method}")
    bundle, num_outputs, input_dim = load_and_preprocess_dataset(
        dataset_path,
        test_fraction=test_fraction,
        seed=seed,
        validation_fraction=validation_fraction,
        evaluation_split=evaluation_split,
    )
    if evaluation_split == "validation":
        print(
            "[Server] MODEL SELECTION RUN: evaluating on the validation subset "
            f"({100 * validation_fraction:.0f}% of the data). The held-out test "
            "partition is untouched; results are not comparable with reported ones."
        )
    class_stages = parse_class_stages(str(run_config.get("class-stages", "")), bundle.class_ids)
    if bundle.fit_classes and (not class_stages or set(class_stages[0]) != set(bundle.fit_classes)):
        raise ValueError("The stage1 artifact must be fitted on the classes in the first configured stage")
    configured_stages = _as_int(run_config, "num-stages", len(class_stages))
    class_stages = class_stages[:configured_stages]
    rounds_per_stage = _as_int(run_config, "rounds-per-stage", 1)
    num_rounds = rounds_per_stage * len(class_stages)

    print(
        f"[Server] Features={input_dim}, outputs={num_outputs}, "
        f"stages={len(class_stages)}, rounds={num_rounds}, "
        f"memory={settings.memory_aggregation}, inference={settings.inference_mode}"
    )

    model = get_model(embedding_dim=embedding_dim)
    initial_model = ArrayRecord(torch_state_dict=model.state_dict())

    eval_device = resolve_device(run_config)
    print(f"[Server] Evaluation device: {eval_device}; client device policy: {run_config.get('device', 'auto')}")

    def centralized_eval_fn(stage, model_arrays, memory_class_ids, memory_prototypes, inference_mode):
        return evaluate_global(
            model_arrays,
            embedding_dim,
            bundle,
            class_stages,
            stage,
            memory_class_ids,
            memory_prototypes,
            inference_mode,
            eval_device,
            capture_confusion=as_bool(run_config, "capture-confusion"),
        )

    min_available_clients = _as_int(run_config, "min-available-clients", 2)
    strategy = FedACMStrategy(
        min_available_clients=min_available_clients,
        initial_model=initial_model,
        class_stages=class_stages,
        rounds_per_stage=rounds_per_stage,
        local_epochs=_as_int(run_config, "local-epochs", 1),
        learning_rate=_as_float(run_config, "learning-rate", 0.001),
        batch_size=_as_int(run_config, "batch-size", 64),
        embedding_dim=embedding_dim,
        num_classes=num_outputs,
        settings=settings,
        fedprox_mu=_as_float(run_config, "fedprox-mu", 0.01),
        lambda_proto=_as_float(run_config, "lambda-proto", 0.25),
        lambda_margin=_as_float(run_config, "lambda-margin", 0.05),
        lambda_kd=_as_float(run_config, "lambda-kd", 0.05),
        kd_temperature=_as_float(run_config, "kd-temperature", 2.0),
        prototype_margin=_as_float(run_config, "prototype-margin", 1.0),
        ewc_lambda=_as_float(run_config, "ewc-lambda", 0.05),
        ewc_max_batches=_as_int(run_config, "ewc-max-batches", 8),
        raca_alpha=_as_float(run_config, "raca-alpha", 1.0),
        raca_beta=_as_float(run_config, "raca-beta", 1.0),
        raca_gamma=_as_float(run_config, "raca-gamma", 1.0),
        raca_delta=_as_float(run_config, "raca-delta", 0.1),
        raca_epsilon=_as_float(run_config, "raca-epsilon", 1e-6),
        memory_eta=_as_float(run_config, "memory-eta", 0.65),
        drift_tau=_as_float(run_config, "drift-tau", 1.0),
        centralized_eval_fn=centralized_eval_fn,
        prototype_extraction=str(run_config.get("prototype-extraction", "global")),
        ncm_control=as_bool(run_config, "ncm-control"),
        capture_head=as_bool(run_config, "capture-head"),
        diagnostics=as_bool(run_config, "prototype-diagnostics"),
        noise_seed=seed if as_bool(run_config, "noisy-concepts") else None,
        freeze_encoder_after_stage1=as_bool(run_config, "freeze-encoder-after-stage1"),
        same_record_drift=as_bool(run_config, "same-record-drift"),
    )

    return strategy, initial_model, num_rounds


app = ServerApp()


def _receive_round(
    grid: Grid, messages: list[Message], timeout: float, round_number: int, phase: str
) -> list[Message]:
    # Use public push_messages / pull_messages with adaptive short polling
    # instead of InMemoryGrid.send_and_receive()'s fixed 100 ms sleep loop,
    # while preserving fallback compatibility with transports like LocalGrid.
    if not messages:
        return []
    if not hasattr(grid, "push_messages") or not hasattr(grid, "pull_messages"):
        replies = list(grid.send_and_receive(messages, timeout=timeout))
    else:
        sent_ids = [msg_id for msg_id in grid.push_messages(messages) if msg_id]
        pending = set(sent_ids)
        replies = []
        deadline = time.monotonic() + timeout
        delay = 0.002
        while pending:
            pulled = list(grid.pull_messages(pending))
            if pulled:
                replies.extend(pulled)
                for reply in pulled:
                    pending.discard(reply.metadata.reply_to_message_id)
                if not pending:
                    break
                delay = 0.002
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(delay, remaining))
                delay = min(delay * 1.5, 0.015)
    if len(replies) != len(messages):
        raise RuntimeError(
            f"Round {round_number} {phase} received {len(replies)} of {len(messages)} replies"
        )
    return replies


def _log_metrics(round_number: int, phase: str, metrics: MetricRecord) -> None:
    payload = {"phase": phase, "round": round_number, "metrics": dict(metrics)}
    print("FEDACM_METRICS " + json.dumps(payload, allow_nan=False), flush=True)


@app.main()
def main(grid: Grid, context: Context) -> None:
    strategy, arrays, num_rounds = make_strategy(context)
    timeout = float(context.run_config.get("round-timeout", 3600.0))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("round-timeout must be a positive number of seconds")

    started = time.perf_counter()
    strategy.summary()
    config = ConfigRecord()
    central_only = as_bool(dict(context.run_config), "central-only-evaluation")
    if central_only and (context.run_config.get("evaluation-split") != "validation" or strategy.settings.method == "local-finetuning"):
        raise ValueError("Central-only evaluation is restricted to federated validation runs")
    for round_number in range(1, num_rounds + 1):
        print(f"[ROUND {round_number}/{num_rounds}]", flush=True)
        train_messages = strategy.configure_train(round_number, arrays, config, grid)
        train_replies = _receive_round(grid, train_messages, timeout, round_number, "train")
        previous_arrays = arrays
        updated_arrays, train_metrics = strategy.aggregate_train(round_number, train_replies)
        if updated_arrays is not None:
            arrays = updated_arrays
        if strategy.use_global_prototypes or strategy.use_ncm_control:
            if train_metrics["aggregation_failures"]:
                raise RuntimeError(f"Round {round_number} has failed clients before prototype re-extraction")
            extraction_started = time.perf_counter()
            messages, downlink_bytes = strategy.configure_reextract(round_number, train_replies, previous_arrays)
            replies = _receive_round(grid, messages, timeout, round_number, "prototype re-extraction") if messages else []
            strategy.aggregate_reextract(train_replies, replies, downlink_bytes, extraction_started, train_metrics)
        _log_metrics(round_number, "fit", train_metrics)

        eval_replies = []
        if not central_only:
            eval_messages = strategy.configure_evaluate(round_number, arrays, config, grid)
            eval_replies = _receive_round(grid, eval_messages, timeout, round_number, "evaluate")
        eval_metrics = strategy.aggregate_evaluate(round_number, eval_replies)
        _log_metrics(round_number, "eval", eval_metrics)

    seconds = time.perf_counter() - started
    print("FEDACM_DONE " + json.dumps({"rounds": num_rounds, "seconds": seconds}), flush=True)
