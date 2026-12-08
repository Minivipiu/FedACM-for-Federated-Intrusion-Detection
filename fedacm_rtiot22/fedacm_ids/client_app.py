from __future__ import annotations

import time

import numpy as np
import torch

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from fedacm_ids.config import as_bool
from fedacm_ids.continual import refresh_replay, replay_training_rows, translate_features
from fedacm_ids.wire import EVIDENCE_KEYS, PROTOTYPE_KEYS, configure_threads, pack_arrays, unpack_arrays
from fedacm_ids.task import (
    TabularFedACM,
    _get_native_lib,
    _pack_flat_arrays,
    compute_local_concepts,
    estimate_ewc_state,
    evaluate_fedacm,
    get_model,
    get_model_params,
    load_and_preprocess_dataset,
    load_stage_eval_partition,
    load_stage_train_partition,
    make_loader,
    resolve_device,
    set_model_params,
    set_random_seed,
    train_fedacm,
)

_MODEL_SHELL_CACHE: dict[tuple[int, int, int], TabularFedACM] = {}


def _as_int(config: dict, key: str, default: int) -> int:
    return int(config.get(key, default))


def _as_float(config: dict, key: str, default: float) -> float:
    return float(config.get(key, default))


def _empty_memory_tail(embedding_dim: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([], dtype=np.int64),
        np.empty((0, embedding_dim), dtype=np.float32),
    )


def _select_kd_class_ids(
    scope: str,
    known_classes: tuple[int, ...],
    new_classes: tuple[int, ...],
    memory_class_ids: np.ndarray,
) -> np.ndarray:
    if scope == "memory":
        return memory_class_ids.astype(np.int64, copy=False)
    if scope == "known":
        return np.array(known_classes, dtype=np.int64)
    if scope == "old":
        new_set = set(new_classes)
        return np.array([c for c in known_classes if c not in new_set], dtype=np.int64)
    return np.array([], dtype=np.int64)


class FedACMClient:
    def __init__(
        self,
        partition_id: int,
        num_partitions: int,
        dataset_path: str,
        run_config: dict,
        model: torch.nn.Module,
        state: RecordDict,
    ) -> None:
        self.partition_id = partition_id
        self.num_partitions = num_partitions
        self.dataset_path = dataset_path
        self.run_config = run_config
        self.model = model
        self.state = state
        self.device = resolve_device(run_config)
        self.stage_cache: dict[int, tuple] = {}
        self.local_initialized = False
        self.ewc_anchor: list[torch.Tensor] | None = None
        self.ewc_fisher: list[torch.Tensor] | None = None
        if "local-model" in state:
            set_model_params(model, unpack_arrays(state["local-model"], tuple(model.state_dict())))
            self.local_initialized = True
        if "ewc-anchor" in state:
            keys = tuple(name for name, _ in model.named_parameters())
            self.ewc_anchor = [torch.from_numpy(a) for a in unpack_arrays(state["ewc-anchor"], keys)]
            self.ewc_fisher = [torch.from_numpy(a) for a in unpack_arrays(state["ewc-fisher"], keys)]

    def _time(self):
        if as_bool(self.run_config, "profile-phases") and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _stage_train_data(self, stage: int):
        return load_stage_train_partition(
            self.partition_id,
            self.num_partitions,
            self.dataset_path,
            stage,
            self.run_config,
        )

    def _stage_eval_data(self, stage: int):
        return load_stage_eval_partition(
            self.partition_id,
            self.num_partitions,
            self.dataset_path,
            stage,
            self.run_config,
        )

    def _set_payload(self, model: ArrayRecord, memory: ArrayRecord, config) -> tuple[np.ndarray, np.ndarray]:
        method = str(config.get("method", "fedacm"))
        should_keep_local = method == "local-finetuning" and self.local_initialized
        if not should_keep_local:
            set_model_params(self.model, unpack_arrays(model, tuple(self.model.state_dict())))
            self.local_initialized = True

        if as_bool(config, "use_memory", False):
            return memory["class_ids"].numpy(), memory["prototypes"].numpy()
        return _empty_memory_tail(int(config["embedding_dim"]))

    def fit(self, model: ArrayRecord, memory: ArrayRecord, config):
        stage = int(config["stage"])
        base_seed = _as_int(self.run_config, "seed", 42)
        set_random_seed(base_seed + 1000003 * stage + self.partition_id)
        memory_class_ids, memory_prototypes = self._set_payload(model, memory, config)

        X_train, y_train, visible_classes, known_classes, new_classes = self._stage_train_data(stage)
        batch_size = int(config["batch_size"])
        trainloader = make_loader(X_train, y_train, batch_size=batch_size, shuffle=True)
        method = str(config["method"])
        rng = np.random.default_rng(base_seed + 401 * stage + self.partition_id)
        end_stage = int(config["server_round"]) % int(self.run_config["rounds-per-stage"]) == 0
        replay_cap = int(self.run_config.get("replay-cap", 0))
        learned_loader = trainloader
        if replay_cap and "replay-buffer" in self.state:
            mixed, mixed_y = replay_training_rows(X_train, y_train, self.state["replay-buffer"], rng)
            learned_loader = make_loader(mixed, mixed_y, batch_size=batch_size, shuffle=True)
        train_started = self._time()
        pseudo_x, pseudo_y = None, None
        if method == "fedprok":
            pseudo_x, pseudo_y = translate_features(
                self.model, X_train, y_train, memory_class_ids, memory_prototypes, new_classes,
                self.device, int(self.run_config.get("fedprok-translation-cap", 64)), rng,
            )

        kd_class_ids = _select_kd_class_ids(
            str(config.get("kd_scope", "none")),
            known_classes,
            new_classes,
            memory_class_ids,
        )

        freeze_encoder = as_bool(self.run_config, "freeze-encoder-after-stage1", False) and stage > 0
        self.model.encoder.requires_grad_(not freeze_encoder)
        self.model = train_fedacm(
            self.model,
            learned_loader,
            epochs=int(config["local_epochs"]),
            device=self.device,
            learning_rate=float(config["learning_rate"]),
            fedprox_mu=float(config["fedprox_mu"]),
            memory_class_ids=memory_class_ids,
            memory_prototypes=memory_prototypes,
            lambda_proto=float(config["lambda_proto"]),
            lambda_margin=float(config["lambda_margin"]),
            lambda_kd=float(config["lambda_kd"]),
            kd_temperature=float(config["kd_temperature"]),
            prototype_margin=float(config["prototype_margin"]),
            kd_class_ids=kd_class_ids,
            ewc_lambda=float(config.get("ewc_lambda", 0.0)),
            ewc_anchor=self.ewc_anchor,
            ewc_fisher=self.ewc_fisher,
            seen_classes=known_classes if as_bool(self.run_config, "mask-training-ce") else None,
            pseudo_features=pseudo_x,
            pseudo_labels=pseudo_y,
            pseudo_weight=float(self.run_config.get("fedprok-translation-weight", 1.0)),
        )

        if len(y_train) and end_stage and as_bool(config, "use_ewc", False):
            anchors, fisher = estimate_ewc_state(
                self.model,
                trainloader,
                self.device,
                max_batches=int(config.get("ewc_max_batches", 8)),
            )
            if self.ewc_fisher is not None:
                fisher = [previous + current for previous, current in zip(self.ewc_fisher, fisher)]
            keys = tuple(name for name, _ in self.model.named_parameters())
            self.state["ewc-anchor"] = pack_arrays(keys, [a.numpy() for a in anchors])
            self.state["ewc-fisher"] = pack_arrays(keys, [f.numpy() for f in fisher])
        if replay_cap and end_stage and len(y_train):
            features, labels = refresh_replay(X_train, y_train, replay_cap, rng)
            if "replay-buffer" in self.state:
                old = self.state["replay-buffer"]
                old_x, old_y = unpack_arrays(old, ("features", "labels"))
                absent = ~np.isin(old_y, labels)
                features = np.concatenate((features, old_x[absent]))
                labels = np.concatenate((labels, old_y[absent]))
            self.state["replay-buffer"] = pack_arrays(("features", "labels"), (features, labels))

        train_seconds = self._time() - train_started
        extraction_started = self._time()
        concept_tail: tuple[np.ndarray, ...]
        if as_bool(config, "collect_concepts", False):
            concept_tail = compute_local_concepts(
                self.model,
                trainloader,
                self.device,
                output_dim=int(config["num_classes"]),
            )
        else:
            concept_tail = tuple()

        num_examples = len(trainloader.dataset)
        metrics = {
            "visible_classes": float(len(visible_classes)),
            "local_concepts": float(len(concept_tail[0])) if concept_tail else 0.0,
            "train_examples": float(num_examples),
        }
        if as_bool(self.run_config, "profile-phases"):
            metrics["client_train_seconds"] = train_seconds
            metrics["client_extract_seconds"] = self._time() - extraction_started
        model_record = pack_arrays(tuple(self.model.state_dict()), get_model_params(self.model))
        if method == "local-finetuning":
            self.state["local-model"] = model_record
        return RecordDict({
            "model": model_record,
            "evidence": pack_arrays(EVIDENCE_KEYS, concept_tail) if concept_tail else ArrayRecord(),
            "metrics": MetricRecord({"num_examples": num_examples, **metrics}),
        })

    def evaluate(self, model: ArrayRecord, memory: ArrayRecord, config, ncm: ArrayRecord | None = None):
        stage = int(config["stage"])
        memory_class_ids, memory_prototypes = self._set_payload(model, memory, config)

        X_test, y_test, known_classes, new_classes = self._stage_eval_data(stage)
        batch_size = int(config["batch_size"])
        testloader = make_loader(X_test, y_test, batch_size=batch_size, shuffle=False)

        loss, metrics = evaluate_fedacm(
            self.model,
            testloader,
            self.device,
            memory_class_ids,
            memory_prototypes,
            known_classes,
            new_classes,
            inference_mode=str(config.get("inference_mode", "prototype")),
            capture_confusion=str(config["method"]) == "local-finetuning",
        )
        if ncm is not None:
            classes, prototypes = unpack_arrays(ncm, ("class_ids", "prototypes"))
            _, ncm_metrics = evaluate_fedacm(self.model, testloader, self.device, classes, prototypes, known_classes, new_classes)
            metrics.update({f"ncm_{key}": value for key, value in ncm_metrics.items()})
        metrics["stage"] = float(stage)
        metrics["known_classes"] = float(len(known_classes))
        metrics["memory_classes_available"] = float(len(memory_class_ids))
        return MetricRecord({"num_examples": len(testloader.dataset), "loss": float(loss), **metrics})

    @torch.inference_mode()
    def reextract(self, encoder_record: ArrayRecord, stage: int) -> ArrayRecord:
        encoder = self.model.encoder
        keys = tuple(f"encoder.{key}" for key in encoder.state_dict())
        enc_arrays = unpack_arrays(encoder_record, keys)
        X_train, y_train, _, _, _ = self._stage_train_data(stage)
        embedding_dim = self.model.classifier.in_features
        num_outputs = self.model.classifier.out_features

        if (type(self.model) is TabularFedACM and self.device.type == "cpu"
                and len(enc_arrays) == 6):
            native = _get_native_lib()
            if native is not None:
                if len(y_train) == 0:
                    return pack_arrays(PROTOTYPE_KEYS, (
                        np.array([], dtype=np.int64),
                        np.empty((0, embedding_dim), dtype=np.float32),
                        np.array([], dtype=np.int64),
                    ))
                enc_flat = _pack_flat_arrays(enc_arrays)
                X_c = np.ascontiguousarray(X_train, dtype=np.float32)
                y_c = np.ascontiguousarray(y_train, dtype=np.int64)
                total_counts = np.bincount(y_c, minlength=num_outputs).astype(np.int64)
                sums = np.zeros((num_outputs, embedding_dim), dtype=np.float64)
                counts = np.zeros(num_outputs, dtype=np.int64)
                native.reextract_sums_cpp(
                    enc_flat.ctypes.data,
                    X_c.ctypes.data,
                    y_c.ctypes.data,
                    len(y_c),
                    X_c.shape[1],
                    self.model.encoder[0].out_features,
                    self.model.encoder[3].out_features,
                    embedding_dim,
                    num_outputs,
                    total_counts.ctypes.data,
                    sums.ctypes.data,
                    counts.ctypes.data,
                )
                class_ids = np.flatnonzero(counts > 0).astype(np.int64)
                supports = counts[class_ids].astype(np.int64)
                prototypes = (sums[class_ids] / supports[:, None]).astype(np.float32)
                return pack_arrays(PROTOTYPE_KEYS, (class_ids, prototypes, supports))

        set_model_params(encoder, enc_arrays)
        encoder.to(self.device).eval()

        class_ids, supports = np.unique(y_train, return_counts=True)
        prototypes = np.empty((len(class_ids), embedding_dim), dtype=np.float32)
        batch_size = 4096
        for position, class_id in enumerate(class_ids):
            indices = np.flatnonzero(y_train == class_id)
            total = np.zeros(embedding_dim, dtype=np.float64)
            for start in range(0, len(indices), batch_size):
                features = torch.from_numpy(X_train[indices[start:start + batch_size]])
                embeddings = encoder(features.to(self.device)).cpu().numpy()
                total += embeddings.sum(axis=0, dtype=np.float64)
            prototypes[position] = total / supports[position]
        return pack_arrays(PROTOTYPE_KEYS, (class_ids, prototypes, supports.astype(np.int64)))


def make_client(context: Context) -> FedACMClient:
    configure_threads(context)
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    run_config = dict(context.run_config)
    dataset_path = str(run_config["dataset-path"])
    seed = _as_int(run_config, "seed", 42)
    set_random_seed(seed + partition_id)

    bundle, num_outputs, num_features = load_and_preprocess_dataset(
        dataset_path,
        test_fraction=_as_float(run_config, "test-fraction", 0.2),
        seed=seed,
        validation_fraction=_as_float(run_config, "validation-fraction", 0.0),
        evaluation_split=str(run_config.get("evaluation-split", "test")),
    )
    embedding_dim = _as_int(run_config, "embedding-dim", 32)
    shell_key = (num_features, num_outputs, embedding_dim)
    model = _MODEL_SHELL_CACHE.get(shell_key)
    if model is None:
        model = get_model(embedding_dim=embedding_dim)
        _MODEL_SHELL_CACHE[shell_key] = model
    return FedACMClient(
        partition_id=partition_id,
        num_partitions=num_partitions,
        dataset_path=dataset_path,
        run_config=run_config,
        model=model,
        state=context.state,
    )


app = ClientApp()


@app.train()
def train(message: Message, context: Context) -> Message:
    # The reference ClientApp creates a fresh client for each message.
    client = make_client(context)
    reply = client.fit(
        message.content.array_records["model"],
        message.content.array_records["memory"],
        message.content.config_records["config"],
    )
    reply.metric_records["metrics"]["partition_id"] = client.partition_id
    return Message(reply, reply_to=message)


@app.evaluate()
def evaluate(message: Message, context: Context) -> Message:
    client = make_client(context)
    metrics = client.evaluate(
        message.content.array_records["model"],
        message.content.array_records["memory"],
        message.content.config_records["config"],
        message.content.array_records.get("ncm"),
    )
    metrics["partition_id"] = client.partition_id
    return Message(RecordDict({"metrics": metrics}), reply_to=message)


@app.query("reextract")
def reextract(message: Message, context: Context) -> Message:
    client = make_client(context)
    stage = int(message.content.config_records["config"]["stage"])
    prototypes = client.reextract(message.content.array_records["encoder"], stage)
    reply = RecordDict({"prototypes": prototypes})
    if "previous-encoder" in message.content.array_records:
        previous = client.reextract(message.content.array_records["previous-encoder"], stage)
        reply["previous-prototypes"] = ArrayRecord({"prototypes": previous["prototypes"]})
    return Message(reply, reply_to=message)
