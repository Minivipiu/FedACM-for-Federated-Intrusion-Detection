from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.serverapp import Grid
from flwr.serverapp.strategy import Strategy
from flwr.serverapp.strategy.strategy_utils import sample_nodes

from fedacm_ids.config import MethodSettings
from fedacm_ids.metrics import weighted_average
from fedacm_ids.task import known_classes_until_stage, new_classes_for_stage
from fedacm_ids.wire import EVIDENCE_KEYS, MEMORY_KEYS, PROTOTYPE_KEYS, pack_arrays, record_nbytes, unpack_arrays


@dataclass
class ConceptEvidence:
    prototype: np.ndarray
    support: float
    dispersion: float
    uncertainty: float
    global_prototype: np.ndarray | None = None
    previous_prototype: np.ndarray | None = None


class FedACMStrategy(Strategy):
    """Generic strategy for baselines and FedACM variants.

    The encoder is aggregated with a FedAvg-like weighted average. FedProx is
    activated on the client by adding the proximal term to the local objective.
    Prototype baselines and FedACM additionally maintain a server-side memory.
    """

    def __init__(
        self,
        *,
        initial_model: ArrayRecord,
        min_available_clients: int,
        class_stages: Sequence[Sequence[int]],
        rounds_per_stage: int,
        local_epochs: int,
        learning_rate: float,
        batch_size: int,
        embedding_dim: int,
        num_classes: int,
        settings: MethodSettings,
        fedprox_mu: float,
        lambda_proto: float,
        lambda_margin: float,
        lambda_kd: float,
        kd_temperature: float,
        prototype_margin: float,
        ewc_lambda: float,
        ewc_max_batches: int,
        raca_alpha: float,
        raca_beta: float,
        raca_gamma: float,
        raca_delta: float,
        raca_epsilon: float,
        memory_eta: float,
        drift_tau: float = 1.0,
        centralized_eval_fn=None,
        prototype_extraction: str = "global",
        ncm_control: bool = False,
        capture_head: bool = False,
        diagnostics: bool = False,
        noise_seed: int | None = None,
        freeze_encoder_after_stage1: bool = False,
        same_record_drift: bool = False,
    ) -> None:
        super().__init__()
        self.min_available_clients = min_available_clients
        self.class_stages = tuple(tuple(int(c) for c in group) for group in class_stages)
        self.rounds_per_stage = max(1, int(rounds_per_stage))
        self.local_epochs = int(local_epochs)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.embedding_dim = int(embedding_dim)
        self.num_classes = int(num_classes)
        self.settings = settings
        if prototype_extraction not in {"local", "global"}:
            raise ValueError("prototype-extraction must be 'local' or 'global'")
        self.use_global_prototypes = (
            prototype_extraction == "global" and settings.method == "fedacm" and settings.use_memory
            and settings.aggregate_model
        )
        self.use_ncm_control = ncm_control and settings.method == "fedavg"
        self.capture_head = capture_head and settings.method == "fedacm" and settings.inference_mode == "prototype"
        self.ncm_memory: dict[int, np.ndarray] = {}
        self.diagnostics = diagnostics
        self.noise_seed = noise_seed
        self.freeze_encoder_after_stage1 = bool(freeze_encoder_after_stage1)
        self.same_record_drift = bool(same_record_drift)
        self.fedprox_mu = float(fedprox_mu)
        self.lambda_proto = float(lambda_proto)
        self.lambda_margin = float(lambda_margin)
        self.lambda_kd = float(lambda_kd)
        self.kd_temperature = float(kd_temperature)
        self.prototype_margin = float(prototype_margin)
        self.ewc_lambda = float(ewc_lambda)
        self.ewc_max_batches = int(ewc_max_batches)
        self.raca_alpha = float(raca_alpha)
        self.raca_beta = float(raca_beta)
        self.raca_gamma = float(raca_gamma)
        self.raca_delta = float(raca_delta)
        self.raca_epsilon = float(raca_epsilon)
        self.memory_eta = float(memory_eta)
        self.drift_tau = float(drift_tau)
        self.use_drift_compensation = bool(settings.use_drift_compensation)
        self.centralized_eval_fn = centralized_eval_fn
        self.memory: dict[int, dict[str, float | np.ndarray]] = {}
        self.best_f1_by_class: dict[int, float] = {}
        self.best_cen_f1_by_class: dict[int, float] = {}
        self.best_alternative_f1: dict[int, float] = {}
        self.model_keys = tuple(initial_model)
        self.current_model = initial_model
        self.current_model_arrays = unpack_arrays(initial_model, self.model_keys)

        self.fit_round_started_at: dict[int, float] = {}
        self.evaluate_round_started_at: dict[int, float] = {}
        self.fit_downlink_bytes_by_round: dict[int, int] = {}
        self.evaluate_downlink_bytes_by_round: dict[int, int] = {}
        self.cumulative_fit_seconds = 0.0
        self.cumulative_reextract_seconds = 0.0
        self.cumulative_evaluate_seconds = 0.0
        self.cumulative_downlink_bytes = 0
        self.cumulative_uplink_bytes = 0
        self._node_last_examples: dict[int, int] = {}

    def summary(self) -> None:
        print(
            "[FedACM] Strategy ready: "
            f"method={self.settings.method}, memory={self.settings.memory_aggregation}, "
            f"inference={self.settings.inference_mode}, stages={len(self.class_stages)}, "
            f"rounds/stage={self.rounds_per_stage}, "
            f"prototype-extraction={'global' if self.use_global_prototypes else 'local'}"
        )

    def _stage_for_round(self, server_round: int) -> int:
        return min(
            (max(server_round, 1) - 1) // self.rounds_per_stage,
            len(self.class_stages) - 1,
        )

    def _round_config(self, server_round: int) -> dict[str, bool | str | float | int]:
        stage = self._stage_for_round(server_round)
        return {
            "method": self.settings.method,
            "server_round": int(server_round),
            "stage": int(stage),
            "local_epochs": int(self.local_epochs),
            "learning_rate": float(self.learning_rate),
            "batch_size": int(self.batch_size),
            "embedding_dim": int(self.embedding_dim),
            "num_classes": int(self.num_classes),
            "collect_concepts": bool(self.settings.collect_concepts),
            "use_memory": bool(self.settings.use_memory),
            "use_ewc": bool(self.settings.use_ewc),
            "inference_mode": self.settings.inference_mode,
            "kd_scope": self.settings.kd_scope,
            "fedprox_mu": float(self.fedprox_mu if self.settings.use_fedprox else 0.0),
            "lambda_proto": float(self.lambda_proto if self.settings.use_proto_loss else 0.0),
            "lambda_margin": float(self.lambda_margin if self.settings.use_margin_loss else 0.0),
            "lambda_kd": float(self.lambda_kd if self.settings.use_kd_loss else 0.0),
            "kd_temperature": float(self.kd_temperature),
            "prototype_margin": float(self.prototype_margin),
            "ewc_lambda": float(self.ewc_lambda if self.settings.use_ewc else 0.0),
            "ewc_max_batches": int(self.ewc_max_batches),
        }

    def _memory_ndarrays(self) -> list[np.ndarray]:
        if not self.settings.use_memory or not self.memory:
            return [
                np.array([], dtype=np.int64),
                np.empty((0, self.embedding_dim), dtype=np.float32),
                np.array([], dtype=np.float32),
                np.array([], dtype=np.float32),
                np.array([], dtype=np.float32),
                np.array([], dtype=np.float32),
                np.array([], dtype=np.float32),
            ]

        class_ids = np.array(sorted(self.memory), dtype=np.int64)
        prototypes = np.vstack([self.memory[int(c)]["prototype"] for c in class_ids]).astype(np.float32)
        supports = np.array([self.memory[int(c)]["support"] for c in class_ids], dtype=np.float32)
        dispersions = np.array([self.memory[int(c)]["dispersion"] for c in class_ids], dtype=np.float32)
        uncertainties = np.array([self.memory[int(c)]["uncertainty"] for c in class_ids], dtype=np.float32)
        reliabilities = np.array([self.memory[int(c)]["reliability"] for c in class_ids], dtype=np.float32)
        ages = np.array([self.memory[int(c)]["age"] for c in class_ids], dtype=np.float32)
        return [class_ids, prototypes, supports, dispersions, uncertainties, reliabilities, ages]

    def _configure_messages(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid, phase: str
    ) -> tuple[list[Message], int]:
        # The reference protocol selects every available client for both phases.
        _, client_ids = sample_nodes(grid, self.min_available_clients, sample_size=0)
        if phase == "train" and self._node_last_examples:
            # Schedule largest known clients first (LPT) to reduce straggler tail latency.
            # Aggregation sorts replies by partition_id, so numerical results are invariant.
            client_ids = sorted(client_ids, key=lambda n: self._node_last_examples.get(n, 0), reverse=True)
        memory_arrays = self._memory_ndarrays()
        content = RecordDict({
            "model": arrays,
            "memory": pack_arrays(MEMORY_KEYS, memory_arrays),
            "config": ConfigRecord({**config, **self._round_config(server_round)}),
        })
        ncm_bytes = 0
        if phase == "evaluate" and self.use_ncm_control:
            classes, prototypes = self._ncm_arrays()
            ncm_record = pack_arrays(("class_ids", "prototypes"), (classes, prototypes))
            content["ncm"] = ncm_record
            ncm_bytes = record_nbytes(ncm_record)
        messages = [Message(content, node, phase, group_id=str(server_round)) for node in client_ids]
        payload_bytes = record_nbytes(arrays) + sum(array.nbytes for array in memory_arrays) + ncm_bytes
        return messages, payload_bytes * len(messages)

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> list[Message]:
        if arrays is not self.current_model:
            self.current_model = arrays
            self.current_model_arrays = unpack_arrays(arrays, self.model_keys)
        messages, downlink_bytes = self._configure_messages(server_round, arrays, config, grid, "train")
        self.fit_downlink_bytes_by_round[server_round] = downlink_bytes
        self.cumulative_downlink_bytes += downlink_bytes
        self.fit_round_started_at[server_round] = time.perf_counter()
        return messages

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> list[Message]:
        messages, downlink_bytes = self._configure_messages(server_round, arrays, config, grid, "evaluate")
        self.evaluate_downlink_bytes_by_round[server_round] = downlink_bytes
        self.cumulative_downlink_bytes += downlink_bytes
        self.evaluate_round_started_at[server_round] = time.perf_counter()
        return messages

    @staticmethod
    def _successful_replies(replies: Iterable[Message]) -> tuple[list[RecordDict], int]:
        contents = []
        failures = 0
        for reply in replies:
            if reply.has_error():
                failures += 1
                print(f"[FedACM] Client {reply.metadata.src_node_id}: {reply.error.reason}")
            else:
                contents.append(reply.content)
        # A stable partition order keeps float32 reductions independent of arrival time.
        contents.sort(key=lambda content: content.metric_records["metrics"]["partition_id"])
        return contents, failures

    @staticmethod
    def _weighted_metrics(results: list[RecordDict]) -> dict[str, float]:
        metrics = []
        losses = []
        for content in results:
            values = dict(content.metric_records["metrics"])
            count = int(values.pop("num_examples"))
            values.pop("partition_id")
            if "loss" in values:
                losses.append((count, float(values.pop("loss"))))
            metrics.append((count, values))
        aggregated = weighted_average(metrics)
        # Match the separate loss reduction in Flower's original FedAvg.
        loss_examples = sum(count for count, _ in losses)
        if loss_examples:
            aggregated["loss"] = sum(count * loss for count, loss in losses) / loss_examples
        return aggregated

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord]:
        reply_list = list(replies)
        for reply in reply_list:
            if not reply.has_error():
                self._node_last_examples[reply.metadata.src_node_id] = int(
                    reply.content.metric_records["metrics"].get("num_examples", 0)
                )
        results, failures = self._successful_replies(reply_list)
        self.active_round = server_round
        weights_results = []
        evidence_by_class: dict[int, list[ConceptEvidence]] = {}
        fit_uplink_bytes = 0

        for result in results:
            model_arrays = unpack_arrays(result.array_records["model"], self.model_keys)
            evidence = result.array_records["evidence"]
            concept_arrays = unpack_arrays(evidence, EVIDENCE_KEYS) if evidence else []
            fit_uplink_bytes += sum(array.nbytes for array in model_arrays + concept_arrays)
            num_examples = int(result.metric_records["metrics"]["num_examples"])
            weights_results.append((model_arrays, self._model_weight(num_examples, concept_arrays)))
            if not self.use_global_prototypes:
                self._perturb_prototypes(concept_arrays, result.metric_records["metrics"]["partition_id"])
                self._collect_evidence(concept_arrays, evidence_by_class)

        fit_started_at = self.fit_round_started_at.pop(server_round, None)
        fit_seconds = 0.0 if fit_started_at is None else time.perf_counter() - fit_started_at
        fit_downlink_bytes = self.fit_downlink_bytes_by_round.pop(server_round, 0)
        self.cumulative_fit_seconds += fit_seconds
        self.cumulative_uplink_bytes += fit_uplink_bytes
        aggregation_started = time.perf_counter()
        if self.settings.aggregate_model and any(weight > 0 for _, weight in weights_results):
            next_arrays = self._aggregate_weighted(weights_results)
            if self.freeze_encoder_after_stage1 and self._stage_for_round(server_round) > 0:
                for index, key in enumerate(self.model_keys):
                    if key.startswith("encoder."):
                        next_arrays[index] = self.current_model_arrays[index]
            self.current_model_arrays = next_arrays
            self.current_model = pack_arrays(self.model_keys, self.current_model_arrays)
        model_seconds = time.perf_counter() - aggregation_started
        memory_started = time.perf_counter()
        if results and self.settings.use_memory and self.settings.memory_aggregation != "none" and not self.use_global_prototypes:
            self._update_memory(evidence_by_class)

        stage = self._stage_for_round(server_round)
        metrics = self._weighted_metrics(results)
        metrics.update({
            "stage": stage,
            "memory_size": len(self.memory),
            "new_classes": len(new_classes_for_stage(self.class_stages, stage)),
            "aggregation_failures": failures,
            "active_clients": sum(weight > 0 for _, weight in weights_results),
            "model_aggregation_seconds": model_seconds,
            "memory_update_seconds": time.perf_counter() - memory_started,
            "fit_seconds": fit_seconds,
            "fit_downlink_bytes": fit_downlink_bytes,
            "fit_uplink_bytes": fit_uplink_bytes,
            "fit_comm_bytes": fit_downlink_bytes + fit_uplink_bytes,
            "model_payload_bytes": record_nbytes(self.current_model),
            "memory_payload_bytes": sum(array.nbytes for array in self._memory_ndarrays()),
            "cumulative_fit_seconds": self.cumulative_fit_seconds,
            "cumulative_downlink_bytes": self.cumulative_downlink_bytes,
            "cumulative_uplink_bytes": self.cumulative_uplink_bytes,
            "cumulative_comm_bytes": self.cumulative_downlink_bytes + self.cumulative_uplink_bytes,
        })
        return (self.current_model if results else None), MetricRecord(metrics)

    def _perturb_prototypes(self, arrays, partition):
        if self.noise_seed is None or partition != self.noise_seed % self.min_available_clients or not arrays:
            return
        rng = np.random.default_rng(self.noise_seed + 11939 * self.active_round)
        vectors = arrays[1]
        rms = np.sqrt(np.mean(vectors ** 2, axis=1, keepdims=True))
        arrays[1] = (vectors + rng.normal(size=vectors.shape) * rms * 0.1).astype(np.float32)

    def _ncm_arrays(self):
        ids = np.array(sorted(self.ncm_memory), dtype=np.int64)
        prototypes = np.array([self.ncm_memory[c] for c in ids], dtype=np.float32).reshape(-1, self.embedding_dim)
        return ids, prototypes

    def configure_reextract(self, server_round: int, train_replies: list[Message], previous_model: ArrayRecord) -> tuple[list[Message], int]:
        encoder = ArrayRecord({key: self.current_model[key] for key in self.model_keys if key.startswith("encoder.")})
        content = RecordDict({
            "encoder": encoder,
            "config": ConfigRecord({"stage": self._stage_for_round(server_round)}),
        })
        previous_bytes = 0
        if self.diagnostics or self.same_record_drift:
            previous_encoder = ArrayRecord({key: previous_model[key] for key in encoder})
            content["previous-encoder"] = previous_encoder
            previous_bytes = record_nbytes(previous_encoder)
        active_replies = sorted(
            (r for r in train_replies if r.content.metric_records["metrics"]["num_examples"] > 0),
            key=lambda r: int(r.content.metric_records["metrics"]["num_examples"]),
            reverse=True,
        )
        messages = [
            Message(content, reply.metadata.src_node_id, "query.reextract", group_id=str(server_round))
            for reply in active_replies
        ]
        return messages, (record_nbytes(encoder) + previous_bytes) * len(messages)

    def aggregate_reextract(
        self, train_replies: list[Message], replies: list[Message], downlink_bytes: int,
        started: float, fit_metrics: MetricRecord,
    ) -> None:
        by_node = {}
        uplink_bytes = 0
        for reply in replies:
            node = reply.metadata.src_node_id
            if reply.has_error():
                raise RuntimeError(f"Prototype re-extraction failed on client {node}: {reply.error.reason}")
            if node in by_node:
                raise RuntimeError(f"Duplicate prototype re-extraction reply from client {node}")
            record = reply.content.array_records["prototypes"]
            before = reply.content.array_records.get("previous-prototypes")
            by_node[node] = (unpack_arrays(record, PROTOTYPE_KEYS), None if before is None else before["prototypes"].numpy())
            uplink_bytes += record_nbytes(record) + (0 if before is None else record_nbytes(before))

        evidence_by_class: dict[int, list[ConceptEvidence]] = {}
        # Match the order of local aggregation even if query replies arrive in another order.
        fit_by_partition = sorted(train_replies, key=lambda reply: reply.content.metric_records["metrics"]["partition_id"])
        for fit_reply in fit_by_partition:
            num_examples = fit_reply.content.metric_records["metrics"]["num_examples"]
            if num_examples == 0:
                continue
            node = fit_reply.metadata.src_node_id
            if node not in by_node:
                raise RuntimeError(f"Missing prototype re-extraction reply from client {node}")
            (classes, prototypes, supports), before = by_node.pop(node)
            if self.use_ncm_control:
                local = [classes, prototypes, supports, np.zeros(len(classes)), np.zeros(len(classes))]
            else:
                local = unpack_arrays(fit_reply.content.array_records["evidence"], EVIDENCE_KEYS)
            if (
                len(classes) == 0
                or not np.array_equal(classes, local[0])
                or not np.array_equal(supports, local[2])
                or int(np.sum(supports)) != num_examples
                or prototypes.shape != local[1].shape
                or not np.isfinite(prototypes).all()
                or not np.isfinite(local[1]).all()
            ):
                raise RuntimeError(f"Prototype re-extraction does not match the round's local evidence for client {node}")
            partition = fit_reply.content.metric_records["metrics"]["partition_id"]
            if self.noise_seed is not None:
                self._perturb_prototypes(local, partition)
                global_summary = [classes, prototypes]
                self._perturb_prototypes(global_summary, partition)
                prototypes = global_summary[1]
            self._collect_evidence(local, evidence_by_class, global_prototypes=prototypes, previous_prototypes=before)
        if by_node:
            raise RuntimeError("Received prototype re-extraction from clients outside the training cohort")
        memory_started = time.perf_counter()
        if self.use_ncm_control:
            for cls, evidence in evidence_by_class.items():
                self.ncm_memory[cls] = np.average([e.prototype for e in evidence], axis=0, weights=[e.support for e in evidence]).astype(np.float32)
        else:
            self._update_memory(evidence_by_class)

        elapsed = time.perf_counter() - started if replies else 0.0
        self.cumulative_reextract_seconds += elapsed
        self.cumulative_downlink_bytes += downlink_bytes
        self.cumulative_uplink_bytes += uplink_bytes
        fit_metrics.update({
            "memory_size": len(self.memory),
            "memory_payload_bytes": sum(array.nbytes for array in self._memory_ndarrays()),
            "memory_update_seconds": time.perf_counter() - memory_started,
            "reextract_clients": len(replies),
            "reextract_seconds": elapsed,
            "reextract_downlink_bytes": downlink_bytes,
            "reextract_uplink_bytes": uplink_bytes,
            "cumulative_reextract_seconds": self.cumulative_reextract_seconds,
            "cumulative_downlink_bytes": self.cumulative_downlink_bytes,
            "cumulative_uplink_bytes": self.cumulative_uplink_bytes,
            "cumulative_comm_bytes": self.cumulative_downlink_bytes + self.cumulative_uplink_bytes,
        })

    def _collect_evidence(
        self,
        concept_arrays: Sequence[np.ndarray],
        evidence_by_class: dict[int, list[ConceptEvidence]],
        *,
        global_prototypes: np.ndarray | None = None,
        previous_prototypes: np.ndarray | None = None,
    ) -> None:
        if len(concept_arrays) < 5:
            return

        class_ids = np.asarray(concept_arrays[0], dtype=np.int64)
        prototypes = np.asarray(concept_arrays[1], dtype=np.float32)
        supports = np.asarray(concept_arrays[2], dtype=np.float32)
        dispersions = np.asarray(concept_arrays[3], dtype=np.float32)
        uncertainties = np.asarray(concept_arrays[4], dtype=np.float32)

        for idx, class_id in enumerate(class_ids.tolist()):
            if idx >= len(prototypes) or idx >= len(supports):
                continue
            support = float(supports[idx])
            if support <= 0 or not np.isfinite(prototypes[idx]).all():
                continue
            evidence_by_class.setdefault(int(class_id), []).append(
                ConceptEvidence(
                    prototype=prototypes[idx].astype(np.float32, copy=False),
                    support=support,
                    dispersion=float(dispersions[idx]),
                    uncertainty=float(uncertainties[idx]),
                    global_prototype=None if global_prototypes is None else global_prototypes[idx],
                    previous_prototype=None if previous_prototypes is None else previous_prototypes[idx],
                )
            )

    def _model_weight(self, num_examples: int, concept_arrays: Sequence[np.ndarray]) -> float:
        if self.settings.model_aggregation != "client-reliability" or len(concept_arrays) < 5:
            return float(num_examples)

        supports = np.asarray(concept_arrays[2], dtype=np.float32)
        dispersions = np.asarray(concept_arrays[3], dtype=np.float32)
        uncertainties = np.asarray(concept_arrays[4], dtype=np.float32)
        if len(supports) == 0:
            return float(num_examples)

        support = float(np.sum(np.maximum(supports, 1.0)))
        uncertainty = float(np.mean(np.clip(uncertainties, 0.0, 1.0)))
        dispersion = float(np.mean(np.maximum(dispersions, 0.0)))
        score = support * max(1e-6, 1.0 - uncertainty) / (self.raca_epsilon + dispersion)
        return float(score if np.isfinite(score) and score > 0 else num_examples)

    @staticmethod
    def _aggregate_weighted(weights_results: list[tuple[list[np.ndarray], float]]) -> list[np.ndarray]:
        total_weight = float(sum(max(weight, 0.0) for _, weight in weights_results))
        if total_weight <= 0:
            total_weight = float(len(weights_results))
            weights_results = [(arrays, 1.0) for arrays, _ in weights_results]

        weighted_arrays = [(arrays, max(weight, 0.0) / total_weight) for arrays, weight in weights_results]
        aggregated: list[np.ndarray] = []
        for param_idx in range(len(weights_results[0][0])):
            weighted_param = sum(arrays[param_idx] * weight for arrays, weight in weighted_arrays)
            aggregated.append(weighted_param)
        return aggregated

    def _update_memory(self, evidence_by_class: dict[int, list[ConceptEvidence]]) -> None:
        for state in self.memory.values():
            state["age"] = float(state["age"]) + 1.0

        # Snapshot prototypes before the update to estimate embedding drift.
        old_prototypes: dict[int, np.ndarray] = {
            int(c): np.array(state["prototype"], dtype=np.float32, copy=True)
            for c, state in self.memory.items()
        }

        observed = [c for c, ev in evidence_by_class.items() if ev]
        for class_id in observed:
            evidences = evidence_by_class[class_id]
            if self.settings.memory_aggregation == "simple":
                self._update_memory_simple(class_id, evidences)
            elif self.settings.memory_aggregation == "raca":
                self._update_memory_raca(class_id, evidences)
            elif self.settings.memory_aggregation == "fedprok":
                base_eta = self.memory_eta
                new = new_classes_for_stage(self.class_stages, self._stage_for_round(self.active_round))
                self.memory_eta = 1.0 if class_id in new else 0.5
                self._update_memory_simple(class_id, evidences)
                self.memory_eta = base_eta

        if self.use_drift_compensation:
            self._compensate_prototype_drift(old_prototypes, observed, evidence_by_class)

    def _compensate_prototype_drift(
        self,
        old_prototypes: dict[int, np.ndarray],
        observed: Sequence[int],
        evidence_by_class: dict[int, list[ConceptEvidence]] | None = None,
    ) -> None:
        """Semantic drift compensation for stale prototypes.

        When the shared encoder evolves, prototypes of classes that were not
        observed in the current round become misaligned with the current latent
        space. We estimate the local drift field from the classes that were
        refreshed this round and apply a distance-weighted correction to the
        prototypes of the absent classes, following the semantic-drift-
        compensation principle adapted to the federated concept memory.
        """
        drift_vectors: list[np.ndarray] = []
        anchor_old: list[np.ndarray] = []
        if self.same_record_drift and evidence_by_class is not None:
            for class_id in observed:
                evidence = [
                    item for item in evidence_by_class[class_id]
                    if item.previous_prototype is not None and item.global_prototype is not None
                ]
                if not evidence:
                    continue
                weights = [item.support for item in evidence]
                before = np.average([item.previous_prototype for item in evidence], axis=0, weights=weights)
                after = np.average([item.global_prototype for item in evidence], axis=0, weights=weights)
                if np.isfinite(before).all() and np.isfinite(after).all():
                    drift_vectors.append(after - before)
                    anchor_old.append(before)
        else:
            anchors = [
                c for c in observed
                if c in old_prototypes and c in self.memory
            ]
            if not anchors:
                return
            for c in anchors:
                new_proto = np.array(self.memory[int(c)]["prototype"], dtype=np.float32)
                delta = new_proto - old_prototypes[int(c)]
                if np.isfinite(delta).all():
                    drift_vectors.append(delta)
                    anchor_old.append(old_prototypes[int(c)])
        if not drift_vectors:
            return

        drift_arr = np.stack(drift_vectors)
        anchor_arr = np.stack(anchor_old)
        tau = max(self.drift_tau, 1e-6)
        observed_set = set(int(c) for c in observed)

        for class_id, old_proto in old_prototypes.items():
            if int(class_id) in observed_set:
                continue
            distances = np.linalg.norm(anchor_arr - old_proto[None, :], axis=1)
            weights = np.exp(-(distances ** 2) / (2.0 * tau ** 2))
            weight_sum = float(np.sum(weights))
            if weight_sum <= 1e-12:
                continue
            estimated = np.sum(drift_arr * weights[:, None], axis=0) / weight_sum
            corrected = (old_proto + estimated).astype(np.float32)
            if np.isfinite(corrected).all():
                self.memory[int(class_id)]["prototype"] = corrected

    def _update_memory_simple(self, class_id: int, evidences: list[ConceptEvidence]) -> None:
        weights = np.array([max(e.support, 1.0) for e in evidences], dtype=np.float64)
        weights = weights / np.sum(weights)
        self._commit_memory_update(class_id, evidences, weights, reliability=float(np.sum(weights)))

    def _update_memory_raca(self, class_id: int, evidences: list[ConceptEvidence]) -> None:
        previous = self.memory.get(class_id)
        rhos: list[float] = []

        for evidence in evidences:
            if previous is None or not self.settings.use_temporal_weight:
                temporal = 1.0
            else:
                distance = float(np.linalg.norm(evidence.prototype - previous["prototype"]))
                temporal = float(np.exp(-self.raca_delta * distance))

            uncertainty_term = 1.0
            if self.settings.use_uncertainty_weight:
                uncertainty_term = max(1e-6, 1.0 - np.clip(evidence.uncertainty, 0.0, 1.0))

            compactness = 1.0
            if self.settings.use_dispersion_weight:
                compactness = self.raca_epsilon + max(evidence.dispersion, 0.0)

            rho = (
                (max(evidence.support, 1.0) ** self.raca_alpha)
                * (uncertainty_term ** self.raca_beta)
                / (compactness ** self.raca_gamma)
                * temporal
            )
            rhos.append(float(rho) if np.isfinite(rho) else 0.0)

        rho_sum = float(np.sum(rhos))
        if rho_sum <= 0:
            raw_weights = np.array([max(e.support, 1.0) for e in evidences], dtype=np.float64)
            weights = raw_weights / np.sum(raw_weights)
        else:
            weights = np.array(rhos, dtype=np.float64) / rho_sum

        self._commit_memory_update(class_id, evidences, weights, reliability=rho_sum)

    def _commit_memory_update(
        self,
        class_id: int,
        evidences: list[ConceptEvidence],
        weights: np.ndarray,
        reliability: float,
    ) -> None:
        previous = self.memory.get(class_id)
        # RACA scores use local evidence. The candidate uses the aligned vectors when present.
        prototypes = [e.prototype if e.global_prototype is None else e.global_prototype for e in evidences]
        candidate = np.sum(
            np.stack(prototypes) * weights[:, None],
            axis=0,
        ).astype(np.float32)
        dispersion = float(np.sum([e.dispersion * w for e, w in zip(evidences, weights)]))
        uncertainty = float(np.sum([e.uncertainty * w for e, w in zip(evidences, weights)]))
        support = float(np.sum([e.support for e in evidences]))

        if previous is None:
            updated = candidate
            total_support = support
        else:
            eta = min(max(self.memory_eta, 0.0), 1.0)
            updated = ((1.0 - eta) * previous["prototype"] + eta * candidate).astype(np.float32)
            total_support = float(previous["support"]) + support

        self.memory[class_id] = {
            "prototype": updated,
            "support": total_support,
            "dispersion": dispersion,
            "uncertainty": uncertainty,
            "reliability": reliability,
            "age": 0.0,
        }

        if self.diagnostics:
            event = {
                "round": self.active_round, "class_id": class_id, "weights": weights.tolist(),
                "supports": [e.support for e in evidences], "dispersion": [e.dispersion for e in evidences],
                "entropy": [e.uncertainty for e in evidences],
                "local_prototypes": [e.prototype.tolist() for e in evidences],
                "global_prototypes": [e.global_prototype.tolist() for e in evidences if e.global_prototype is not None],
                "previous_prototypes": [e.previous_prototype.tolist() for e in evidences if e.previous_prototype is not None],
                "memory_before": None if previous is None else previous["prototype"].tolist(),
                "memory_after": updated.tolist(), "candidate": candidate.tolist(),
            }
            print("FEDACM_EVIDENCE " + json.dumps(event, allow_nan=False), flush=True)

    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]) -> MetricRecord:
        results, failures = self._successful_replies(replies)
        metrics = self._weighted_metrics(results)
        evaluate_started_at = self.evaluate_round_started_at.pop(server_round, None)
        evaluate_seconds = 0.0 if evaluate_started_at is None else time.perf_counter() - evaluate_started_at
        evaluate_downlink_bytes = self.evaluate_downlink_bytes_by_round.pop(server_round, 0)
        self.cumulative_evaluate_seconds += float(evaluate_seconds)

        stage = self._stage_for_round(server_round)
        forgetting_values: list[float] = []
        for class_id in known_classes_until_stage(self.class_stages, stage):
            key = f"f1_class_{class_id}"
            if key not in metrics:
                continue
            current = float(metrics[key])
            best = self.best_f1_by_class.get(class_id, current)
            best = max(best, current)
            self.best_f1_by_class[class_id] = best
            forgetting_values.append(max(0.0, best - current))

        metrics["stage"] = int(stage)
        metrics["memory_size"] = int(len(self.memory))
        metrics["mean_forgetting"] = float(np.mean(forgetting_values)) if forgetting_values else 0.0
        metrics["known_classes"] = int(len(known_classes_until_stage(self.class_stages, stage)))
        metrics["evaluation_failures"] = failures
        metrics["evaluate_seconds"] = float(evaluate_seconds)
        metrics["evaluate_downlink_bytes"] = int(evaluate_downlink_bytes)
        metrics["cumulative_evaluate_seconds"] = float(self.cumulative_evaluate_seconds)
        metrics["cumulative_downlink_bytes"] = int(self.cumulative_downlink_bytes)
        metrics["cumulative_uplink_bytes"] = int(self.cumulative_uplink_bytes)
        metrics["cumulative_comm_bytes"] = int(self.cumulative_downlink_bytes + self.cumulative_uplink_bytes)

        self._inject_centralized_metrics(metrics, stage, results)
        return MetricRecord(metrics)

    def _inject_centralized_metrics(self, metrics: dict, stage: int, results: list[RecordDict]) -> None:
        if self.centralized_eval_fn is None:
            return
        known = known_classes_until_stage(self.class_stages, stage)
        new = new_classes_for_stage(self.class_stages, stage)
        if self.settings.method == "local-finetuning":
            matrices = [r.metric_records["metrics"].get("confusion") for r in results]
            matrices = [m for m in matrices if m is not None]
            if not matrices:
                return
            confusion = np.sum(matrices, axis=0).reshape(self.num_classes, self.num_classes)
            cen = self._metrics_from_confusion(confusion, known, new)
        else:
            memory = self._memory_ndarrays()
            cen = self.centralized_eval_fn(stage, self.current_model_arrays, memory[0], memory[1], self.settings.inference_mode)
        self._store_central(metrics, cen, known, "cen", self.best_cen_f1_by_class)
        if self.use_ncm_control:
            classes, prototypes = self._ncm_arrays()
            alternative = self.centralized_eval_fn(stage, self.current_model_arrays, classes, prototypes, "prototype")
            self._store_central(metrics, alternative, known, "cen_ncm", self.best_alternative_f1)
        elif self.capture_head:
            alternative = self.centralized_eval_fn(stage, self.current_model_arrays, memory[0], memory[1], "softmax")
            self._store_central(metrics, alternative, known, "cen_head", self.best_alternative_f1)

    @staticmethod
    def _store_central(metrics, source, known, prefix, best):
        if not source:
            return
        for key, value in source.items():
            metrics[f"{prefix}_{key}"] = value
        forgetting = []
        for cls in known:
            score = float(source[f"f1_class_{cls}"])
            best[cls] = max(score, best.get(cls, score))
            forgetting.append(best[cls] - score)
        metrics[f"{prefix}_mean_forgetting"] = float(np.mean(forgetting))

    @staticmethod
    def _metrics_from_confusion(matrix, known, new):
        diagonal = np.diag(matrix)
        true, predicted = matrix.sum(1), matrix.sum(0)
        recall = diagonal / np.maximum(true, 1)
        precision = diagonal / np.maximum(predicted, 1)
        f1 = 2 * diagonal / np.maximum(true + predicted, 1)
        seen = list(known)
        result = {
            "accuracy": float(diagonal.sum() / matrix.sum()),
            "macro_f1": float(np.mean(f1[seen])),
            "weighted_f1": float(np.average(f1[seen], weights=true[seen])),
            "macro_precision": float(np.mean(precision[seen])),
            "macro_recall": float(np.mean(recall[seen])),
            "confusion": matrix.ravel().tolist(),
        }
        if new:
            result["new_class_f1"] = float(np.mean(f1[list(new)]))
        old = [cls for cls in seen if cls not in new]
        if old:
            result["old_class_f1"] = float(np.mean(f1[old]))
        for cls in seen:
            result[f"f1_class_{cls}"] = float(f1[cls])
            result[f"recall_class_{cls}"] = float(recall[cls])
            result[f"support_class_{cls}"] = int(true[cls])
        return result
