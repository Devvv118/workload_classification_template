"""
observability/metrics.py

Centralised observability for the IO Workload Platform.

Exports:
  - Prometheus metrics (counters, gauges, histograms)
  - Structured logging helpers
  - Model drift detection signals
  - MAPE loop KPI tracking (Monitor → Analyse → Plan → Execute)
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from prometheus_client import (
    Counter, Gauge, Histogram, Summary,
    CollectorRegistry, generate_latest,
    CONTENT_TYPE_LATEST,
)

logger = logging.getLogger(__name__)


#  Registry 

REGISTRY = CollectorRegistry()


def _counter(name: str, doc: str, labels: list[str] | None = None) -> Counter:
    return Counter(name, doc, labels or [], registry=REGISTRY)


def _gauge(name: str, doc: str, labels: list[str] | None = None) -> Gauge:
    return Gauge(name, doc, labels or [], registry=REGISTRY)


def _histogram(name: str, doc: str, labels: list[str] | None = None,
               buckets=None) -> Histogram:
    kwargs = {"registry": REGISTRY, "labelnames": labels or []}
    if buckets:
        kwargs["buckets"] = buckets
    return Histogram(name, doc, **kwargs)


#  Platform Metrics 

class PlatformMetrics:
    """
    All Prometheus metrics for the IO Workload Platform.
    Instantiate once and share across components.
    """

    def __init__(self) -> None:
        prefix = "io_platform"

        #  Ingestion 
        self.telemetry_events_total = _counter(
            f"{prefix}_telemetry_events_total",
            "Total telemetry events ingested",
            ["node_id"],
        )
        self.telemetry_lag_seconds = _gauge(
            f"{prefix}_telemetry_lag_seconds",
            "Kafka consumer lag in seconds",
            ["topic"],
        )

        #  Classification 
        self.classifications_total = _counter(
            f"{prefix}_classifications_total",
            "Total workload classifications",
            ["predicted_class", "confidence_bucket"],
        )
        self.classification_confidence = _histogram(
            f"{prefix}_classification_confidence",
            "Distribution of classification confidence scores",
            buckets=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
        )

        #  Hotspot Detection 
        self.hotspot_events_total = _counter(
            f"{prefix}_hotspot_events_total",
            "Total hotspot events detected",
            ["severity", "detection_method"],
        )
        self.active_hotspots = _gauge(
            f"{prefix}_active_hotspots",
            "Currently active hotspot volumes",
        )
        self.hotspot_detection_latency = _histogram(
            f"{prefix}_hotspot_detection_latency_seconds",
            "Time from metric ingestion to hotspot detection",
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        )

        #  Rebalancing 
        self.rebalance_actions_total = _counter(
            f"{prefix}_rebalance_actions_total",
            "Total rebalance actions emitted",
            ["action_type", "status"],
        )
        self.active_moves = _gauge(
            f"{prefix}_active_moves",
            "Currently in-flight data moves",
        )
        self.move_throughput_gbps = _gauge(
            f"{prefix}_move_throughput_gbps",
            "Current migration throughput in GB/s",
        )
        self.rollback_rate = _gauge(
            f"{prefix}_rollback_rate",
            "Rolling rollback rate (moves rolled back / total moves)",
        )

        #  SLO Compliance 
        self.slo_breaches_total = _counter(
            f"{prefix}_slo_breaches_total",
            "Total SLO breaches observed",
            ["slo_type"],
        )
        self.node_utilization_pct = _gauge(
            f"{prefix}_node_utilization_pct",
            "Current utilization percent per node",
            ["node_id"],
        )
        self.p99_latency_us = _gauge(
            f"{prefix}_p99_latency_us",
            "Current p99 latency in microseconds",
            ["volume_id"],
        )

        #  Model Health 
        self.model_prediction_drift = _gauge(
            f"{prefix}_model_prediction_drift",
            "KL-divergence between training and production prediction distribution",
            ["model_name"],
        )
        self.model_inference_latency = _histogram(
            f"{prefix}_model_inference_latency_seconds",
            "Model inference latency",
            ["model_name"],
            buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5],
        )

        #  Capacity Forecasting 
        self.volumes_critical_capacity = _gauge(
            f"{prefix}_volumes_critical_capacity",
            "Number of volumes with < 10 days to fill",
        )
        self.volumes_warning_capacity = _gauge(
            f"{prefix}_volumes_warning_capacity",
            "Number of volumes with 10-30 days to fill",
        )

    def export(self) -> bytes:
        return generate_latest(REGISTRY)


#  Model Drift Detector 

class ModelDriftDetector:
    """
    Detects distribution shift between training-time predictions
    and live production predictions using KL-divergence.

    If drift exceeds threshold, signals that model retraining is needed.
    """

    def __init__(
        self,
        classes: list[str],
        reference_distribution: dict[str, float] | None = None,
        window_size: int = 1000,
        drift_threshold: float = 0.1,
    ) -> None:
        self.classes = classes
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        self._window: deque[str] = deque(maxlen=window_size)
        self._reference = reference_distribution  # from training set label distribution

    def record_prediction(self, predicted_class: str) -> None:
        self._window.append(predicted_class)

    def compute_kl_divergence(self) -> float:
        """KL(production || reference). Returns 0 if no reference set."""
        if not self._reference or len(self._window) < 50:
            return 0.0

        import numpy as np
        counts = {c: 0 for c in self.classes}
        for pred in self._window:
            if pred in counts:
                counts[pred] += 1

        total = max(sum(counts.values()), 1)
        prod_dist = {c: (counts[c] + 1e-9) / (total + len(self.classes) * 1e-9)
                     for c in self.classes}

        ref_total = sum(self._reference.values())
        ref_dist = {c: self._reference.get(c, 1e-9) / ref_total
                    for c in self.classes}

        kl = sum(
            prod_dist[c] * np.log(prod_dist[c] / ref_dist[c])
            for c in self.classes
        )
        return float(kl)

    def is_drifted(self) -> bool:
        return self.compute_kl_divergence() > self.drift_threshold


#  Structured Logger 

class AuditLogger:
    """
    Writes structured audit events to the io.audit.log Kafka topic.
    All control-plane decisions are logged for compliance and post-mortems.
    """

    def __init__(self, publisher=None) -> None:
        self._publisher = publisher
        self._local_logger = logging.getLogger("audit")

    def log(self, event_type: str, payload: dict) -> None:
        import json
        from datetime import datetime, timezone
        event = {
            "event_type": event_type,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        self._local_logger.info("AUDIT %s: %s", event_type, json.dumps(event))

        if self._publisher:
            try:
                self._publisher.publish_raw(
                    topic="io.audit.log",
                    key=event_type,
                    value=json.dumps(event),
                )
            except Exception as exc:
                self._local_logger.error("Failed to publish audit event: %s", exc)


#  Singleton 

platform_metrics = PlatformMetrics()
