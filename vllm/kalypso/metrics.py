# SPDX-License-Identifier: Apache-2.0
"""Pipeline scheduler metrics exposed by the API server's /metrics endpoint.

Labels identify pipeline stages, never query or task IDs. Counters include all
queries since server startup. Gauges sum concurrent pipeline executions.
"""

import time
from functools import lru_cache

from prometheus_client import REGISTRY, Counter, Gauge, Histogram


class SchedulerMetrics:
    def __init__(self, registry=REGISTRY):
        self.info = Gauge(
            "kalypso:scheduler_info",
            "Scheduler task instrumentation is enabled.",
            registry=registry,
            multiprocess_mode="livemax",
        )
        self.info.set(1)
        self.transport_retries = Counter(
            "kalypso:remote_transport_retries",
            "Additional remote inference attempts after transport failures.",
            ["endpoint", "error"],
            registry=registry,
        )
        self.transport_failures = Counter(
            "kalypso:remote_transport_failures",
            "Remote inference calls failing with a transport error after retry policy.",
            ["endpoint", "error"],
            registry=registry,
        )
        labels = ["stage"]

        def counter(name, help_text):
            return Counter(f"kalypso:{name}", help_text, labels, registry=registry)

        def gauge(name, help_text):
            return Gauge(
                f"kalypso:{name}",
                help_text,
                labels,
                registry=registry,
                multiprocess_mode="livesum",
            )

        self.started = counter("tasks_started", "Task attempts admitted for execution.")
        self.completed = counter(
            "tasks_completed",
            "Stage tasks completed without retry, including filtered tasks.",
        )
        self.retries = counter(
            "task_retries", "Task attempts requeued after RetryTaskResult."
        )
        self.failed = counter("tasks_failed", "Task attempts that raised an exception.")
        self.cancelled = counter(
            "tasks_cancelled", "Started attempts abandoned at pipeline exit."
        )
        self.forced = counter(
            "forced_admissions", "Task attempts admitted beyond stage budget."
        )
        self.queued = gauge("tasks_queued", "Tasks waiting in pipeline stage queues.")
        self.running = gauge(
            "tasks_running", "Admitted task attempts awaiting scheduler completion."
        )
        self.deferred = gauge(
            "deferred_parents", "Completed parents retaining budget for children."
        )
        self.deferred_bytes = gauge(
            "deferred_budget_bytes", "Budget retained for deferred parents."
        )
        buckets = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 30, 60, 300, 1800)
        self.queue_wait = Histogram(
            "kalypso:task_queue_wait_seconds",
            "Queue wait per admitted task attempt.",
            labels,
            registry=registry,
            buckets=buckets,
        )
        self.duration = Histogram(
            "kalypso:task_execution_seconds",
            "Admitted attempt duration, including retries and failures.",
            labels,
            registry=registry,
            buckets=buckets,
        )


@lru_cache(maxsize=1)
def scheduler_metrics():
    return SchedulerMetrics()


class PipelineMetrics:
    """Track one pipeline's contribution, removing live gauges on every exit."""

    def __init__(self, stages, metrics=None):
        self.stages = stages
        self.metrics = metrics or scheduler_metrics()
        self.queued_at = {}
        self.started_at = {}
        self.live = {}
        for stage in stages:
            label = str(stage.stage_id)
            # Emit zero-valued counters before the first request finishes.
            for metric in (
                self.metrics.started,
                self.metrics.completed,
                self.metrics.retries,
                self.metrics.failed,
                self.metrics.cancelled,
                self.metrics.forced,
                self.metrics.queue_wait,
                self.metrics.duration,
            ):
                metric.labels(label)

    def enqueued(self, stage, task):
        self.queued_at[task.task_id] = time.monotonic()

    def started(self, stage, task, forced=False):
        now = time.monotonic()
        label = str(stage.stage_id)
        self.metrics.started.labels(label).inc()
        if forced:
            self.metrics.forced.labels(label).inc()
        queued = self.queued_at.pop(task.task_id, None)
        if queued is not None:
            self.metrics.queue_wait.labels(label).observe(now - queued)
        self.started_at[task.task_id] = (label, now)

    def finished(self, stage, task, outcome):
        label = str(stage.stage_id)
        getattr(self.metrics, outcome).labels(label).inc()
        started = self.started_at.pop(task.task_id, None)
        if started is not None:
            self.metrics.duration.labels(label).observe(time.monotonic() - started[1])

    def update(self, deferred_counts, deferred_bytes):
        for stage in self.stages:
            label = str(stage.stage_id)
            values = (
                len(stage.waiting_tasks),
                len(stage.running_tasks),
                deferred_counts.get(stage.stage_id, 0),
                deferred_bytes.get(stage.stage_id, 0),
            )
            previous = self.live.get(label, (0, 0, 0, 0))
            for metric, value, old in zip(self.gauges(), values, previous):
                metric.labels(label).inc(value - old)
            self.live[label] = values

    def gauges(self):
        return (
            self.metrics.queued,
            self.metrics.running,
            self.metrics.deferred,
            self.metrics.deferred_bytes,
        )

    def close(self):
        for label, _ in self.started_at.values():
            self.metrics.cancelled.labels(label).inc()
        self.started_at.clear()
        for label, values in self.live.items():
            for metric, value in zip(self.gauges(), values):
                metric.labels(label).dec(value)
        self.live.clear()
