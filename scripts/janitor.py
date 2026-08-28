#!/usr/bin/env python3
"""TTL reaper. Runs hourly as a CronJob inside the cluster (see
infra/terraform/modules/janitor). Deletes any Kubernetes object labelled
`ttl=<hours>` whose creation timestamp + ttl has passed. This is the
backstop for forgotten resources from a debugging session -- it does NOT
replace scaling node pools to zero, which is the primary cost control.

Pure stdlib + `kubernetes` client -- no shell-out to kubectl (avoids parsing
its text output).
"""
from __future__ import annotations

import datetime
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s janitor %(levelname)s %(message)s")
log = logging.getLogger("janitor")


def parse_ttl_hours(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_expired(created_at: datetime.datetime, ttl_hours: float, now: datetime.datetime) -> bool:
    return now >= created_at + datetime.timedelta(hours=ttl_hours)


def reap(namespace: str = "default", dry_run: bool = False) -> int:
    """Returns the number of objects deleted (or that WOULD be deleted, if
    dry_run). Deliberately scoped to Pods and PersistentVolumeClaims --
    the two object kinds a debugging session is most likely to leak.
    """
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()  # local/dev use

    core = client.CoreV1Api()
    now = datetime.datetime.now(datetime.timezone.utc)
    n_deleted = 0

    for pod in core.list_namespaced_pod(namespace, label_selector="project=mitosis").items:
        ttl_raw = pod.metadata.labels.get("ttl") if pod.metadata.labels else None
        ttl_hours = parse_ttl_hours(ttl_raw)
        if ttl_hours is None:
            continue
        created = pod.metadata.creation_timestamp
        if is_expired(created, ttl_hours, now):
            log.info("pod %s/%s past ttl=%sh (created %s)", namespace, pod.metadata.name, ttl_hours, created)
            if not dry_run:
                core.delete_namespaced_pod(pod.metadata.name, namespace)
            n_deleted += 1

    for pvc in core.list_namespaced_persistent_volume_claim(namespace, label_selector="project=mitosis").items:
        ttl_raw = pvc.metadata.labels.get("ttl") if pvc.metadata.labels else None
        ttl_hours = parse_ttl_hours(ttl_raw)
        if ttl_hours is None:
            continue
        created = pvc.metadata.creation_timestamp
        if is_expired(created, ttl_hours, now):
            log.info("pvc %s/%s past ttl=%sh (created %s)", namespace, pvc.metadata.name, ttl_hours, created)
            if not dry_run:
                core.delete_namespaced_persistent_volume_claim(pvc.metadata.name, namespace)
            n_deleted += 1

    return n_deleted


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    n = reap(dry_run=dry)
    log.info("reaped %d object(s)%s", n, " (dry run)" if dry else "")
