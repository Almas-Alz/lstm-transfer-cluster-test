"""Remove old run groups from the Pushgateway (it never forgets metrics by itself).

    python -m lab_telemetry.cleanup --gateway http://pushgateway:9091 [--finished-ttl 6h] [--stale-ttl 24h]
                                    [--job lab_training] [--dry-run] [--loop 300]

* finished / failed runs: deleted ``--finished-ttl`` after they ended (the dashboard shows recent results);
* "running" runs whose training loop has not reported for ``--stale-ttl`` (process killed, node lost,
  kernel died without finish()): deleted as lost.
Run it from cron or as the ``cleanup`` service of monitoring/docker-compose.yml.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import urllib.request

from .backends import PushgatewayBackend

log = logging.getLogger("lab_telemetry.cleanup")


def parse_duration(s: str) -> float:
    s = str(s).strip().lower()
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if s and s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s)


def _value(group: dict, metric: str) -> float | None:
    fam = group.get(metric)
    if not fam or not fam.get("metrics"):
        return None
    try:
        return float(fam["metrics"][0]["value"])
    except (KeyError, ValueError, TypeError):
        return None


def list_groups(gateway: str, timeout: float = 5.0, headers: dict | None = None) -> list[dict]:
    req = urllib.request.Request(gateway.rstrip("/") + "/api/v1/metrics", headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data.get("data", [])


def plan(groups: list[dict], job: str, finished_ttl: float, stale_ttl: float, now: float | None = None) -> list[dict]:
    """Which groups to delete and why (pure function, used by tests)."""
    now = now or time.time()
    out = []
    for g in groups:
        labels = g.get("labels", {})
        if labels.get("job") != job or "run_id" not in labels:
            continue
        info = (g.get("lab_training_info") or {}).get("metrics") or [{}]
        status = info[0].get("labels", {}).get("status", "unknown")
        push_t = _value(g, "push_time_seconds")
        hb = _value(g, "lab_training_heartbeat_timestamp_seconds") or push_t
        end_t = _value(g, "lab_training_end_time_seconds") or push_t
        reason = None
        if status in ("finished", "failed") and end_t and now - end_t > finished_ttl:
            reason = f"{status} {(now - end_t) / 3600:.1f} h ago"
        elif status not in ("finished", "failed") and hb and now - hb > stale_ttl:
            reason = f"no heartbeat for {(now - hb) / 3600:.1f} h (lost run)"
        if reason:
            out.append({"run_id": labels["run_id"], "status": status, "reason": reason})
    return out


def cleanup_once(gateway: str, job: str = "lab_training", finished_ttl: float = 6 * 3600,
                 stale_ttl: float = 24 * 3600, dry_run: bool = False, username=None, password=None) -> list[dict]:
    pg = PushgatewayBackend(gateway, job=job, username=username, password=password)
    todo = plan(list_groups(gateway, headers={k: v for k, v in pg.headers.items() if k == "Authorization"}),
                job, finished_ttl, stale_ttl)
    for t in todo:
        log.info("%s %s (%s): %s", "would delete" if dry_run else "delete", t["run_id"], t["status"], t["reason"])
        if not dry_run:
            pg._request("DELETE", pg.group_url(t["run_id"]))
    return todo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gateway", required=True)
    ap.add_argument("--job", default="lab_training")
    ap.add_argument("--finished-ttl", default="6h")
    ap.add_argument("--stale-ttl", default="24h")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--loop", type=float, default=0, help="repeat every N seconds (0 = once)")
    ap.add_argument("--username")
    ap.add_argument("--password")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    while True:
        try:
            todo = cleanup_once(a.gateway, a.job, parse_duration(a.finished_ttl), parse_duration(a.stale_ttl),
                                a.dry_run, a.username, a.password)
            log.info("checked: %d group(s) %s", len(todo), "to delete" if a.dry_run else "deleted")
        except Exception as e:
            log.warning("cleanup failed: %s", e)
        if not a.loop:
            break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
