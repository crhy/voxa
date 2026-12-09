"""The card gauge must not hammer an idle GPU forever (crhy/voxa#134).

GpuPollPolicy is the cadence decision behind the status-bar gauge. The gauge
samples with ``nvidia-smi``/``rocm-smi`` — a forked process that touches the card —
so an idle single-GPU machine must not be probed every 2 s forever.
"""

from __future__ import annotations

from voxa.hardware import (
    GPU_POLL_IDLE_SECONDS,
    GPU_POLL_INTERVAL_SECONDS,
    GpuPollPolicy,
    GpuUsage,
)


def _usage(util: float) -> GpuUsage:
    return GpuUsage(utilization_percent=util, memory_used_gb=4.0, memory_total_gb=12.0)


def test_busy_card_keeps_the_fast_cadence():
    policy = GpuPollPolicy()
    for _ in range(10):
        assert policy.next_delay(_usage(35.0)) == GPU_POLL_INTERVAL_SECONDS


def test_a_failed_probe_keeps_the_fast_cadence_so_the_gauge_recovers():
    policy = GpuPollPolicy()
    assert policy.next_delay(None) == GPU_POLL_INTERVAL_SECONDS


def test_an_idle_card_backs_off_after_a_run_of_idle_reads():
    policy = GpuPollPolicy(fast=2.0, slow=10.0, idle_after=3)
    delays = [policy.next_delay(_usage(0.0)) for _ in range(6)]
    # First (idle_after - 1) idle reads still probe fast; from the idle_after-th on, slow.
    assert delays == [2.0, 2.0, 10.0, 10.0, 10.0, 10.0]


def test_one_busy_read_resets_the_backoff_to_fast():
    policy = GpuPollPolicy(fast=2.0, slow=10.0, idle_after=3)
    policy.next_delay(_usage(0.0))
    policy.next_delay(_usage(0.0))  # two idle reads: still primed, next would be slow
    assert policy.next_delay(_usage(40.0)) == 2.0  # busy again: fast at once
    # ...and the idle counter restarts from zero.
    assert [policy.next_delay(_usage(0.0)) for _ in range(3)] == [2.0, 2.0, 10.0]


def test_default_policy_backs_off_to_the_slower_cadence():
    policy = GpuPollPolicy()
    for _ in range(4):
        assert policy.next_delay(_usage(0.0)) in (GPU_POLL_INTERVAL_SECONDS, GPU_POLL_IDLE_SECONDS)
    assert policy.next_delay(_usage(0.0)) == GPU_POLL_IDLE_SECONDS
