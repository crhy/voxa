"""Task vaudit01 (audit A01): the backend lifecycle has one owner.

Every start/stop claims a lifecycle generation under the lock, and only the
newest claim may spawn or publish health. These tests drive the real
AiServerManager with deterministic barriers and fake processes: no engine is
launched, no GPU is read, no real process is killed, and every spawned fake is
accounted for and reaped. The audit's reproduction probes (docs/audits) showed
two concurrent starts launching twice and a stop during a probe still allowing
a late launch; these are the regression tests for that repaired behaviour.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

from voxa import hardware
from voxa.config import Settings
from voxa.hardware import GpuDevice
from voxa.server import (
    SERVER_FAILED,
    SERVER_IDLE,
    SERVER_READY,
    SERVER_STARTING,
    AiServerManager,
)

CARDS = [
    GpuDevice(
        index=0,
        vendor="nvidia",
        name="NVIDIA GeForce RTX 4070",
        total_vram_gb=16.0,
        used_vram_gb=15.8,
        utilization_percent=97.0,
        device_id="nvidia:0",
    ),
    GpuDevice(
        index=1,
        vendor="nvidia",
        name="NVIDIA GeForce RTX 3050 OEM",
        total_vram_gb=8.0,
        used_vram_gb=0.0,
        utilization_percent=0.0,
        device_id="nvidia:1",
    ),
]

JOIN_TIMEOUT = 5.0
READER_TIMEOUT = 0.5


class FakeProcess:
    def __init__(self, *, block: threading.Event | None = None) -> None:
        self.pid = 4242
        self.running = True
        self.terminate_called = False
        self.kill_called = False
        self.waited = False
        self._block = block

    def poll(self) -> int | None:
        return None if self.running else 0

    def terminate(self) -> None:
        self.terminate_called = True
        self.running = False

    def kill(self) -> None:
        self.kill_called = True
        self.running = False

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        if self._block is not None:
            self._block.wait(JOIN_TIMEOUT)
        return 0


class FakePopen:
    """Records every spawn so each process can be accounted for and reaped."""

    def __init__(
        self,
        *,
        spawn_error: Exception | None = None,
        gate: threading.Event | None = None,
        entered: threading.Event | None = None,
    ) -> None:
        self.spawned: list[FakeProcess] = []
        self.calls: list[tuple[list[str], dict[str, str] | None]] = []
        self.spawn_error = spawn_error
        self._gate = gate
        self._entered = entered

    def __call__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        stdout: object = subprocess.DEVNULL,
        stderr: object = subprocess.DEVNULL,
    ) -> FakeProcess:
        if self.spawn_error is not None:
            raise self.spawn_error
        self.calls.append((command, env))
        process = FakeProcess()
        self.spawned.append(process)
        if self._entered is not None:
            self._entered.set()
        if self._gate is not None:
            assert self._gate.wait(JOIN_TIMEOUT)
        return process


def _manager(
    settings: Settings,
    *,
    popen: FakePopen | None = None,
    probe=None,
    port_pid=None,
    uid=None,
    env=None,
    command=None,
    killed: list[int] | None = None,
    unload=None,
    fake_command: bool = True,
):
    """The real manager with every machine probe replaced: nothing is read, killed or started for real."""
    fake = popen or FakePopen()
    state = {"reachable": False, "killed": killed if killed is not None else []}

    def _stop(pid: int) -> bool:
        state["killed"].append(pid)
        state["reachable"] = False  # the port is free again for the engine she starts
        return True

    manager = AiServerManager(
        settings,
        popen=fake,
        is_reachable=probe or (lambda _url: state["reachable"]),
        flatpak=lambda: False,
        ollama_lookup=lambda: "ollama",
        port_pid=port_pid or (lambda _port: None),
        process_uid=uid or (lambda _pid: os.geteuid()),
        process_env=env or (lambda _pid: {}),
        process_command=command or (lambda _pid: []),
        gpu_index_of_pid=lambda _pid: None,
        stop_foreign=_stop,
    )
    if fake_command:
        manager._command = lambda _host, _port: (["fake-engine"], None)
    if unload is None:
        manager._unload_ollama_model = lambda backend="": None
    else:
        manager._unload_ollama_model = unload
    return manager, fake, state


def _two_cards(monkeypatch) -> None:
    monkeypatch.setattr(hardware, "detect_gpu_devices", lambda *args, **kwargs: CARDS)


def _ollama_settings() -> Settings:
    return Settings(ai_backend="ollama", ollama_url="http://127.0.0.1:11434")


def _wait_for(predicate, timeout: float = JOIN_TIMEOUT) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    return predicate()


def test_two_concurrent_starts_produce_at_most_one_owned_process() -> None:
    """The audit's headline race: two starts at once used to launch two engines."""
    barrier = threading.Barrier(2)

    def probe(_url: str) -> bool:
        barrier.wait(timeout=JOIN_TIMEOUT)
        return False

    fake = FakePopen()
    manager, _fake, _state = _manager(_ollama_settings(), popen=fake, probe=probe)

    results: list[bool] = []
    lock = threading.Lock()

    def run() -> None:
        value = manager.start()
        with lock:
            results.append(value)

    workers = [threading.Thread(target=run) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(JOIN_TIMEOUT)

    assert not any(worker.is_alive() for worker in workers)
    assert len(fake.spawned) == 1, "concurrent starts must produce at most one owned process"
    assert manager._process is fake.spawned[0]
    assert sorted(results) == [False, True], "only the owning start reports success"
    assert manager.health().status == SERVER_STARTING

    assert manager.stop() is True
    assert fake.spawned[0].terminate_called and fake.spawned[0].waited
    assert manager.health().status == SERVER_IDLE


def test_stop_during_the_reachability_probe_cancels_the_start() -> None:
    """A stop while a start is still probing must not allow a late launch."""
    entered, release = threading.Event(), threading.Event()

    def slow_probe(_url: str) -> bool:
        entered.set()
        assert release.wait(JOIN_TIMEOUT)
        return False

    fake = FakePopen()
    manager, _fake, _state = _manager(_ollama_settings(), popen=fake, probe=slow_probe)

    worker = threading.Thread(target=manager.start)
    worker.start()
    assert entered.wait(JOIN_TIMEOUT)

    assert manager.stop() is False  # nothing owned yet: the start was still probing
    release.set()
    worker.join(JOIN_TIMEOUT)

    assert not worker.is_alive()
    assert fake.spawned == [], "no late spawn after stop returned"
    assert manager._process is None
    assert manager.health().status == SERVER_IDLE


def test_stop_during_spawn_reaps_the_process_it_takes() -> None:
    """The spawn is atomic under the lock: a stop that arrives during it reaps the child."""
    spawned_gate, entered = threading.Event(), threading.Event()
    fake = FakePopen(gate=spawned_gate, entered=entered)
    manager, _fake, _state = _manager(_ollama_settings(), popen=fake)

    starter = threading.Thread(target=manager.start)
    starter.start()
    assert entered.wait(JOIN_TIMEOUT)  # the spawn is running, holding the lock

    stopper = threading.Thread(target=manager.stop)
    stopper.start()
    spawned_gate.set()

    starter.join(JOIN_TIMEOUT)
    stopper.join(JOIN_TIMEOUT)
    assert not starter.is_alive() and not stopper.is_alive()

    assert len(fake.spawned) == 1
    process = fake.spawned[0]
    assert process.terminate_called and process.waited, "the spawned process is accounted for and reaped"
    assert manager._process is None
    assert manager.health().status == SERVER_IDLE


def test_restart_during_termination_leaves_the_newer_engine_owned() -> None:
    """A restart while the old engine is terminating owns the new engine; the old stop's idle cannot land."""
    block = threading.Event()
    old_process = FakeProcess(block=block)
    fake = FakePopen()
    manager, _fake, _state = _manager(_ollama_settings(), popen=fake)
    manager._process = old_process
    manager._owned_backend = "ollama"

    stopper = threading.Thread(target=manager.stop)
    stopper.start()
    assert _wait_for(lambda: old_process.waited), "the stop is blocked terminating the old engine"

    assert manager.restart() is True
    new_process = fake.spawned[0]
    assert manager._process is new_process
    assert manager.health().status == SERVER_STARTING

    block.set()
    stopper.join(JOIN_TIMEOUT)
    assert not stopper.is_alive()

    assert old_process.terminate_called and old_process.waited
    assert manager._process is new_process, "the stale stop did not clear the newer engine"
    assert manager.health().status == SERVER_STARTING, "the stale stop did not overwrite the newer health"


def test_stop_during_termination_does_not_kill_a_newer_engine() -> None:
    """A stop blocked unloading the old engine must not claim the engine a newer start owns."""
    unload_block, unload_released = threading.Event(), threading.Event()
    unloads: list[str] = []

    def unload(backend: str = "") -> None:
        unloads.append(backend)
        unload_block.set()
        assert unload_released.wait(JOIN_TIMEOUT)

    old_process = FakeProcess()
    fake = FakePopen()
    manager, _fake, _state = _manager(_ollama_settings(), popen=fake, unload=unload)
    manager._process = old_process
    manager._owned_backend = "ollama"

    stopper = threading.Thread(target=manager.stop)
    stopper.start()
    assert unload_block.wait(JOIN_TIMEOUT)

    manager.settings.ai_backend = "llamacpp"  # switched under the stopping engine
    assert manager.start() is True
    new_process = fake.spawned[0]
    assert manager._process is new_process
    assert manager.health().status == SERVER_STARTING

    unload_released.set()
    stopper.join(JOIN_TIMEOUT)
    assert not stopper.is_alive()

    assert unloads == ["ollama"], "the stopped engine is unloaded by name, not the switched backend"
    assert old_process.terminate_called and old_process.waited
    assert manager._process is new_process
    assert manager.health().status == SERVER_STARTING


def test_health_readers_do_not_block_while_operations_are_slow() -> None:
    """GTK and health readers keep answering while a probe or a termination is slow."""
    entered, release = threading.Event(), threading.Event()

    def slow_probe(_url: str) -> bool:
        entered.set()
        assert release.wait(JOIN_TIMEOUT)
        return False

    manager, _fake, _state = _manager(_ollama_settings(), probe=slow_probe)
    worker = threading.Thread(target=manager.start)
    worker.start()
    assert entered.wait(JOIN_TIMEOUT)

    started = time.monotonic()
    health = manager.health()
    manager.server_log_tail()
    elapsed = time.monotonic() - started
    assert elapsed < READER_TIMEOUT, "health readers must not wait on the slow probe"
    assert health.status == SERVER_IDLE  # unchanged while the start is in flight

    release.set()
    worker.join(JOIN_TIMEOUT)
    assert manager.health().status == SERVER_STARTING
    assert manager.stop() is True

    # A slow termination must not block readers either.
    block = threading.Event()
    process = FakeProcess(block=block)
    stopping, fake2, _state2 = _manager(_ollama_settings())
    stopping._process = process
    stopping._owned_backend = "ollama"
    stopper = threading.Thread(target=stopping.stop)
    stopper.start()
    assert _wait_for(lambda: process.waited), "the stop is blocked terminating"

    started = time.monotonic()
    stopping.health()
    stopping.server_log_tail()
    elapsed = time.monotonic() - started
    assert elapsed < READER_TIMEOUT, "health readers must not wait on the slow termination"

    block.set()
    stopper.join(JOIN_TIMEOUT)
    assert process.terminate_called and process.waited


def test_failed_spawn_reports_failure_and_leaves_no_owner() -> None:
    fake = FakePopen(spawn_error=OSError("fork failed"))
    manager, _fake, _state = _manager(_ollama_settings(), popen=fake)

    assert manager.start() is False
    assert fake.spawned == []
    assert manager._process is None
    assert manager._owned_backend == ""
    assert manager.health().status == SERVER_FAILED

    assert manager.stop() is False
    assert manager.health().status == SERVER_IDLE

    # The lifecycle still works after a failed spawn.
    fake.spawn_error = None
    assert manager.start() is True
    assert len(fake.spawned) == 1
    assert manager.health().status == SERVER_STARTING
    assert manager.stop() is True
    assert fake.spawned[0].terminate_called and fake.spawned[0].waited


def test_cancelled_recovery_never_starts_the_engine() -> None:
    cancelled = threading.Event()
    cancelled.set()
    killed: list[int] = []
    manager, fake, _state = _manager(
        _ollama_settings(),
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},
        killed=killed,
    )

    assert manager.recover_from_memory_error(timeout=0.1, cancelled=cancelled.is_set) == ""
    assert killed == [], "a cancelled recovery moves nothing"
    assert fake.spawned == [], "a cancelled recovery starts nothing"
    assert manager.health().status == SERVER_IDLE


def test_recovery_superseded_during_the_port_wait_does_not_resurrect(monkeypatch) -> None:
    """A stop that claims while recovery waits for the port cancels the recovery's start."""
    _two_cards(monkeypatch)
    settings = Settings(
        ai_backend="ollama",
        ollama_url="http://127.0.0.1:11434",
        gpu_device="nvidia:1",
    )
    entered, release = threading.Event(), threading.Event()
    killed: list[int] = []

    def probe(_url: str) -> bool:
        # Recovery's port wait keeps asking; it stays busy until released.
        entered.set()
        assert release.wait(JOIN_TIMEOUT)
        return False

    manager, fake, _state = _manager(
        settings,
        probe=probe,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},
        killed=killed,
    )

    worker = threading.Thread(
        target=manager.recover_from_memory_error,
        kwargs={"timeout": 10.0, "cancelled": lambda: False},
    )
    worker.start()
    assert entered.wait(JOIN_TIMEOUT)

    assert manager.stop() is False  # claims the lifecycle: nothing owned yet
    release.set()
    worker.join(JOIN_TIMEOUT)

    assert not worker.is_alive()
    assert killed == [99], "the stray engine was moved before the stop claimed"
    assert fake.spawned == [], "the superseded recovery does not resurrect the engine"
    assert manager.health().status == SERVER_IDLE


def test_concurrent_starts_move_a_stray_engine_once_and_own_one(monkeypatch) -> None:
    """GPU preference survives the race: the stray engine is moved and exactly one engine is owned."""
    _two_cards(monkeypatch)
    settings = Settings(
        ai_backend="ollama",
        ollama_url="http://127.0.0.1:11434",
        gpu_device="nvidia:1",
    )
    killed: list[int] = []

    fake = FakePopen()
    manager, _fake, _state = _manager(
        settings,
        popen=fake,
        probe=lambda _url: _state["reachable"],
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},  # started on the wrong card
        killed=killed,
        fake_command=False,  # the real command builder, with the cards patched above
    )
    _state["reachable"] = True

    workers = [threading.Thread(target=manager.start) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(JOIN_TIMEOUT)

    assert not any(worker.is_alive() for worker in workers)
    assert 99 in killed, "the stray engine on the wrong card is moved"
    assert len(fake.spawned) == 1, "at most one owned process"
    assert manager._process is fake.spawned[0]
    _command, env = fake.calls[0]
    assert env is not None and env["CUDA_VISIBLE_DEVICES"] == "1", "the owned engine is on the chosen card"
    assert manager.health().status == SERVER_STARTING

    assert manager.stop() is True
    assert fake.spawned[0].terminate_called and fake.spawned[0].waited


def test_concurrent_starts_never_spawn_for_the_strata_backend() -> None:
    """Strata is the user's own server: adopted, never started, moved or killed - even under a race."""
    settings = Settings(
        ai_backend="strata",
        strata_url="http://127.0.0.1:8080",
        llamacpp_url="http://127.0.0.1:8080",
    )
    barrier = threading.Barrier(2)
    killed: list[int] = []

    def probe(_url: str) -> bool:
        barrier.wait(timeout=JOIN_TIMEOUT)
        return True

    fake = FakePopen()
    manager, _fake, _state = _manager(
        settings,
        popen=fake,
        probe=probe,
        port_pid=lambda _port: 99,
        env=lambda _pid: {"CUDA_VISIBLE_DEVICES": "0"},
        killed=killed,
    )

    results: list[bool] = []
    lock = threading.Lock()

    def run() -> None:
        value = manager.start()
        with lock:
            results.append(value)

    workers = [threading.Thread(target=run) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(JOIN_TIMEOUT)

    assert not any(worker.is_alive() for worker in workers)
    assert sorted(results) == [False, False], "Strata is adopted, never started by Voxa"
    assert fake.spawned == []
    assert killed == [], "Voxa never moves or kills the user's own server"
    assert manager.health().status == SERVER_READY