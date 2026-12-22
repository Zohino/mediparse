"""Ruční orákula kontroly odhadu energie wattmetrem."""

from __future__ import annotations

import logging
import termios
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from random import Random
from threading import Event, current_thread
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
from pydantic import ValidationError

from mediparse.application.ports.experiment import NoteCorpus
from mediparse.application.wall_power import WallPowerRun
from mediparse.domain.costs import GpuMeasurement, GpuUsage
from mediparse.domain.digest import Loaded
from mediparse.domain.environment import GpuDevice
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.wall_power import (
    POWER_PLAN,
    NetPower,
    PowerWindow,
    WallPower,
    deviation_ratio,
    net_power,
)
from mediparse.infrastructure.console_power_meter import ConsolePowerMeter
from mediparse.infrastructure.cost_model_file import load_cost_model
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from mediparse.infrastructure.thread_load import ThreadLoad
from tests.inference_support import HELD_OUT, NOTES
from tests.manifest_support import inference_manifest, training_manifest
from tests.support import (
    REPOSITORY_COST_MODEL,
    REPOSITORY_MEASUREMENT_PROTOCOL,
    FixedInput,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from mediparse.domain.representation import Device

BEFORE = PowerWindow(seconds=10.0, cpu_seconds=1.0, gpu_joules=20.0, watts=(30.0, 32.0))
AFTER = PowerWindow(seconds=20.0, cpu_seconds=4.0, gpu_joules=80.0, watts=(34.0, 36.0))
LOAD = PowerWindow(seconds=10.0, cpu_seconds=15.0, gpu_joules=330.0, watts=(90.0, 96.0))

COST_MODEL = load_cost_model(REPOSITORY_COST_MODEL).model_copy(
    update={"cpu_watts_per_core": {"CPU X": 2.0}}
)


@pytest.mark.parametrize(("device", "expected"), [("cuda", 33.0), ("cpu", 3.0)])
def test_manual_net_power(device: Device, expected: float) -> None:
    """Nestejně dlouhé klidy dávají 60 W ze zásuvky a 33 či 3 W odhadem."""
    assert net_power(
        BEFORE, LOAD, AFTER, device=device, cost_model=COST_MODEL, cpu_model="CPU X"
    ) == NetPower(wall_watts=60.0, estimated_watts=expected)


def test_ratio_of_means() -> None:
    """Poměr průměrů je 1,5, nikoliv průměr poměrů."""
    assert deviation_ratio((
        NetPower(wall_watts=60.0, estimated_watts=33.0),
        NetPower(wall_watts=30.0, estimated_watts=27.0),
    )) == pytest.approx(1.5)


@pytest.mark.parametrize(("idles", "loads", "nets"), [(1, 1, 1), (2, 1, 0), (2, 1, 2)])
def test_rejects_inconsistent_counts(idles: int, loads: int, nets: int) -> None:
    """Výstup odmítne neúplná sousední okna i chybějící přírůstky."""
    training = training_manifest()
    with pytest.raises(ValidationError, match="Klidů"):
        WallPower(
            row_id="row",
            fold=0,
            device="cpu",
            threads=6,
            plan=POWER_PLAN,
            cpu_watts_per_core=2.0,
            idle=(BEFORE,) * idles,
            load=(LOAD,) * loads,
            net=(NetPower(wall_watts=60.0, estimated_watts=3.0),) * nets,
            deviation_ratio=20.0,
            hardware=training.hardware,
            environment=training.environment,
            training_manifest_sha256="a" * 64,
            model_files_sha256="b" * 64,
            predictions_sha256="c" * 64,
            dataset_sha256="d" * 64,
            lemmas_sha256=None,
            decision_rule_sha256="e" * 64,
            cost_model_sha256="f" * 64,
        )


@pytest.mark.parametrize("value", ["45,3", "45.3"])
def test_console_reading(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Konzole přijme oba desetinné oddělovače po všech neplatných vstupech."""
    answers = iter(["", "text", "nan", "-1", "0", value])
    prompts = []

    def read(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", read)
    assert ConsolePowerMeter().read("odečet") == pytest.approx(45.3)
    assert len(prompts) == 6
    assert all("\a" in prompt and "odečet" in prompt for prompt in prompts)


def test_console_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    """Konec vstupu se přeloží na doménovou chybu."""
    monkeypatch.setattr("builtins.input", Mock(side_effect=EOFError))
    with pytest.raises(InvalidInputError, match="Vstup wattmetru"):
        ConsolePowerMeter().read("odečet")


def test_thread_propagates_failure() -> None:
    """Výjimka z kroku se po uzavření okna vyhodí ve volajícím vlákně."""
    attempted = Event()

    def fail() -> None:
        attempted.set()
        msg = "zátěž selhala"
        raise InvalidInputError(msg)

    with (
        pytest.raises(InvalidInputError, match="zátěž selhala"),
        ThreadLoad().running(fail),
    ):
        assert attempted.wait(timeout=2)


def test_thread_stops_on_main_failure() -> None:
    """Výjimka odečtu zastaví zátěž a počká na dokončení vlákna."""
    started = Event()
    workers = []

    def step() -> None:
        workers.append(current_thread())
        started.set()

    def interrupted() -> None:
        with ThreadLoad().running(step):
            assert started.wait(timeout=2)
            msg = "odečet"
            raise ValueError(msg)

    with pytest.raises(ValueError, match="odečet"):
        interrupted()
    assert workers
    assert all(not worker.is_alive() for worker in workers)


@dataclass
class _Time:
    seconds: float = 0.0

    def now(self) -> float:
        return self.seconds

    def sleep(self, seconds: float) -> None:
        assert seconds >= 0
        self.seconds += seconds


@dataclass
class _Load:
    active: bool = False
    states: list[bool] = field(default_factory=list)

    @contextmanager
    def running(self, step: Callable[[], None]) -> Generator[None]:
        self.active = True
        try:
            step()
            yield
        finally:
            self.active = False


def _wall_run(
    *, devices: tuple[GpuUsage, ...] = ()
) -> tuple[WallPowerRun, SimpleNamespace]:
    training = training_manifest()
    timing, load = _Time(), _Load()
    meter = Mock()

    def read(_label: str) -> float:
        load.states.append(load.active)
        return 90.0 if load.active else 30.0

    meter.read.side_effect = read
    gpu = GpuMeasurement(seconds=60.0, devices=devices)
    hardware = Mock()

    @contextmanager
    def observe() -> Generator[SimpleNamespace]:
        assert timing.seconds % 120 == pytest.approx(60.0)
        machine = training.hardware.model_copy(
            update={"gpus": tuple(usage.device for usage in devices)}
        )
        yield SimpleNamespace(hardware=machine, measurement=lambda: gpu)

    hardware.observe.side_effect = observe
    run = WallPowerRun(
        training=Mock(read=Mock(return_value=Loaded(training, "a" * 64, "training"))),
        inference=Mock(
            read=Mock(
                return_value=Loaded(
                    inference_manifest().model_copy(
                        update={
                            "training_manifest_sha256": "a" * 64,
                            "model_files_sha256": "b" * 64,
                            "predictions_sha256": training.predictions_sha256,
                        }
                    ),
                    "c" * 64,
                    "inference",
                )
            )
        ),
        protocol=Mock(
            read=Mock(
                return_value=Loaded(
                    load_measurement_protocol(REPOSITORY_MEASUREMENT_PROTOCOL),
                    "d" * 64,
                    "protocol",
                )
            )
        ),
        cost_model=FixedInput(load_cost_model(REPOSITORY_COST_MODEL)),
        predictions_file=Mock(sha256=Mock(return_value=training.predictions_sha256)),
        predictions=Mock(read=Mock(return_value=HELD_OUT)),
        tables=Mock(
            load=Mock(
                return_value=NoteCorpus(
                    Mock(read=Mock(return_value=NOTES)),
                    None,
                    training.dataset_sha256,
                    None,
                )
            )
        ),
        model=Mock(),
        model_file=Mock(sha256=Mock(return_value="b" * 64)),
        environment=Mock(prepare=Mock(return_value=training.environment)),
        hardware=hardware,
        clock=timing,
        cpu_clock=Mock(now=lambda: timing.seconds / 60),
        threads=Mock(limit=Mock(return_value=nullcontext())),
        thread_count=12,
        random_source=Random,
        meter=meter,
        pause=timing,
        load=load,
        plan=POWER_PLAN,
        device="cpu",
        output=Mock(),
    )
    return run, SimpleNamespace(
        clock=timing,
        load=load,
        meter=meter,
        output=run.output,
        model=run.model,
        threads=run.threads,
        inference=run.inference,
        hardware=hardware,
    )


def test_windows_and_settling() -> None:
    """Sedm oken má 70 odečtů, ustálení je mimo měření CPU i GPU."""
    run, state = _wall_run()
    run.run()
    result = state.output.write.call_args.args[0]
    assert state.load.states == [False] * 10 + ([True] * 10 + [False] * 10) * 3
    assert len(result.idle) == 4
    assert len(result.load) == len(result.net) == 3
    assert result.threads == 6
    assert all(
        window.seconds == pytest.approx(60.0)
        and window.cpu_seconds == pytest.approx(1.0)
        and window.gpu_joules is None
        for window in (*result.idle, *result.load)
    )
    assert state.clock.seconds == pytest.approx(840.0)
    assert state.model.load.return_value.classify.call_count == 4
    assert state.threads.limit.call_args_list == [call(6)] * 4


@pytest.mark.parametrize(
    "field", ["training_manifest_sha256", "model_files_sha256", "predictions_sha256"]
)
def test_lineage_before_reading(field: str) -> None:
    """Cizí vstup se odmítne ještě před prvním odečtem a zápisem."""
    run, state = _wall_run()
    hashed = state.inference.read()
    state.inference.read.return_value = Loaded(
        hashed.value.model_copy(update={field: "f" * 64}), hashed.sha256, "inference"
    )
    with pytest.raises(InvalidInputError, match=field):
        run.run()
    state.meter.read.assert_not_called()
    state.output.write.assert_not_called()


@pytest.mark.parametrize("missing", ["device", "energy"])
def test_cuda_requires_energy(missing: str) -> None:
    """CUDA odmítne chybějící kartu i nezměřenou energii bez zápisu výsledku."""
    gpu = GpuUsage(
        device=GpuDevice(name="synthetic", memory_total_bytes=1024),
        energy_joules=None,
        memory_used_start_bytes=0,
        memory_used_peak_bytes=0,
    )
    run, state = _wall_run(devices=() if missing == "device" else (gpu,))
    run = replace(run, device="cuda")
    with pytest.raises(InvalidInputError, match="NVML"):
        run.run()
    state.output.write.assert_not_called()
    assert state.meter.read.call_count == (0 if missing == "device" else 10)


def test_late_reading_never_sleeps_negative() -> None:
    """Odečet opožděný za další termín vyvolá nulovou pauzu."""
    run, state = _wall_run()
    read = state.meter.read.side_effect

    def late(label: str) -> float:
        state.clock.seconds += 8.0
        return read(label)

    state.meter.read.side_effect = late
    # Zpoždění rozbije pravidelnou fázi hodin, kontrolu ustálení ověřuje jiný test.
    state.hardware.observe.side_effect = lambda: nullcontext(
        SimpleNamespace(
            hardware=training_manifest().hardware,
            measurement=lambda: GpuMeasurement(seconds=86.0, devices=()),
        )
    )
    run.run()
    assert state.output.write.called


@pytest.mark.parametrize("estimates", [(), (0.0,), (-1.0,)])
def test_ratio_requires_positive_mean(estimates: tuple[float, ...]) -> None:
    """Prázdné nebo nekladné odhady nemají definovaný poměr odchylky."""
    net = tuple(NetPower(wall_watts=60.0, estimated_watts=value) for value in estimates)
    with pytest.raises(InvalidInputError, match="kladný průměrný odhad"):
        deviation_ratio(net)


def test_batches_cycle_and_limit_inside_load() -> None:
    """Seedované dávky obsahují jen odložené texty a limit platí uvnitř zátěže."""
    run, state = _wall_run()
    run = replace(run, plan=POWER_PLAN.model_copy(update={"batch_notes": 1}))

    phases = []

    @contextmanager
    def limit(count: int) -> Generator[None]:
        phases.append(state.load.active)
        assert count == 6
        yield

    state.threads.limit.side_effect = limit
    run.run()
    assert state.model.load.return_value.classify.call_args_list == [
        call(("text c",)),
        call(("text a",)),
        call(("text c",)),
        call(("text a",)),
    ]
    assert phases == [False, True, True, True]
    labels = [call.args[0] for call in state.meter.read.call_args_list]
    windows = [
        "klid 0",
        "zátěž 1/3",
        "klid 1/3",
        "zátěž 2/3",
        "klid 2/3",
        "zátěž 3/3",
        "klid 3/3",
    ]
    for start, window in enumerate(windows):
        assert labels[start * 10 : (start + 1) * 10] == [
            f"{window}, odečet {index}/10" for index in range(1, 11)
        ]


@pytest.mark.parametrize(
    ("device", "estimated"), [("cuda", 30.046875), ("cpu", 0.046875)]
)
def test_measured_gpu_energy_and_net_power(device: Device, estimated: float) -> None:
    """Ruční orákulum ověřuje energii GPU i její příspěvek jen při běhu na CUDA."""
    run, state = _wall_run()
    run = replace(run, device=device)
    gpu = GpuDevice(name="synthetic", memory_total_bytes=1024)
    hardware = training_manifest().hardware.model_copy(update={"gpus": (gpu,)})

    @contextmanager
    def observe() -> Generator[SimpleNamespace]:
        energy = 1920.0 if state.load.active else 120.0
        measurement = GpuMeasurement(
            seconds=60.0,
            devices=(
                GpuUsage(
                    device=gpu,
                    energy_joules=energy,
                    memory_used_start_bytes=0,
                    memory_used_peak_bytes=0,
                ),
            ),
        )
        yield SimpleNamespace(hardware=hardware, measurement=lambda: measurement)

    state.hardware.observe.side_effect = observe
    run.run()
    result = state.output.write.call_args.args[0]
    assert result.device == device
    assert result.net == (NetPower(wall_watts=60.0, estimated_watts=estimated),) * 3
    assert result.deviation_ratio == pytest.approx(60 / estimated)
    assert [window.gpu_joules for window in result.idle] == [120.0] * 4
    assert [window.gpu_joules for window in result.load] == [1920.0] * 3


@pytest.mark.parametrize("missing", ["before", "load", "after"])
def test_net_power_rejects_missing_cuda_energy(missing: str) -> None:
    """Chybějící energie v kterémkoliv okně znemožní odhad na CUDA."""
    windows = {"before": BEFORE, "load": LOAD, "after": AFTER}
    windows[missing] = windows[missing].model_copy(update={"gpu_joules": None})
    with pytest.raises(InvalidInputError, match="měření energie GPU"):
        net_power(
            **windows,
            device="cuda",
            cost_model=COST_MODEL,
            cpu_model="CPU X",
        )


def test_first_batch_failure_precedes_readings() -> None:
    """Chyba první dávky se odhalí před prvním ručním odečtem."""
    run, state = _wall_run()
    state.model.load.return_value.classify.side_effect = InvalidInputError(
        "první dávka"
    )
    with pytest.raises(InvalidInputError, match="první dávka"):
        run.run()
    state.meter.read.assert_not_called()
    state.output.write.assert_not_called()


@pytest.mark.parametrize("terminal", [True, False])
def test_console_discards_early_terminal_input(
    *,
    terminal: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Před výzvou se zahodí předčasný odečet z terminálu, roura se nečistí."""
    stdin = Mock(isatty=Mock(return_value=terminal))
    events = Mock()
    events.input.return_value = "45.3"
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("termios.tcflush", events.flush)
    monkeypatch.setattr("builtins.input", events.input)
    assert ConsolePowerMeter().read("odečet") == pytest.approx(45.3)
    expected = [call.flush(stdin, termios.TCIFLUSH)] if terminal else []
    assert events.mock_calls == [*expected, call.input("\aodečet — příkon [W]: ")]


def test_window_announced_before_settling(caplog: pytest.LogCaptureFixture) -> None:
    """Uživatel se dozví okno i dobu ustálení ještě před začátkem čekání."""
    caplog.set_level(logging.INFO, logger="mediparse.application.wall_power")
    run, state = _wall_run()
    announcements = []

    def sleep(seconds: float) -> None:
        if seconds >= 60.0:
            assert caplog.records
            announcement = caplog.records[-1]
            assert announcement.levelno == logging.INFO
            assert announcement.getMessage().endswith("ustálení 60.0 s.")
            announcements.append(announcement.getMessage())
        state.clock.sleep(seconds)

    replace(run, pause=Mock(sleep=sleep)).run()
    assert len(announcements) == 7
    assert announcements[0] == "Okno klid 0: ustálení 60.0 s."


def test_refuses_reference_cpu_missing_in_cost_model_before_measuring() -> None:
    """Chybějící odhad reference se odmítne ještě před měřením."""
    run, state = _wall_run()
    model = load_cost_model(REPOSITORY_COST_MODEL).model_copy(
        update={"cpu_watts_per_core": {}}
    )
    with pytest.raises(InvalidInputError, match="referenční procesor Intel"):
        replace(run, cost_model=FixedInput(model)).run()
    state.meter.read.assert_not_called()
    state.model.load.assert_not_called()


def test_net_power_rejects_unknown_cpu() -> None:
    """Neznámý procesor nemá odhad a chyba pojmenuje chybějící CPU."""
    with pytest.raises(
        InvalidInputError, match="Model nákladů neobsahuje odhad pro procesor jiné"
    ):
        net_power(
            BEFORE, LOAD, AFTER, device="cpu", cost_model=COST_MODEL, cpu_model="jiné"
        )
