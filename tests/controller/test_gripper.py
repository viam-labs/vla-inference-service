import asyncio
import re

import pytest
from grpclib.const import Status
from grpclib.exceptions import GRPCError
from viam.errors import MethodNotImplementedError

from vla.config_util import VLAError
from vla.controller.gripper import (
    GripperConfigError,
    GripperRuntimeError,
    GripperWriter,
    make_gripper_adapter,
)
from tests.fakes import FakeDoCommandGripper, FakePercentOpenGripper

# ---------------------------------------------------------------------------
# none
# ---------------------------------------------------------------------------


def test_none_adapter_contributes_nothing():
    a = make_gripper_adapter({"type": "none"}, {})
    assert a.in_state is False
    assert a.dependency_name is None


def test_missing_gripper_block_defaults_to_none():
    a = make_gripper_adapter(None, {})
    assert a.in_state is False


# ---------------------------------------------------------------------------
# arm_joint
# ---------------------------------------------------------------------------


def test_arm_joint_adapter_is_carried_by_the_arm():
    a = make_gripper_adapter({"type": "arm_joint", "joint_index": 5}, {})
    assert a.in_state is True
    assert a.dependency_name is None  # no separate resource
    assert a.uses_degrees is True
    assert a.arm_joint_index == 5


def test_arm_joint_requires_index():
    with pytest.raises(GripperConfigError, match="joint_index"):
        make_gripper_adapter({"type": "arm_joint"}, {})


def test_arm_joint_accepts_protobuf_double_index():
    # Struct delivers every number as a double -- 5.0, never plain 5.
    a = make_gripper_adapter({"type": "arm_joint", "joint_index": 5.0}, {})
    assert a.arm_joint_index == 5


def test_arm_joint_rejects_fractional_index():
    with pytest.raises(GripperConfigError, match="joint_index"):
        make_gripper_adapter({"type": "arm_joint", "joint_index": 5.5}, {})


def test_arm_joint_rejects_negative_index():
    with pytest.raises(GripperConfigError, match="joint_index"):
        make_gripper_adapter({"type": "arm_joint", "joint_index": -1}, {})


def test_arm_joint_index_zero_is_valid():
    # 0 is falsy in Python -- a `not raw.get("joint_index")` check would
    # wrongly reject the first joint.
    a = make_gripper_adapter({"type": "arm_joint", "joint_index": 0}, {})
    assert a.arm_joint_index == 0


# ---------------------------------------------------------------------------
# top-level validation
# ---------------------------------------------------------------------------


def test_unknown_type_errors():
    with pytest.raises(GripperConfigError, match="unknown|one of"):
        make_gripper_adapter({"type": "tentacle"}, {})


def test_gripper_config_error_is_a_vla_error():
    assert issubclass(GripperConfigError, VLAError)
    assert issubclass(GripperConfigError, ValueError)


def test_gripper_runtime_error_is_a_vla_error():
    assert issubclass(GripperRuntimeError, VLAError)
    assert issubclass(GripperRuntimeError, RuntimeError)


# ---------------------------------------------------------------------------
# percent_open
# ---------------------------------------------------------------------------
def _pct(gripper, **overrides):
    return make_gripper_adapter({"type": "percent_open", "name": "grip", **overrides}, {"grip": gripper})


def test_percent_open_adapter_wires_its_attributes():
    a = _pct(FakePercentOpenGripper())
    assert a.in_state is True
    assert a.uses_degrees is False
    assert a.dependency_name == "grip"
    assert a.arm_joint_index is None
    assert a.has_normalized_tail is True


def test_percent_open_requires_a_name():
    with pytest.raises(GripperConfigError, match="name"):
        make_gripper_adapter({"type": "percent_open"}, {})


@pytest.mark.parametrize(
    "stray",
    [{"open_value": 95.0}, {"closed_value": 0.0}, {"read_key": "pos"}, {"write_args": {}}],
    ids=["open_value", "closed_value", "read_key", "write_args"],
)
def test_percent_open_rejects_do_command_keys(stray):
    """Left behind after switching from do_command, these would look like they
    calibrate the gripper while doing nothing."""
    with pytest.raises(GripperConfigError, match=next(iter(stray))):
        _pct(FakePercentOpenGripper(), **stray)


@pytest.mark.parametrize(
    "percent_open,expected",
    [(1.0, 0.0), (0.0, 1.0), (0.25, 0.75)],
    ids=["fully-open", "fully-closed", "quarter-open"],
)
async def test_percent_open_read_inverts_viams_scale(percent_open, expected):
    """Viam's 1.0 = fully open; this module's 0.0 = fully open."""
    adapter = _pct(FakePercentOpenGripper(percent_open=percent_open))
    assert await adapter.read() == pytest.approx(expected)


@pytest.mark.parametrize(
    "value,expected",
    [(0.0, 1.0), (1.0, 0.0), (0.25, 0.75)],
    ids=["open", "closed", "quarter-closed"],
)
async def test_percent_open_write_inverts_onto_viams_scale(value, expected):
    g = FakePercentOpenGripper()
    await _pct(g).write(value)
    assert g.calls == [("set", pytest.approx(expected))]


@pytest.mark.parametrize("value,expected", [(-0.2, 1.0), (1.7, 0.0)])
async def test_percent_open_write_clamps_out_of_range_actions(value, expected):
    g = FakePercentOpenGripper()
    await _pct(g).write(value)
    assert g.calls == [("set", pytest.approx(expected))]


@pytest.mark.parametrize("raw,expected", [(1.03, 0.0), (-0.02, 1.0)], ids=["past-open", "past-closed"])
async def test_percent_open_read_clamps_just_past_a_rail(raw, expected):
    adapter = _pct(FakePercentOpenGripper(percent_open=raw))
    assert await adapter.read() == expected


@pytest.mark.parametrize(
    "raw", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "-inf"]
)
async def test_percent_open_read_refuses_a_non_finite_reading(raw):
    adapter = _pct(FakePercentOpenGripper(percent_open=raw))
    with pytest.raises(GripperRuntimeError, match="non-finite"):
        await adapter.read()


@pytest.mark.parametrize("raw", ["halfway", True, None], ids=["string", "bool", "none"])
async def test_percent_open_read_refuses_a_non_numeric_reading(raw):
    adapter = _pct(FakePercentOpenGripper(percent_open=raw))
    with pytest.raises(GripperRuntimeError, match="non-numeric"):
        await adapter.read()


async def test_percent_open_round_trips_through_the_driver():
    g = FakePercentOpenGripper()
    adapter = _pct(g)
    await adapter.write(0.25)
    assert await adapter.read() == pytest.approx(0.25)


async def test_percent_open_read_names_the_fix_when_get_percent_open_is_unimplemented():
    """viam-server has no fallback for GetPercentOpen, so a gripper module that
    predates it answers UNIMPLEMENTED; the operator needs to be told what to change."""
    adapter = _pct(FakePercentOpenGripper(unimplemented=True))
    with pytest.raises(GripperRuntimeError, match="does not implement GetPercentOpen") as info:
        await adapter.read()
    assert "do_command" in str(info.value) and "Upgrade the gripper module" in str(info.value)


@pytest.mark.parametrize(
    "exc",
    [NotImplementedError(), MethodNotImplementedError("get_percent_open")],
    ids=["in-process", "sdk-error"],
)
async def test_percent_open_read_treats_every_unimplemented_shape_alike(exc):
    class Raising(FakePercentOpenGripper):
        async def get_percent_open(self, **kw):
            raise exc

    with pytest.raises(GripperRuntimeError, match="does not implement GetPercentOpen"):
        await _pct(Raising()).read()


async def test_percent_open_write_names_the_fix_when_set_percent_open_is_unimplemented():
    adapter = _pct(FakePercentOpenGripper(unimplemented=True))
    with pytest.raises(GripperRuntimeError, match="does not implement SetPercentOpen"):
        await adapter.write(0.5)


@pytest.mark.parametrize(
    "fake,match",
    [
        (FakePercentOpenGripper(supported=False), "percent_open_supported=false"),
        (FakePercentOpenGripper(unimplemented=True), "does not implement GetProperties"),
    ],
    ids=["unsupported", "unimplemented"],
)
async def test_percent_open_check_supported_refuses(fake, match):
    with pytest.raises(GripperRuntimeError, match=match):
        await _pct(fake).check_supported()


async def test_percent_open_check_supported_passes_a_supporting_gripper():
    await _pct(FakePercentOpenGripper()).check_supported()


async def test_percent_open_other_grpc_errors_propagate_unchanged():
    class Unavailable(FakePercentOpenGripper):
        async def get_percent_open(self, **kw):
            raise GRPCError(Status.UNAVAILABLE, "down")

    with pytest.raises(GRPCError):
        await _pct(Unavailable()).read()


async def test_percent_open_sends_up_to_three_writes_then_the_newest():
    """set_percent_open may block until the jaws settle. Up to three writes go
    out without waiting on each other; past that, the newest value waits."""
    release = asyncio.Event()

    class Slow(FakePercentOpenGripper):
        async def set_percent_open(self, percent_open, **kw):
            await super().set_percent_open(percent_open, **kw)
            await release.wait()

    g = Slow()
    writer = GripperWriter(_pct(g), timeout_s=5.0)
    for value in (0.0, 0.2, 0.4, 0.6, 0.8):
        await asyncio.wait_for(writer.submit(value), 0.1)  # never waits on the write
    # Three on the wire (inverted); 0.6 was replaced by 0.8 while waiting.
    assert g.calls == [("set", 1.0), ("set", pytest.approx(0.8)), ("set", pytest.approx(0.6))]
    release.set()
    for _ in range(5):
        await asyncio.sleep(0)
    writer.check()
    assert g.calls[3:] == [("set", pytest.approx(0.2))]


async def test_a_value_equal_to_the_last_one_sent_is_skipped():
    g = FakePercentOpenGripper()
    writer = GripperWriter(_pct(g), timeout_s=5.0)
    for value in (0.5, 0.5, 0.5, 0.7, 0.7):
        await writer.submit(value)
        await asyncio.sleep(0)
    assert g.calls == [("set", pytest.approx(0.5)), ("set", pytest.approx(0.3))]


async def test_a_failed_background_write_is_raised_by_the_next_submit():
    class Broken(FakePercentOpenGripper):
        async def set_percent_open(self, percent_open, **kw):
            raise GRPCError(Status.UNAVAILABLE, "down")

    writer = GripperWriter(_pct(Broken()), timeout_s=5.0)
    await writer.submit(0.5)
    await asyncio.sleep(0)
    with pytest.raises(GRPCError):
        await writer.submit(0.6)


async def test_drop_cancels_every_in_flight_percent_open_write():
    tasks = []

    class Hang(FakePercentOpenGripper):
        async def set_percent_open(self, percent_open, **kw):
            tasks.append(asyncio.current_task())
            await asyncio.Event().wait()

    writer = GripperWriter(_pct(Hang()), timeout_s=5.0)
    for value in (0.1, 0.2):
        await writer.submit(value)
    assert len(tasks) == 2
    writer.drop()
    await asyncio.sleep(0)
    assert all(t.cancelled() for t in tasks)


async def test_do_command_writes_keep_one_in_flight_latest_wins():
    release = asyncio.Event()

    class Slow(FakeDoCommandGripper):
        async def do_command(self, command, **kw):
            result = await super().do_command(command, **kw)
            if "set" in command:
                await release.wait()
            return result

    g = Slow(position=95.0)
    writer = GripperWriter(_do_cmd(g), timeout_s=5.0)
    for value in (0.0, 0.2, 0.4, 0.6):
        await asyncio.wait_for(writer.submit(value), 0.1)
    assert [c for c in g.commands if "set" in c] == [{"set": pytest.approx(95.0)}]
    release.set()
    for _ in range(5):
        await asyncio.sleep(0)
    writer.check()
    # Only the newest, 0.6 (95 * 0.4 = 38), followed the in-flight one.
    assert [c["set"] for c in g.commands if "set" in c] == [pytest.approx(95.0), pytest.approx(38.0)]


# ---------------------------------------------------------------------------
# do_command
# ---------------------------------------------------------------------------
def _do_cmd(gripper, **overrides):
    block = {
        "type": "do_command",
        "name": "grip",
        "open_value": 95.0,
        "closed_value": 0.0,
        **overrides,
    }
    return make_gripper_adapter(block, {"grip": gripper})


async def test_fake_do_command_gripper_round_trips():
    g = FakeDoCommandGripper(position=42.0)
    assert await g.do_command({"get": True}) == {"position": 42.0}
    await g.do_command({"set": 7.0})
    assert g.commands == [{"get": True}, {"set": 7.0}]
    assert await g.do_command({"get": True}) == {"position": 7.0}


async def test_fake_do_command_gripper_honors_a_custom_read_key():
    g = FakeDoCommandGripper(position=3.0, read_key="pos")
    assert await g.do_command({"get": True}) == {"pos": 3.0}
    assert await g.do_command({"set": 9.0}) == {"pos": 9.0}


def test_do_command_adapter_wires_its_attributes():
    a = _do_cmd(FakeDoCommandGripper())
    assert a.in_state is True
    assert a.uses_degrees is False
    assert a.dependency_name == "grip"
    assert a.arm_joint_index is None


@pytest.mark.parametrize("missing", ["open_value", "closed_value"])
def test_do_command_requires_both_bounds(missing):
    block = {"type": "do_command", "name": "grip", "open_value": 95.0, "closed_value": 0.0}
    del block[missing]
    with pytest.raises(GripperConfigError, match=missing):
        make_gripper_adapter(block, {"grip": FakeDoCommandGripper()})


def test_do_command_rejects_equal_bounds():
    """Equal endpoints make the read mapping a division by zero."""
    with pytest.raises(GripperConfigError, match="must differ"):
        _do_cmd(FakeDoCommandGripper(), open_value=50.0, closed_value=50.0)


def test_do_command_requires_a_name():
    with pytest.raises(GripperConfigError, match="name"):
        make_gripper_adapter(
            {"type": "do_command", "open_value": 95.0, "closed_value": 0.0}, {}
        )


@pytest.mark.parametrize(
    "raw,expected",
    [(95.0, 0.0), (0.0, 1.0), (47.5, 0.5)],
    ids=["open-rail", "closed-rail", "midpoint"],
)
async def test_do_command_read_normalizes_an_inverted_scale(raw, expected):
    """so-101 counts *up* toward open; this module's 0.0 means fully open."""
    adapter = _do_cmd(FakeDoCommandGripper(position=raw))
    assert await adapter.read() == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw,expected", [(840.0, 0.0), (2.0, 1.0), (421.0, 0.5)], ids=["open", "closed", "mid"]
)
async def test_do_command_read_handles_xarm_raw_units(raw, expected):
    adapter = _do_cmd(
        FakeDoCommandGripper(position=raw, read_key="pos"),
        read_key="pos",
        open_value=840.0,
        closed_value=2.0,
    )
    assert await adapter.read() == pytest.approx(expected)


@pytest.mark.parametrize(
    "raw,expected", [(98.0, 0.0), (-5.0, 1.0)], ids=["open-rail", "closed-rail"]
)
async def test_do_command_read_clamps_just_past_a_rail(raw, expected):
    """Not defensive: so-101's openPosition is 95 but the servo travels to 100,
    so an ordinary reading of 98 maps to -0.03 unclamped and puts an
    out-of-range value into the state vector the policy sees. Both of these are
    inside the slack band, so they clamp rather than being refused."""
    adapter = _do_cmd(FakeDoCommandGripper(position=raw))
    assert await adapter.read() == expected


async def test_do_command_read_uses_the_configured_read_key():
    adapter = _do_cmd(FakeDoCommandGripper(position=95.0, read_key="pos"), read_key="pos")
    assert await adapter.read() == pytest.approx(0.0)


async def test_do_command_read_errors_when_the_key_is_absent():
    """The fake answers under `some_other_key`; the adapter is configured for
    the default `position`, so the key it wants is missing. The message must
    name both the key the driver actually returned (`some_other_key`) and the
    key the adapter was configured to read (`position`)."""
    adapter = _do_cmd(FakeDoCommandGripper(read_key="some_other_key"))
    with pytest.raises(GripperRuntimeError, match="some_other_key"):
        await adapter.read()
    with pytest.raises(GripperRuntimeError, match="position"):
        await adapter.read()


async def test_do_command_read_errors_on_a_non_mapping_response():
    """`FakeDoCommandGripper` structurally always returns a dict, so it cannot
    reach the `got = res` branch (non-Mapping response). A driver whose
    `DoCommand` returns nothing -- `None` -- is the realistic case."""

    class NoneReturningGripper:
        async def do_command(self, command, *, timeout=None, **kwargs):
            return None

    adapter = _do_cmd(NoneReturningGripper())
    with pytest.raises(GripperRuntimeError, match="got None"):
        await adapter.read()


@pytest.mark.parametrize(
    "raw", ["halfway", True, None], ids=["string", "bool", "json-null"]
)
async def test_do_command_read_errors_on_a_non_numeric_value(raw):
    """`bool` needs excluding explicitly -- `isinstance(True, int)` is True in
    Python, so a driver returning True would otherwise read as fully closed.
    `None` is the likeliest real malformed response (JSON null)."""
    adapter = _do_cmd(FakeDoCommandGripper(position=raw))
    with pytest.raises(GripperRuntimeError, match="non-numeric"):
        await adapter.read()


async def test_do_command_read_emits_the_get_command():
    g = FakeDoCommandGripper(position=95.0)
    await _do_cmd(g).read()
    assert g.commands == [{"get": True}]


@pytest.mark.parametrize(
    "raw",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "-inf"],
)
async def test_do_command_read_refuses_a_non_finite_reading(raw):
    """`_clamp_unit` would turn these into a fabricated rail reading -- nan and
    +inf both land on 0.0, i.e. "confidently fully open" -- so they are refused
    instead. Matches how `config_util.as_float` already treats non-finite
    config values."""
    adapter = _do_cmd(FakeDoCommandGripper(position=raw))
    with pytest.raises(GripperRuntimeError, match="non-finite"):
        await adapter.read()


@pytest.mark.parametrize(
    "raw", [840.0, -100.0], ids=["far-above-open", "far-below-closed"]
)
async def test_do_command_read_refuses_a_grossly_out_of_range_reading(raw):
    """The clamp absorbs calibration slop, not a mis-scaled endpoint pair. A
    driver reporting raw units against a percent config would otherwise report
    a frozen rail forever."""
    adapter = _do_cmd(FakeDoCommandGripper(position=raw))
    with pytest.raises(GripperRuntimeError, match="do not describe this driver"):
        await adapter.read()


async def test_do_command_read_handles_a_non_inverted_scale():
    """No real driver we target counts down toward open, but the named-endpoint
    formulation claims to carry one with no special case. Pin the claim."""
    adapter = _do_cmd(
        FakeDoCommandGripper(position=25.0), open_value=0.0, closed_value=100.0
    )
    assert await adapter.read() == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# do_command: write()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected", [(0.0, 95.0), (1.0, 0.0), (0.5, 47.5)], ids=["open", "closed", "mid"]
)
async def test_do_command_write_maps_onto_the_driver_scale(value, expected):
    g = FakeDoCommandGripper()
    await _do_cmd(g).write(value)
    assert g.commands == [{"set": pytest.approx(expected)}]


@pytest.mark.parametrize("value,expected", [(-0.2, 95.0), (1.7, 0.0)])
async def test_do_command_write_clamps_out_of_range_actions(value, expected):
    g = FakeDoCommandGripper()
    await _do_cmd(g).write(value)
    assert g.commands == [{"set": pytest.approx(expected)}]


async def test_do_command_write_merges_write_args():
    g = FakeDoCommandGripper()
    await _do_cmd(g, write_args={"wait": False}).write(1.0)
    assert g.commands == [{"set": pytest.approx(0.0), "wait": False}]


async def test_do_command_write_omits_extras_by_default():
    g = FakeDoCommandGripper()
    await _do_cmd(g).write(1.0)
    assert list(g.commands[0]) == ["set"]


@pytest.mark.parametrize(
    "bad_args",
    [{"set": 12.0}, {"get": True}, {"get": True, "set": 12.0}, {"wait": False, "get": True}],
    ids=["set", "get", "both", "get-alongside-valid"],
)
def test_do_command_rejects_reserved_keys_in_write_args(bad_args):
    """Both halves of the {"get": ...} / {"set": ...} protocol are reserved. A
    `set` entry would replace the computed setpoint; a `get` entry makes a
    driver that checks it first (FakeDoCommandGripper does) treat every write as
    a read. Both leave the gripper silently not tracking the policy.
    """
    with pytest.raises(GripperConfigError, match="protocol keys"):
        _do_cmd(FakeDoCommandGripper(), write_args=bad_args)


@pytest.mark.parametrize(
    "bad", [[("wait", False)], [], 0, False, "", "wait", 42], ids=
    ["pairs-list", "empty-list", "zero", "false", "empty-string", "string", "int"]
)
def test_do_command_rejects_non_mapping_write_args(bad):
    """The falsy cases matter most: an earlier draft used `or {}`, which folded
    them into `{}` silently, so a misspelled write_args block was dropped with
    nothing raised."""
    with pytest.raises(GripperConfigError, match="write_args"):
        _do_cmd(FakeDoCommandGripper(), write_args=bad)


@pytest.mark.parametrize(
    "open_value,closed_value",
    [(95.0, 0.0), (840.0, 2.0), (0.0, 100.0)],
    ids=["so101-percent", "xarm-raw-units", "non-inverted"],
)
async def test_do_command_round_trips_through_the_driver(open_value, closed_value):
    """write() then read() lands back on the value written, on every scale --
    including a non-inverted one, which no real driver uses but the
    endpoint-named formulation claims to carry with no special case."""
    g = FakeDoCommandGripper()
    adapter = _do_cmd(g, open_value=open_value, closed_value=closed_value)
    await adapter.write(0.25)
    assert await adapter.read() == pytest.approx(0.25)
