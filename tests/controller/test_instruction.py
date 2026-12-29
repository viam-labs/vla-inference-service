"""Which instruction the policy is being sent, and which predictions still count."""

from __future__ import annotations

from vla.controller.instruction import Instruction


def _clocked():
    now = [100.0]
    return Instruction(clock=lambda: now[0]), now


def test_idle_reports_nothing():
    ins, _ = _clocked()
    assert (ins.goal, ins.text, ins.source, ins.self_driven, ins.failures, ins.age_s()) == ("", "", "", False, 0, 0.0)


def test_begin_sends_the_task():
    ins, now = _clocked()
    ins.begin("tidy up", False)
    now[0] += 2.0
    assert (ins.goal, ins.text, ins.source, ins.self_driven, ins.age_s()) == ("tidy up", "tidy up", "task", False, 2.0)
    assert not ins.awaiting_prediction


def test_begin_self_driven_awaits_a_prediction():
    ins, _ = _clocked()
    ins.begin("tidy up", True)
    assert ins.self_driven and ins.started_self_driven and ins.awaiting_prediction


def test_accept_takes_the_policys_text_and_resets_the_age_even_when_unchanged():
    ins, now = _clocked()
    ins.begin("tidy up", True)
    assert ins.accept("pick up the cup", ins.token())
    assert (ins.text, ins.source, ins.goal) == ("pick up the cup", "policy", "tidy up")
    assert not ins.awaiting_prediction
    now[0] += 5.0
    assert ins.accept("pick up the cup", ins.token())
    assert ins.age_s() == 0.0


def test_command_replaces_the_text_and_suspends_self_driving():
    ins, now = _clocked()
    ins.begin("tidy up", True)
    token = ins.token()
    now[0] += 1.0
    ins.command("stop there")
    assert (ins.text, ins.source, ins.goal, ins.age_s()) == ("stop there", "command", "tidy up", 0.0)
    assert not ins.self_driven and ins.started_self_driven and not ins.awaiting_prediction
    assert not ins.accept("late", token)
    assert ins.text == "stop there"


def test_resume_keeps_the_text_until_a_new_prediction_lands():
    ins, _ = _clocked()
    ins.begin("tidy up", True)
    ins.command("stop there")
    token = ins.token()
    ins.resume()
    assert (ins.text, ins.source, ins.self_driven) == ("stop there", "command", True)
    assert ins.awaiting_prediction
    assert not ins.accept("late", token)
    assert ins.accept("fresh", ins.token())


def test_a_new_run_refuses_the_old_runs_prediction_and_resets_failures():
    ins, _ = _clocked()
    ins.begin("old goal", True)
    token = ins.token()
    assert ins.fail(token) and ins.failures == 1
    ins.begin("new goal", True)
    assert ins.failures == 0
    assert not ins.accept("old text", token)
    assert ins.text == "new goal"


def test_end_refuses_predictions_and_failures_but_keeps_the_record():
    ins, _ = _clocked()
    ins.begin("tidy up", True)
    token = ins.token()
    ins.end()
    assert not ins.accept("late", token)
    assert not ins.fail(token)
    assert (ins.text, ins.failures) == ("tidy up", 0)


def test_an_ended_run_is_not_self_driven_until_the_next_begins():
    ins, _ = _clocked()
    ins.begin("tidy up", True)
    assert not ins.ended
    ins.end()
    assert ins.ended and not ins.self_driven and not ins.awaiting_prediction
    ins.begin("again", True)
    assert not ins.ended and ins.self_driven
