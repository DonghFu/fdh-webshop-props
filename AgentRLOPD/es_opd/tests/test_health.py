import pytest

from es_opd.health import ValidationHealth


def test_collapse_guard_stops_after_two_failed_validations_and_restores_state():
    cfg = {"abort_on_collapse": True, "collapse_min_best": .5,
           "collapse_max_current": .1, "collapse_patience": 2}
    health = ValidationHealth()
    assert health.observe(50, .6953, cfg)["es_opd/best_val_step"] == 50
    assert health.observe(70, 0, cfg)["es_opd/consecutive_low_validations"] == 1
    restored = ValidationHealth(**health.state_dict())
    with pytest.raises(RuntimeError, match="step 50"):
        restored.observe(80, 0, cfg)


def test_collapse_guard_resets_on_recovery_and_rejects_invalid_rate():
    cfg = {"abort_on_collapse": True}
    health = ValidationHealth()
    health.observe(50, .7, cfg)
    health.observe(60, .05, cfg)
    assert health.observe(70, .3, cfg)["es_opd/consecutive_low_validations"] == 0
    with pytest.raises(ValueError, match="Invalid"):
        health.observe(80, float("nan"), cfg)
