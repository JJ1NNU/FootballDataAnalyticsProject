"""decided.py: user decisions D-027..D-038 map onto the module switches; the rest stay None."""

import dataclasses

import pytest

from gk_sweeper import decided as D
from gk_sweeper import load_frames as LF
from gk_sweeper import models_sb as MS
from gk_sweeper import obso
from gk_sweeper import validate as V


def test_frame_options():
    o = D.frame_options()
    assert LF.require(o, "player_count_rule") == "red_card_adjusted"  # D-027
    assert LF.require(o, "sg_polyorder") == 1 and LF.require(o, "speed_clip") == "magnitude"  # D-028
    assert LF.require(o, "fix_misassigned_period") is True  # D-032
    others = [f.name for f in dataclasses.fields(o) if f.name not in D.FRAME]
    assert others and all(getattr(o, n) is None for n in others)


def test_sb_options():
    o = D.sb_options()
    assert o.require("gam_smoothing") == "default"  # D-029
    assert o.require("pshot_label_rule") == "a"  # D-030
    assert o.require("pshot_rho_sample") == "all_receipts"  # D-036
    others = [f.name for f in dataclasses.fields(o) if f.name not in D.SB]
    assert others and all(getattr(o, n) is None for n in others)


def test_obso_kwargs():
    kw = D.obso_kwargs()
    assert kw == {"laurie_shortcuts": True, "exempt_ball_carrier": True,
                  "ppcf_overflow": "normalize_if_over_1"}
    # D-037: integration start follows from the shortcuts (ball arrival)
    assert obso._resolve_integration_start(kw["laurie_shortcuts"], None) == "ball_arrival"
    assert "ball_cell_eval_at_B" not in kw and "dobs_mode" not in kw  # still pending


def test_s05_sync_and_delta():
    o = D.s05_options()
    assert V.require(o, "sync_reference") == "passer" and V.require(o, "sync_threshold_m") == 3.5
    with pytest.raises(NotImplementedError):
        V.require(o, "sync_fail_action")
    assert D.S56_DELTA == (0.05, 0.20)  # D-035
