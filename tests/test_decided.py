"""decided.py: user decisions (D-024..D-050) map onto the module switches; the rest stay None."""

import dataclasses

import pytest

from gk_sweeper import b_select as BS
from gk_sweeper import config as C
from gk_sweeper import cw_estimate as CW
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
    # D-047
    assert LF.require(o, "flicker_no_prev") == "merge_next"  # G-03
    assert LF.require(o, "flicker_chain_rule") == "per_run"  # G-53
    assert LF.require(o, "window_anchor") == "timestamp"  # G-04
    assert LF.require(o, "carrier_pool") == "attacking"  # G-05
    assert LF.require(o, "seq_break_on_missing") is False  # G-50
    assert LF.require(o, "attacking_team_source") == "sequence"  # G-51
    assert LF.require(o, "ball_out_of_pitch") == "drop"  # G-52
    assert LF.require(o, "seq_wait_boundary") == "ge"  # G-54
    with pytest.raises(NotImplementedError, match="G-06"):  # still under discussion
        LF.require(o, "near_line_def")
    others = [f.name for f in dataclasses.fields(o) if f.name not in D.FRAME]
    assert others == ["near_line_def"]


def test_sb_options():
    o = D.sb_options()
    assert o.require("gam_smoothing") == "default"  # D-029
    assert o.require("pshot_label_rule") == "a"  # D-030
    assert o.require("pshot_rho_sample") == "all_receipts"  # D-036
    assert o.require("xg_empty_fit") == "unpenalized"  # D-047 G-08
    assert o.require("xg_set_extrap") == "zero_beyond_rho"  # D-042 G-09
    assert o.require("pshot_extrap") == "zero_beyond_rho"  # D-042 G-48
    with pytest.raises(NotImplementedError):  # G-10 pending (D-042 conflict)
        o.require("reverse_rules")
    others = [f.name for f in dataclasses.fields(o) if f.name not in D.SB]
    assert others == ["reverse_rules"]


def test_obso_kwargs():
    kw = D.obso_kwargs()
    assert kw == {"laurie_shortcuts": True, "exempt_ball_carrier": True,
                  "ppcf_overflow": "normalize_if_over_1"}
    # D-037: integration start follows from the shortcuts (ball arrival)
    assert obso._resolve_integration_start(kw["laurie_shortcuts"], None) == "ball_arrival"
    ck = D.obso_curve_kwargs()
    assert ck["ball_cell_eval_at_B"] is True and ck["dobs_mode"] == "projected"  # G-19, D-044
    assert D.DOBS_MODE_SECONDARY == ("observed",)  # D-044 secondary
    assert D.ppcf_params() == obso.LAURIE_PARAMS  # D-050
    assert D.EXTRAP_FLAG["B_edges"] == C.DESC_B_EDGES and not D.EXTRAP_FLAG["split_by_pressure"]
    assert obso.depth_grid((40.0, 0.0), step=4).tolist()[:3] == [1, 5, 9]  # G-22 (a)


def test_cw_options():
    o = D.cw_options()
    assert o.require("optimizer") == "grid_then_lbfgsb"
    assert o.require("boundary_rule_detail") == "r2_recommended"
    assert o.require("bootstrap") == "r2_recommended"
    assert o.require("radius_variant_refit_xg") is True
    assert o.require("lbfgsb_abnormal") == "accept_small_projected_grad"
    assert o.require("report_sw_at_fallback_ci") is True
    assert o.require("likelihood_xg_extrap") == "main_rules"
    assert all(getattr(o, f.name) is not None for f in dataclasses.fields(CW.CWOptions))


def test_b_select_kwargs():
    kw = D.b_select_kwargs()
    assert kw["shot_window_boundary"] in BS.SHOT_WINDOW_BOUNDARY and kw["shot_window_boundary"] == "le"
    assert kw["b_tie_rule"] == "fallback_if_tied" and kw["event_count_rule"] == "unique_shots"
    assert kw["event_count_rule"] in BS.EVENT_COUNT_RULES


def test_s05_options_and_delta():
    o = D.s05_options()
    assert V.require(o, "sync_reference") == "passer" and V.require(o, "sync_threshold_m") == 3.5
    assert V.require(o, "sync_fail_action") == "stop"
    assert V.require(o, "s51_frames") == "filtered_alive_all_possession"  # G-16
    assert V.require(o, "s51_sign_rule") == "both"  # G-64
    assert V.require(o, "offset_tie_rule") == "min_abs"  # G-65
    assert V.require(o, "offset_apply_rule") == "search_if_exceeds"  # G-66
    assert D.S56_DELTA == (0.05, 0.20)  # D-035


def test_s53_options():
    o = D.s53_options()
    assert V.require53(o, "s53_pass_population") == "open_play_all"  # G-23
    assert V.require53(o, "s53_next_event") == "next_in_list"  # G-24
    assert V.require53(o, "endpoint_rule") == "strict_first_touch"  # D-024
    assert V.require53(o, "s53_missing_owner") == "opponent_of_event_team"  # G-55
    assert V.require53(o, "s53_frame_tie") == "earlier"  # G-67
    with pytest.raises(NotImplementedError):  # D-050: thresholds are a grid, not decided values
        V.require53(o, "touch_speed_change_mps")
    assert D.EVENTS["missing_owner"] in LF.EVENT_MISSING_OWNER
