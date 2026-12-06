"""Switch values decided by the user (docs/gk-sweeper/decisions.md).

Only decided values are listed; every other switch keeps its module default ``None`` and
still raises until the user decides it. Each value cites its decision id. The helpers
build the option objects / keyword sets with these values; undecided switches can be
passed explicitly as keyword arguments (they must come from a later decision).
"""

from __future__ import annotations

from . import config as cfg

# load_frames.FrameOptions (plan 3-2)
FRAME = {
    "player_count_rule": "red_card_adjusted",  # D-027 (G-01)
    "sg_polyorder": cfg.SG_POLYORDER,  # D-028 (G-02): 1; deriv 1, mode 'interp' fixed in load_frames
    "speed_clip": "magnitude",  # D-028 (G-02, cap on the speed)
    "fix_misassigned_period": True,  # D-032 (G-12b)
    "flicker_no_prev": "merge_next",  # D-047 (G-03 (a))
    "flicker_chain_rule": "per_run",  # D-047 (G-53 (b))
    "window_anchor": "timestamp",  # D-047 (G-04 (a), [k, k+1))
    "carrier_pool": "attacking",  # D-047 (G-05 (a))
    "seq_break_on_missing": False,  # D-047 (G-50 (a): missing players do not cut sequences)
    "attacking_team_source": "sequence",  # D-047 (G-51 (a))
    "ball_out_of_pitch": "drop",  # D-047 (G-52 (a))
    "seq_wait_boundary": "ge",  # D-047 (G-54 (a), >= 2.00 s)
    # near_line_def (G-06): still under discussion -> None (load_frames stores the variants)
}

# models_sb.SBOptions (plan 4-3)
SB = {
    "gam_smoothing": "default",  # D-029 (G-07, pygam defaults)
    "pshot_label_rule": "a",  # D-030 (G-11)
    "pshot_rho_sample": "all_receipts",  # D-036 (G-44)
    "xg_empty_fit": "unpenalized",  # D-047 (G-08 (a))
    "xg_set_extrap": "zero_beyond_rho",  # D-042 (G-09 (c): xG_set = 0 beyond rho_set)
    "pshot_extrap": "zero_beyond_rho",  # D-042 (G-48: p_shot = 0 beyond rho)
    # reverse_rules (G-10): D-047 (a) conflicts with D-042 -> None until confirmed
}

# obso.counterfactual_curve / obso_torch.counterfactual_curves keywords (plan 4-2)
# integration_start is not passed: with laurie_shortcuts=True it is fixed to
# 'ball_arrival' by obso._resolve_integration_start (D-037, G-45).
OBSO = {
    "laurie_shortcuts": True,  # D-033 (G-17)
    "exempt_ball_carrier": True,  # D-034 (G-18)
    "ppcf_overflow": "normalize_if_over_1",  # D-038 (G-46)
}
# Extra keywords of obso.counterfactual_curve / obso_torch.counterfactual_curves (plan 4-2, 4-5)
OBSO_CURVE = {
    "ball_cell_eval_at_B": True,  # D-047 (G-19 (a))
    "dobs_mode": "projected",  # D-044 (G-20 (c)): main = on the G->B line, zero velocity
}
DOBS_MODE_SECONDARY = ("observed",)  # D-044: secondary result, observed position and velocity
PPCF_PARAMS_MAIN = "laurie"  # D-050: main pitch-control set = obso.LAURIE_PARAMS
# D-046: the 4-7 comparison against Laurie's original code runs with ppcf_overflow='keep'.
DEPTH_GRID_STEP4_RULE = "start_1"  # D-047 (G-22 (a)): 1, 5, 9, ... <= d_max (only if 4-7 triggers 4 m)
# D-047 (G-21 (a)): "outside observed range" flag bins = the 4-6 descriptive bins, no pressure
# split; 95th percentile of the raw d_obs over all analysis frames.
EXTRAP_FLAG = {
    "B_edges": cfg.DESC_B_EDGES,
    "L_edges": cfg.DESC_L_EDGES,
    "split_by_pressure": False,
    "dobs_source": "raw_all_frames",
}

# cw_estimate.CWOptions (plan 4-4, S04)
CW = {
    "optimizer": "grid_then_lbfgsb",  # D-047 (G-15 (a)), D-048 (G-15 supplement (a))
    "boundary_rule_detail": "r2_recommended",  # D-047 (G-14 (a))
    "bootstrap": "r2_recommended",  # D-047 (G-13 (a))
    "radius_variant_refit_xg": True,  # D-047 (G-30 (a))
    "lbfgsb_abnormal": "accept_small_projected_grad",  # D-048 (G-56 (a))
    "report_sw_at_fallback_ci": True,  # D-048 (G-57 (a))
    "likelihood_xg_extrap": "main_rules",  # D-048 (G-59 (a), main rules incl. D-042)
}

# b_select keywords (plan 4-4 b, S08)
B_SELECT = {
    "shot_window_boundary": "le",  # D-048 (G-61 (a))
    "b_tie_rule": "fallback_if_tied",  # D-048 (G-62 (a))
    "event_count_rule": "unique_shots",  # D-048 (G-63 (b): distinct SHOT events)
}

# Event rotation / matching (plan 3-2-3; used from S05/S07/S08)
EVENTS = {
    "missing_owner": "opponent_of_event_team",  # D-047 (G-55 (a)); sync/period fix applied first
    "frame_tie": "earlier",  # D-048 (G-67 (a)), also for the event rotation
}

# validate.S05Options, 5-1 and 5-2 (plan 5-1, 5-2)
S05_SYNC = {
    "sync_reference": "passer",  # D-031 (G-12)
    "sync_threshold_m": 3.5,  # D-031 (G-12)
    "sync_fail_action": "stop",  # CLAUDE.md rule 6 / D-002 (failed half: stop and ask), per S02 brief
    "s51_frames": "filtered_alive_all_possession",  # D-047 (G-16 (a))
    "s51_sign_rule": "both",  # D-048 (G-64 (a))
    "offset_tie_rule": "min_abs",  # D-048 (G-65 (a))
    "offset_apply_rule": "search_if_exceeds",  # D-048 (G-66 (a))
    "sync_frame_tie": EVENTS["frame_tie"],  # D-048 (G-67 (a))
}

# validate.S53Options (plan 5-3, S07). The touch thresholds are not a single value (D-050):
# the 64-combination grid is passed as function arguments, not stored here.
S53 = {
    "s53_pass_population": "open_play_all",  # D-047 (G-23 (a))
    "s53_next_event": "next_in_list",  # D-047 (G-24 (a))
    "endpoint_rule": "strict_first_touch",  # D-024 (G-68 (b))
    "s53_missing_owner": "opponent_of_event_team",  # D-047 (G-55 (a))
    "s53_frame_tie": "earlier",  # D-048 (G-67 (a))
}

# Plan 5-6 delta variants
S56_DELTA = cfg.S56_DELTA  # D-035 (G-31): (0.05, 0.20)


def frame_options(**overrides):
    """load_frames.FrameOptions with the decided values (+ explicit overrides)."""
    from .load_frames import FrameOptions
    return FrameOptions(**{**FRAME, **overrides})


def sb_options(**overrides):
    """models_sb.SBOptions with the decided values (+ explicit overrides)."""
    from .models_sb import SBOptions
    return SBOptions(**{**SB, **overrides})


def obso_kwargs(**overrides) -> dict:
    """Decided switch keywords for obso / obso_torch counterfactual curves."""
    return {**OBSO, **overrides}


def obso_curve_kwargs(**overrides) -> dict:
    """obso_kwargs plus the curve-level keywords (G-19, main dobs_mode of D-044)."""
    return {**OBSO, **OBSO_CURVE, **overrides}


def ppcf_params():
    """Main PPCF parameter set (D-050): LaurieOnTracking."""
    from .obso import LAURIE_PARAMS
    return LAURIE_PARAMS


def cw_options(**overrides):
    """cw_estimate.CWOptions with the decided values (+ explicit overrides)."""
    from .cw_estimate import CWOptions
    return CWOptions(**{**CW, **overrides})


def b_select_kwargs(**overrides) -> dict:
    return {**B_SELECT, **overrides}


def s05_options(**overrides):
    """validate.S05Options with the decided 5-1 / 5-2 values (+ explicit overrides)."""
    from .validate import S05Options
    return S05Options(**{**S05_SYNC, **overrides})


def s53_options(**overrides):
    """validate.S53Options with the decided values; touch thresholds go in as overrides."""
    from .validate import S53Options
    return S53Options(**{**S53, **overrides})
