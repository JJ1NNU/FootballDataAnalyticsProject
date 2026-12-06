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
}

# models_sb.SBOptions (plan 4-3)
SB = {
    "gam_smoothing": "default",  # D-029 (G-07, pygam defaults)
    "pshot_label_rule": "a",  # D-030 (G-11)
    "pshot_rho_sample": "all_receipts",  # D-036 (G-44)
}

# obso.counterfactual_curve / obso_torch.counterfactual_curves keywords (plan 4-2)
# integration_start is not passed: with laurie_shortcuts=True it is fixed to
# 'ball_arrival' by obso._resolve_integration_start (D-037, G-45).
OBSO = {
    "laurie_shortcuts": True,  # D-033 (G-17)
    "exempt_ball_carrier": True,  # D-034 (G-18)
    "ppcf_overflow": "normalize_if_over_1",  # D-038 (G-46)
}

# validate.S05Options, 5-2 sync (plan 5-2)
S05_SYNC = {
    "sync_reference": "passer",  # D-031 (G-12)
    "sync_threshold_m": 3.5,  # D-031 (G-12)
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


def s05_options(**overrides):
    """validate.S05Options with the decided 5-2 sync values (+ explicit overrides)."""
    from .validate import S05Options
    return S05Options(**{**S05_SYNC, **overrides})
