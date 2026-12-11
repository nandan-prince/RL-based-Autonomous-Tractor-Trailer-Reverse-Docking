from math import radians

import pytest

from trailer_docking.training.metrics import EpisodeMetrics


def test_episode_metrics_separate_near_passes_tracking_and_final_pose() -> None:
    metrics = EpisodeMetrics(2.0, arc=True)
    info = {
        "docking_error_longitudinal": 3.0,
        "docking_error_lateral": 0.8,
        "docking_error_yaw": radians(20),
        "collision": False,
        "jackknifed": False,
        "out_of_bounds": False,
        "path_progress": 3.0,
        "path_tractor_heading_error_rad": radians(-8),
        "path_trailer_heading_error_rad": radians(13),
        "reward_terms": {"progress": 0.2, "lateral": -0.2},
    }
    metrics.observe(info, 0.8, radians(10))
    info.update(
        docking_error_longitudinal=0.8,
        docking_error_lateral=0.1,
        docking_error_yaw=radians(5),
        path_progress=0.8,
    )
    metrics.observe(info, 0.1, radians(5))
    info.update(
        docking_error_longitudinal=0,
        docking_error_lateral=0.0,
        out_of_bounds=True,
        path_progress=0.0,
        reward_terms={"out_of_bounds": -50.0},
    )
    metrics.observe(info, 1.0, radians(12))
    result = metrics.finish(info)
    assert result.closest_aligned_dock_distance_m == pytest.approx(0.8062258)
    assert result.closest_dock_distance_m == result.final_dock_distance_m == 0.0
    assert result.arc_steps == 1 and result.arc_mae_m == 0.8
    assert result.straight_steps == 2 and result.straight_mae_m == pytest.approx(0.55)
    assert result.drifted and result.recovered
    assert result.max_articulation_deg == pytest.approx(12.0)
    assert result.tractor_heading_mae_deg == pytest.approx(8)
    assert result.trailer_heading_mae_deg == pytest.approx(13)
    assert result.positive_reward_terms == {"progress": 0.4}
    assert result.negative_reward_terms == {"lateral": -0.4, "out_of_bounds": -50}
    assert result.reward_terms == {
        "progress": 0.4,
        "lateral": -0.4,
        "out_of_bounds": -50,
    }
