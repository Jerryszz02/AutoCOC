"""Desktop report and settings checks."""
from dataclasses import replace
import json

import pytest

from autococ.desktop import RunOptions, desktop_config, report_history, report_text
from autococ.errors import ConfigError
from test_task_ui import base


@pytest.mark.parametrize("change", [{"max_runs": 0}, {"max_duration_sec": -1},
                                    {"dry_run": "false"}, {"serial": None}])
def test_options_are_validated_before_start(tmp_path, change):
    settings = RunOptions.from_config(base(tmp_path))
    with pytest.raises(ConfigError):
        replace(settings, **change).validate()


def test_output_paths_follow_base_config(tmp_path):
    config = base(tmp_path)
    settings = replace(RunOptions.from_config(config), max_runs=2)
    configured = desktop_config(config.source_path, settings)
    assert configured.runtime.report_dir == (tmp_path / config.runtime.report_dir).resolve()
    assert configured.runtime.dry_run and configured.stop.max_runs == 2


def test_corrupt_history_is_skipped_and_unknown_income_stays_unknown(tmp_path):
    good = {"mode": "live", "task_results": [], "resource_metrics": {"net_gold_elixir_per_hour": None}}
    (tmp_path / "run-1.json").write_text(json.dumps(good), encoding="utf-8")
    (tmp_path / "run-2.json").write_text('{"mode":"live","task_results":[1]}', encoding="utf-8")
    (tmp_path / "run-3.json").write_text("{", encoding="utf-8")
    reports, errors = report_history(tmp_path)
    assert (len(reports), len(errors)) == (1, 2)
    assert "经营净产出 / 小时：未知" in report_text(good)
    assert "不适用（离线预演）" in report_text({**good, "mode": "dry-run"})


def test_observed_task_reports_separate_counters_and_win_requirement():
    from autococ.plans import games_receipt
    actual = games_receipt(dict(receipt_kind="clan_games", personal_score=1600, personal_cap=9000,
                                observed_task=dict(objective="win_streak", progress=0, target=5,
                                                   points=800, countdown=1800)))
    assert "个人积分 1600 / 9000" in actual and "联机连胜 0/5（800 分）" in actual
    assert "剩余 30 分钟" in actual and "已保留原任务" in actual
