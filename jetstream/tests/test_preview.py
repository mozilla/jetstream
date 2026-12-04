import datetime as dt

import pytz
from metric_config_parser.analysis import AnalysisSpec

from jetstream.config import ConfigLoader
from jetstream.preview import sampled_enrollment_query


def _config(experiment):
    return AnalysisSpec.default_for_experiment(experiment, ConfigLoader.configs).resolve(
        experiment, ConfigLoader.configs
    )


def test_sampled_enrollment_query_glean_ids_desktop_uses_profile_group(experiments):
    sql = sampled_enrollment_query(
        dt.datetime(2019, 12, 8, tzinfo=pytz.utc),
        _config(experiments[0]),
        population_sample_size=1,
        use_glean_ids=True,
    )

    assert "firefox_desktop.events_stream" in sql
    assert "profile_group_id AS analysis_id" in sql
    assert "GROUP BY profile_group_id, branch" in sql


def test_sampled_enrollment_query_legacy_desktop(experiments):
    sql = sampled_enrollment_query(
        dt.datetime(2019, 12, 8, tzinfo=pytz.utc),
        _config(experiments[0]),
        population_sample_size=1,
    )

    assert "telemetry.events" in sql
    assert "e.profile_group_id AS analysis_id" in sql
