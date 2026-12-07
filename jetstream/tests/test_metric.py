from metric_config_parser.data_source import DataSource
from mozanalysis.config import ConfigLoader
from mozilla_nimbus_schemas.jetstream import AnalysisBasis

from jetstream.metric import Metric


class TestMetric:
    def test_to_mozanalysis_metric(self):
        metric = Metric(
            name="test",
            data_source=DataSource(name="test_data_source", from_expression="test.test"),
            select_expression="test",
            analysis_bases=[AnalysisBasis.EXPOSURES],
        )

        mozanalysis_metric = metric.to_mozanalysis_metric()

        assert mozanalysis_metric
        assert mozanalysis_metric.name == metric.name
        assert metric.analysis_bases == [AnalysisBasis.EXPOSURES]

    def test_to_mozanalysis_metric_keeps_glean_and_legacy_id_columns(self):
        metric = Metric(
            name="test",
            data_source=DataSource(
                name="test_data_source",
                from_expression="test.test",
                glean_client_id_column="client_id",
                legacy_client_id_column="legacy_telemetry_client_id",
            ),
            select_expression="test",
        )

        mozanalysis_metric = metric.to_mozanalysis_metric()

        assert mozanalysis_metric.data_source.glean_client_id_column == "client_id"
        assert (
            mozanalysis_metric.data_source.legacy_client_id_column == "legacy_telemetry_client_id"
        )
        roundtrip = Metric.from_mozanalysis_metric(mozanalysis_metric)
        assert roundtrip.data_source.glean_client_id_column == "client_id"
        assert roundtrip.data_source.legacy_client_id_column == "legacy_telemetry_client_id"

    def test_from_mozanalysis_metric(self):
        metric = Metric.from_mozanalysis_metric(ConfigLoader.get_metric("uri_count", "fenix"))

        assert metric
        assert metric.name == "uri_count"
        assert metric.analysis_bases == [AnalysisBasis.ENROLLMENTS, AnalysisBasis.EXPOSURES]
