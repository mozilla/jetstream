from metric_config_parser.segment import SegmentDataSource

from jetstream.segment import Segment


def test_to_mozanalysis_segment_keeps_glean_and_legacy_id_columns():
    segment = Segment(
        name="test",
        data_source=SegmentDataSource(
            name="test_data_source",
            from_expression="test.test",
            glean_client_id_column="client_id",
            legacy_client_id_column="legacy_telemetry_client_id",
        ),
        select_expression="TRUE",
    )

    data_source = segment.to_mozanalysis_segment().data_source

    assert data_source.glean_client_id_column == "client_id"
    assert data_source.legacy_client_id_column == "legacy_telemetry_client_id"
