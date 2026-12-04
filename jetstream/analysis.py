import logging
import os
import re
from collections.abc import Iterable
from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any

import attr
import dask
import dask.delayed
import pytz
from dask.distributed import Client, LocalCluster, as_completed
from dask.graph_manipulation import bind
from google.api_core.exceptions import BadRequest, GoogleAPICallError
from google.cloud import bigquery
from google.cloud.bigquery.job import WriteDisposition
from google.cloud.exceptions import Conflict
from metric_config_parser.analysis import AnalysisConfiguration
from metric_config_parser.experiment import EnrollmentsQueryType
from metric_config_parser.metric import AnalysisPeriod
from mozanalysis.experiment import Experiment, TimeLimits, partition_metrics_by_data_source
from mozanalysis.utils import add_days
from mozilla_nimbus_schemas.jetstream import AnalysisBasis
from pandas import DataFrame

import jetstream.errors as errors
from jetstream.bigquery_client import BigQueryClient

# from jetstream.diagnostics.resource_profiling_plugin import ResourceProfilingPlugin
# from jetstream.diagnostics.task_monitoring_plugin import TaskMonitoringPlugin
from jetstream.dryrun import dry_run_query
from jetstream.exposure_signal import ExposureSignal
from jetstream.logging import LogConfiguration, LogPlugin
from jetstream.metric import Metric
from jetstream.platform import PLATFORM_CONFIGS
from jetstream.segment import Segment
from jetstream.statistics import Count, StatisticResult, StatisticResultCollection, Summary

from . import bq_normalize_name

if TYPE_CHECKING:
    from dask.delayed import Delayed

logger = logging.getLogger(__name__)

DASK_DASHBOARD_ADDRESS = "127.0.0.1:8782"
DASK_N_PROCESSES = int(os.getenv("JETSTREAM_PROCESSES", 0)) or None  # Defaults to number of CPUs
COST_PER_SLOT_MS = 1 / 1000 / 60 / 60 * 0.06

PREENROLLMENT_PERIODS = [AnalysisPeriod.PREENROLLMENT_DAYS_28, AnalysisPeriod.PREENROLLMENT_WEEK]

_dask_cluster = None


def get_preenrollment_analysis_date(config: AnalysisConfiguration) -> datetime | None:
    """Returns the date on which preenrollment periods are computed for the experiment."""
    if config.experiment.start_date is None:
        return None
    return config.experiment.start_date + timedelta(days=config.experiment.enrollment_period + 1)


@dask.delayed
def _successful_metrics_dict(
    metric_table_results: list[str],
    all_metrics_by_ds: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Return only the data-source entries whose metric table was successfully computed."""
    try:
        return {
            name: metrics
            for (name, metrics), result in zip(
                all_metrics_by_ds.items(), metric_table_results, strict=True
            )
            if result
        }
    except Exception:
        return {}


# Experiments starting on or after this date use Glean IDs and Glean enrollments by default
# (same as --use-glean-ids). Temporary, for the desktop Glean migration; will be set to match
# the cutover date.
# Must be timezone-aware (UTC), like experiment start dates.
GLEAN_IDS_AS_DEFAULT_THRESHOLD: datetime | None = None


@attr.s(auto_attribs=True)
class Analysis:
    """Wrapper for analysing experiments."""

    project: str
    dataset: str
    config: AnalysisConfiguration
    log_config: LogConfiguration | None = None
    start_time: datetime | None = None
    analysis_periods: list[AnalysisPeriod] = attr.ib(
        default=[
            AnalysisPeriod.DAY,
            AnalysisPeriod.WEEK,
            AnalysisPeriod.DAYS_28,
            AnalysisPeriod.OVERALL,
            AnalysisPeriod.PREENROLLMENT_WEEK,
            AnalysisPeriod.PREENROLLMENT_DAYS_28,
        ]
    )
    sql_output_dir: str | None = None

    @property
    def bigquery(self):
        return BigQueryClient(project=self.project, dataset=self.dataset)

    def _get_timelimits_if_ready(
        self, period: AnalysisPeriod, current_date: datetime
    ) -> TimeLimits | None:
        """
        Returns a TimeLimits instance if experiment is due for analysis.
        Otherwise returns None.
        """
        prior_date = current_date - timedelta(days=1)
        prior_date_str = prior_date.strftime("%Y-%m-%d")
        current_date_str = current_date.strftime("%Y-%m-%d")

        dates_enrollment = self.config.experiment.enrollment_period + 1

        if self.config.experiment.start_date is None:
            return None

        time_limits_args = {
            "first_enrollment_date": self.config.experiment.start_date.strftime("%Y-%m-%d"),
            "num_dates_enrollment": dates_enrollment,
        }

        if period not in [
            AnalysisPeriod.OVERALL,
            AnalysisPeriod.PREENROLLMENT_WEEK,
            AnalysisPeriod.PREENROLLMENT_DAYS_28,
        ]:
            try:
                current_time_limits = TimeLimits.for_ts(
                    last_date_full_data=current_date_str,
                    time_series_period=period.mozanalysis_label,
                    **time_limits_args,
                )
            except ValueError:
                # There are no analysis windows yet.
                # TODO: Add a more specific check.
                return None

            try:
                prior_time_limits = TimeLimits.for_ts(
                    last_date_full_data=prior_date_str,
                    time_series_period=period.mozanalysis_label,
                    **time_limits_args,
                )
            except ValueError:
                # We have an analysis window today, and we didn't yesterday,
                # so we must have just closed our first window.
                return current_time_limits

            if len(current_time_limits.analysis_windows) == len(prior_time_limits.analysis_windows):
                # No new data today
                return None

            return current_time_limits

        elif period in [AnalysisPeriod.PREENROLLMENT_WEEK, AnalysisPeriod.PREENROLLMENT_DAYS_28]:
            enrollment_end_date = get_preenrollment_analysis_date(self.config)

            if enrollment_end_date != current_date:
                logger.info(
                    f"Skipping {period}, enrollment end date ({enrollment_end_date})"
                    f"is not current date ({current_date})"
                )
                return None

            if period == AnalysisPeriod.PREENROLLMENT_WEEK:
                analysis_start_days = -7
                analysis_length_dates = 7
            elif period == AnalysisPeriod.PREENROLLMENT_DAYS_28:
                analysis_start_days = -7 * 4
                analysis_length_dates = 28
            else:
                logger.info(f"Skipping PREENROLLMENT, not week or days28 ({period})")
                return None

            return TimeLimits.for_single_analysis_window(
                last_date_full_data=prior_date_str,
                analysis_start_days=analysis_start_days,
                analysis_length_dates=analysis_length_dates,
                **time_limits_args,
            )

        assert period == AnalysisPeriod.OVERALL
        if (
            self.config.experiment.end_date is None
            or self.config.experiment.end_date.date() != current_date.date()
            or self.config.experiment.status != "Complete"
        ):
            return None

        if self.config.experiment.end_date is None:
            return None

        analysis_length_dates = (
            (self.config.experiment.end_date - self.config.experiment.start_date).days
            - dates_enrollment
            + 1
        )

        if analysis_length_dates < 0:
            raise errors.EnrollmentLongerThanAnalysisException(self.config.experiment.normandy_slug)

        return TimeLimits.for_single_analysis_window(
            last_date_full_data=prior_date_str,
            analysis_start_days=0,
            analysis_length_dates=analysis_length_dates,
            **time_limits_args,
        )

    def _write_sql_output(self, destination: str, sql: str):
        """Write SQL query to local file named after `destination`."""
        if self.sql_output_dir:
            Path(self.sql_output_dir).mkdir(parents=True, exist_ok=True)
            (Path(self.sql_output_dir) / destination).write_text(sql)

    def _table_name(
        self,
        window_period: str,
        window_index: int,
        analysis_basis: AnalysisBasis | None = None,
        metric: str | None = None,
        statistics: bool = False,
    ) -> str:
        """
        Returns the Bigquery table name for statistics and metrics result tables.

        Tables names are based on analysis period, analysis window and optionally analysis basis.
        Metric aggregate tables should have analysis basis specified, while statistic tables
        should not.
        """
        assert self.config.experiment.normandy_slug is not None
        normalized_slug = bq_normalize_name(self.config.experiment.normandy_slug)

        if metric:
            normalized_metric = bq_normalize_name(metric)
            # stats tables have the same schema across metrics, and so have different
            # naming convention in order to build views differently vs metrics tables
            # (this only matters when computing metrics discretely)
            if statistics:
                suffix = "_".join([window_period, normalized_metric, str(window_index)])
            else:
                suffix = "_".join([normalized_metric, window_period, str(window_index)])
        else:
            suffix = "_".join([window_period, str(window_index)])

        if analysis_basis:
            return "_".join([normalized_slug, analysis_basis.value, suffix])
        else:
            return "_".join([normalized_slug, suffix])

    @dask.delayed
    def publish_view(
        self,
        window_period: AnalysisPeriod,
        table_prefix=None,
        analysis_basis=None,
        metrics_dict: dict[str, list[str]] | None = None,
    ):
        assert self.config.experiment.normandy_slug is not None
        if metrics_dict is not None and not metrics_dict:
            logger.error(
                f"all metrics queries failed for {window_period.value} {analysis_basis};"
                " cannot publish view...",
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                    "analysis_basis": analysis_basis,
                    "analysis_period": window_period.value,
                },
            )
            return
        normalized_slug = bq_normalize_name(self.config.experiment.normandy_slug)
        view_name = "_".join([normalized_slug, window_period.table_suffix])
        wildcard_expr = normalized_slug

        if analysis_basis:
            normalized_postfix = bq_normalize_name(analysis_basis)
            view_name = "_".join([normalized_slug, normalized_postfix, window_period.table_suffix])
            wildcard_expr = "_".join([normalized_slug, normalized_postfix])

        if table_prefix:
            normalized_prefix = bq_normalize_name(table_prefix)
            view_name = "_".join([normalized_prefix, view_name])
            wildcard_expr = "_".join([normalized_prefix, wildcard_expr])

        prefix = f"{self.project}.{self.dataset}.{wildcard_expr}"
        sql = dedent(
            f"""
            CREATE OR REPLACE VIEW `{self.project}.{self.dataset}.{view_name}` AS (
                SELECT
                    *,
                    CAST(REGEXP_EXTRACT(_TABLE_SUFFIX, r'[0-9]+$') AS INT64) AS window_index
                FROM `{prefix}_{window_period.value}_*`
            )
            """
        )

        if metrics_dict:
            # metrics_dict is a map from data_source name to a list of metric names
            base_list = [
                "analysis_id",
                "branch",
                "enrollment_date",
                "num_enrollment_events",
                "analysis_window_start",
                "analysis_window_end",
            ]
            analysis_unit_list = list(base_list)
            analysis_unit_list.extend(["exposure_date", "num_exposure_events"])
            analysis_unit_str = ",".join(analysis_unit_list)
            using_list = list(base_list)
            using_list.append("window_index")
            using_str = ",".join(using_list)
            join_sql = ""
            join_clause = f" USING ({using_str}) "

            # join all of the sub-queries together so that we get the client info
            # combined with all of the metric columns in one view:
            #   ```sql (snippet)
            #   (
            #       SELECT analysis_id, branch, # etc.
            #           metric_name,
            #           1 AS window_index
            #       FROM `project.dataset.<experiment_slug>_<metric_name>_<period>_*`
            #   ) FULL OUTER JOIN
            #   (
            #       SELECT analysis_id, branch, # etc.
            #           other_metric_name,
            #           1 AS window_index
            #       FROM `project.dataset.<experiment_slug>_<other_metric_name>_<period>_*`
            #   )
            #   USING (analysis_id, branch, etc.)
            #   ```
            # and so on for all of the metrics
            select_list = [f"t_0.{field}" for field in analysis_unit_list]
            select_list.append("t_0.window_index")
            for i, data_source in enumerate(metrics_dict.keys()):
                metrics_str = ""
                for m in metrics_dict[data_source]:
                    metrics_str += f"{m}, "
                    select_list.append(f"t_{i}.{m}")

                table_sql = dedent(f"""(
                    SELECT
                        {analysis_unit_str}, {metrics_str}
                        CAST(_TABLE_SUFFIX AS INT64) AS window_index
                    FROM `{prefix}_{data_source}_{window_period.value}_*`
                )""")
                if len(metrics_dict) > 1:
                    table_sql += f" t_{i}"
                join_sql += table_sql
                if i > 0:
                    join_sql += join_clause
                    join_sql += " "
                if i < (len(metrics_dict) - 1):
                    join_sql += " FULL OUTER JOIN "

            view_select = join_sql
            if len(metrics_dict) > 1:
                select_str = ",".join(select_list)
                view_select = f"""
                    SELECT {select_str} FROM (
                        {join_sql}
                    )
                """

            sql = dedent(
                f"""
                CREATE OR REPLACE VIEW `{self.project}.{self.dataset}.{view_name}` AS (
                    {view_select}
                )
                """
            )

        logger.debug(f"View ({view_name}) SQL: {sql}")
        try:
            self.bigquery.execute(sql)
        except GoogleAPICallError as e:
            logger.exception(
                str(e),
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                    "analysis_basis": analysis_basis,
                    "analysis_period": window_period.value,
                },
            )
            raise

    @dask.delayed
    def calculate_metrics(
        self,
        exp: Experiment,
        time_limits: TimeLimits,
        period: AnalysisPeriod,
        analysis_basis: AnalysisBasis,
        dry_run: bool,
        use_glean_ids: bool = False,
        metric_slugs: list[str] | None = None,
    ) -> str:
        """
        Calculate metrics for a specific experiment.
        Returns the BigQuery table results are written to.
        """
        window = len(time_limits.analysis_windows)
        last_analysis_window = time_limits.analysis_windows[-1]
        # TODO: Add this functionality to TimeLimits.
        last_window_limits = attr.evolve(
            time_limits,
            analysis_windows=[last_analysis_window],
            first_date_data_required=add_days(
                time_limits.first_enrollment_date, last_analysis_window.start
            ),
        )

        res_table_name = self._table_name(period.value, window, analysis_basis=analysis_basis)
        normalized_slug = bq_normalize_name(self.config.experiment.normandy_slug)

        if dry_run:
            logger.info(
                "Dry run; not actually calculating %s metrics for %s",
                period.value,
                self.config.experiment.normandy_slug,
            )
        else:
            logger.info(
                f"Executing query for {self.config.experiment.normandy_slug} ({period.value})"
            )

            enrollments_table_name = f"enrollments_{normalized_slug}"
            exposure_signal = None

            if self.config.experiment.exposure_signal:
                # if a custom exposure signal has been defined in the config, we'll
                # need to pass it into the metrics computation
                exposure_signal = ExposureSignal.from_exposure_signal_config(
                    self.config.experiment.exposure_signal
                )
                exposure_signal = exposure_signal.to_mozanalysis_exposure_signal(last_window_limits)

            # convert metric configurations to mozanalysis metrics
            metrics = {
                Metric.from_metric_config(m.metric).to_mozanalysis_metric()
                for m in self.config.metrics[period]
                if (
                    m.metric.analysis_bases == analysis_basis
                    or analysis_basis in m.metric.analysis_bases
                )
                and m.metric.select_expression is not None
            }
            if metric_slugs:
                logger.info(
                    f"Filtering metrics list based on provided metric slugs: {metric_slugs}"
                )
                metrics = {m for m in metrics if m.name in metric_slugs}

            metrics_sql = exp.build_metrics_query(
                metrics,
                last_window_limits,
                f"{self.project}.{self.dataset}.{enrollments_table_name}",
                analysis_basis,
                exposure_signal,
                discrete_metrics=False,
                use_glean_ids=use_glean_ids,
            )
            logger.info(metrics_sql)

            try:
                results = self.bigquery.execute(
                    metrics_sql,
                    res_table_name,
                    experiment_slug=self.config.experiment.normandy_slug,
                )
            except GoogleAPICallError as e:
                logger.exception(
                    str(e),
                    extra={
                        "experiment": self.config.experiment.normandy_slug,
                        "analysis_basis": analysis_basis,
                        "analysis_period": f"{period.value}_{window}",
                    },
                )
                raise
            logger.info(
                f"Metric query cost: {results.slot_millis * COST_PER_SLOT_MS}",
            )
            self._write_sql_output(res_table_name, metrics_sql)

        return res_table_name

    @dask.delayed
    def calculate_metric_for_ds(
        self,
        exp: Experiment,
        time_limits: TimeLimits,
        period: AnalysisPeriod,
        analysis_basis: AnalysisBasis,
        metrics: list[Metric],
        dry_run: bool,
        use_glean_ids: bool = False,
    ) -> str:
        """
        Calculate individual metric for a specific experiment.
        Returns the BigQuery table results are written to, or empty str on failure.
        """
        window = len(time_limits.analysis_windows)
        last_analysis_window = time_limits.analysis_windows[-1]
        # TODO: Add this functionality to TimeLimits.
        last_window_limits = attr.evolve(
            time_limits,
            analysis_windows=[last_analysis_window],
            first_date_data_required=add_days(
                time_limits.first_enrollment_date, last_analysis_window.start
            ),
        )

        # name the result table using the metric data source's name
        metric_ds = metrics[0].data_source  # use the first metric for its data source
        res_table_name = self._table_name(
            period.value, window, analysis_basis=analysis_basis, metric=metric_ds.name
        )
        normalized_slug = bq_normalize_name(self.config.experiment.normandy_slug)

        if dry_run:
            logger.info(
                "Dry run; not actually calculating %s metrics for %s",
                period.value,
                self.config.experiment.normandy_slug,
            )
        else:
            logger.info(
                f"Executing query for {self.config.experiment.normandy_slug}"
                f" ({analysis_basis.value} | {period.value} | {metric_ds.name})"
            )

            enrollments_table_name = f"enrollments_{normalized_slug}"
            exposure_signal = None

            if self.config.experiment.exposure_signal:
                # if a custom exposure signal has been defined in the config, we'll
                # need to pass it into the metrics computation
                exposure_signal = ExposureSignal.from_exposure_signal_config(
                    self.config.experiment.exposure_signal
                )
                exposure_signal = exposure_signal.to_mozanalysis_exposure_signal(last_window_limits)

            try:
                metrics_sql = exp.build_metrics_query(
                    metrics,
                    last_window_limits,
                    f"{self.project}.{self.dataset}.{enrollments_table_name}",
                    analysis_basis,
                    exposure_signal,
                    discrete_metrics=False,
                    use_glean_ids=use_glean_ids,
                )
                logger.debug(f"QUERYING METRIC DATA SOURCE {metric_ds.name} ({analysis_basis})")
                logger.debug(metrics_sql)

                results = self.bigquery.execute(
                    metrics_sql,
                    res_table_name,
                    experiment_slug=self.config.experiment.normandy_slug,
                )
                logger.info(
                    f"Metric DS {metric_ds.name} ({analysis_basis}) query cost:"
                    f"{results.slot_millis * COST_PER_SLOT_MS}"
                )
                self._write_sql_output(res_table_name, metrics_sql)
            except (ValueError, GoogleAPICallError) as e:
                for metric in metrics:
                    # log an exception for each failed metric because this is how we track errors
                    logger.exception(
                        str(e),
                        extra={
                            "experiment": self.config.experiment.normandy_slug,
                            "metric": metric.name,
                            "analysis_basis": analysis_basis,
                            "analysis_period": f"{period.value}_{window}",
                        },
                    )
                return ""

        return res_table_name

    @dask.delayed
    def calculate_statistics(
        self,
        metric: Summary,
        segment_data: DataFrame,
        segment: str,
        analysis_basis: AnalysisBasis,
        analysis_length_dates: int,
        period: AnalysisPeriod,
    ) -> StatisticResultCollection:
        """
        Run statistics on metric.
        """
        if segment_data is None:
            return StatisticResultCollection.model_validate([])
        try:
            return (
                Summary.from_config(metric, analysis_length_dates, period)
                .run(
                    segment_data,
                    self.config.experiment,
                    analysis_basis,
                    segment,
                )
                .set_segment(segment)
                .set_analysis_basis(analysis_basis)
            )
        except Exception as e:
            logger.exception(
                str(e),
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                    "metric": metric.metric.name,
                    "statistic": metric.statistic.name(),
                    "analysis_basis": analysis_basis,
                    "segment": segment,
                    "analysis_period": period.value,
                },
            )
            return StatisticResultCollection.model_validate([])

    @dask.delayed
    def counts(
        self, segment_data: DataFrame, segment: str, analysis_basis: AnalysisBasis
    ) -> StatisticResultCollection:
        """Count and missing count statistics."""
        if segment_data is None:
            return StatisticResultCollection.model_validate([])
        try:
            metric = "identity"
            counts = (
                Count()
                .transform(
                    segment_data,
                    metric,
                    "*",
                    self.config.experiment.normandy_slug,
                    analysis_basis,
                    segment,
                )
                .set_segment(segment)
                .set_analysis_basis(analysis_basis)
            )

            other_counts = [
                StatisticResult(
                    metric=metric,
                    statistic="count",
                    parameter=None,
                    branch=b.slug,
                    comparison=None,
                    comparison_to_branch=None,
                    ci_width=None,
                    point=0,
                    lower=None,
                    upper=None,
                    segment=segment,
                    analysis_basis=analysis_basis,
                )
                for b in self.config.experiment.branches
                if b.slug not in {c.branch for c in counts}
            ]

            return StatisticResultCollection.model_validate(counts.root + other_counts)
        except Exception as e:
            logger.exception(
                str(e),
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                    "metric": "identity",
                    "statistic": "count",
                    "analysis_basis": analysis_basis,
                    "segment": segment,
                },
            )
            return StatisticResultCollection.model_validate([])

    @dask.delayed
    def population_subset_table(
        self,
        segment: str,
        analysis_basis: AnalysisBasis,
    ) -> DataFrame:
        """Pulls the full enrolled population for this segment/analysis basis directly
        from the enrollments table.

        Unlike subset_metric_table, this doesn't filter out rows based on any
        particular metric's null values, so it's safe to use for population counts.
        """
        query = self._create_population_subset_query(segment, analysis_basis)

        logger.debug(f"population_subset_table: {segment}, {analysis_basis}\n{query}")

        try:
            results: DataFrame = self.bigquery.execute(query).to_dataframe()
        except GoogleAPICallError as e:
            logger.exception(
                str(e),
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                    "analysis_basis": analysis_basis,
                    "segment": segment,
                },
            )
            return None

        return results

    @dask.delayed
    def subset_metric_table(
        self,
        metric_table_name: str,
        segment: str,
        summary: Summary,
        analysis_basis: AnalysisBasis,
        period: AnalysisPeriod,
        discrete_metrics: bool = False,
    ) -> DataFrame:
        """Pulls the metric data for this segment/analysis basis"""
        if not metric_table_name:
            return None
        query = self._create_subset_metric_table_query(
            metric_table_name, segment, summary, analysis_basis, period, discrete_metrics
        )

        logger.debug(f"subset_metric_table: {metric_table_name}, {summary.metric.name}\n{query}")

        try:
            results: DataFrame = self.bigquery.execute(query).to_dataframe()
        except GoogleAPICallError as e:
            logger.exception(
                str(e),
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                    "metric": summary.metric.name,
                    "analysis_basis": analysis_basis,
                    "segment": segment,
                    "analysis_period": period.value,
                },
            )
            return None

        return results

    def _create_subset_metric_table_query(
        self,
        metric_table_name: str,
        segment: str,
        summary: Summary,
        analysis_basis: AnalysisBasis,
        period: AnalysisPeriod,
        discrete_metrics: bool = False,
    ) -> str:
        if covariate_params := summary.statistic.params.get("covariate_adjustment", False):  # type: ignore[attr-defined]
            covariate_metric_name = covariate_params.get("metric", summary.metric.name)
            covariate_period = AnalysisPeriod(covariate_params["period"])
            if covariate_period != period and period not in PREENROLLMENT_PERIODS:
                # when we configure a metric, all statistics are applied to all periods
                # however, to perform covariate adjustment we must use data from a different
                # period. So the metric will be configured with analysis periods like
                # [preenrollment_week, weekly, overall] but covariate adjustment should
                # only be applied on weekly and overall when using preenrollment_week
                # as the covariate.
                return self._create_subset_metric_table_query_covariate(
                    metric_table_name,
                    segment,
                    summary.metric,
                    analysis_basis,
                    covariate_period,
                    covariate_metric_name,
                    period,
                    discrete_metrics,
                )

        return self._create_subset_metric_table_query_univariate(
            metric_table_name, segment, summary.metric, analysis_basis, period, discrete_metrics
        )

    def _create_subset_metric_table_query_univariate(
        self,
        metric_table_name: str,
        segment: str,
        metric: Metric,
        analysis_basis: AnalysisBasis,
        period: AnalysisPeriod,
        discrete_metrics: bool = False,
    ) -> str:
        """Creates a SQL query string to pull a single metric for a segment/analysis"""

        metric_names = set()
        # select placeholder column for metrics without select statement
        # since metrics that don't appear in the df are skipped
        # e.g., metrics with depends on such as population ratio metrics
        empty_metric_names = []
        dependency_metric_tables = set()
        if metric.depends_on:
            empty_metric_names.append(f"NULL AS {metric.name}")
            for dependency in metric.depends_on:
                metric_names.add(dependency.metric.name)
            if discrete_metrics:
                window = int(metric_table_name.split("_")[-1])
                dependency_metric_tables = {
                    t
                    for t in self._depends_on_table_names(metric, period, window, analysis_basis)
                    if t != metric_table_name
                }
        else:
            metric_names.add(metric.name)

        # dependency_joins will be "" if not discrete metrics or no depends_on
        dependency_joins = "\n".join(
            [
                dedent(f"""
                LEFT JOIN `{table}`
                USING (
                    analysis_id,
                    branch,
                    enrollment_date,
                    num_enrollment_events,
                    analysis_window_start,
                    analysis_window_end
                )
            """)
                for table in dependency_metric_tables
            ]
        )
        query = dedent(
            f"""
        SELECT branch, {", ".join(list(metric_names) + empty_metric_names)}
        FROM `{metric_table_name}` m
        {dependency_joins}
        WHERE {" IS NOT NULL AND ".join(list(metric_names) + [""])[:-1]}
        """
        )

        query += self._basis_and_segment_filter(segment, analysis_basis)

        return query

    def _basis_and_segment_filter(self, segment: str, analysis_basis: AnalysisBasis) -> str:
        """Builds the analysis-basis and segment WHERE clauses shared by metric-table
        and population-table subset queries."""
        if analysis_basis == AnalysisBasis.ENROLLMENTS:
            basis_filter = """enrollment_date IS NOT NULL"""
        elif analysis_basis == AnalysisBasis.EXPOSURES:
            basis_filter = """enrollment_date IS NOT NULL AND m.exposure_date IS NOT NULL"""
        else:
            raise ValueError(
                f"AnalysisBasis {analysis_basis} not valid"
                + f"Allowed values are: {[AnalysisBasis.ENROLLMENTS, AnalysisBasis.EXPOSURES]}"
            )

        filter_clause = basis_filter

        if segment != "all":
            filter_clause += dedent(
                f"""
            AND m.{segment} = TRUE"""
            )

        return filter_clause

    def _create_population_subset_query(
        self,
        segment: str,
        analysis_basis: AnalysisBasis,
    ) -> str:
        """Creates a SQL query string to pull the full enrolled population for a
        segment/analysis basis directly from the enrollments table, independent of
        any particular metric's null values."""
        normalized_slug = bq_normalize_name(self.config.experiment.normandy_slug)
        enrollments_table_name = f"{self.project}.{self.dataset}.enrollments_{normalized_slug}"

        query = dedent(
            f"""
        SELECT branch
        FROM `{enrollments_table_name}` m
        WHERE """
        )

        return query + self._basis_and_segment_filter(segment, analysis_basis)

    def _covariate_table_metric_name(
        self,
        during_metric: Metric,
        covariate_metric_name: str,
        covariate_period: AnalysisPeriod,
        discrete_metrics: bool,
    ) -> str | None:
        """Resolves the ``metric`` argument for the preenrollment covariate table name.

        Discrete metric tables are partitioned by data source (see calculate_metric_for_ds),
        so the covariate table is named using the data source name of the covariate metric --
        the table that actually contains the covariate metric's column. For non-discrete
        analyses tables are not partitioned by data source, so no metric component is used.
        """
        if not discrete_metrics:
            return None

        # the covariate may be configured as a different metric than the during-experiment
        # metric; look it up in the covariate period to use its own data source
        if covariate_metric_name != during_metric.name:
            covariate_metric = next(
                (
                    summary.metric
                    for summary in self.config.metrics.get(covariate_period, [])
                    if summary.metric.name == covariate_metric_name
                ),
                None,
            )
            if covariate_metric is not None:
                return covariate_metric.data_source.name

        return during_metric.data_source.name

    def _create_subset_metric_table_query_covariate(
        self,
        metric_table_name: str,
        segment: str,
        metric: Metric,
        analysis_basis: AnalysisBasis,
        covariate_period: AnalysisPeriod,
        covariate_metric_name: str,
        period: AnalysisPeriod,
        discrete_metrics: bool = False,
    ) -> str:
        """Creates a SQL query string to pull a during-experiment metric and join on a
        pre-enrollment covariate for a segment/analysis"""

        if metric.depends_on:
            raise ValueError(
                "metrics with dependencies are not currently supported for covariate adjustment"
            )

        metric_name = self._covariate_table_metric_name(
            metric, covariate_metric_name, covariate_period, discrete_metrics
        )
        covariate_table_name = self._table_name(
            covariate_period.value, 1, analysis_basis=AnalysisBasis.ENROLLMENTS, metric=metric_name
        )

        if not self.bigquery.column_exists_in_table(covariate_table_name, covariate_metric_name):
            log_msg = (
                f"Covariate adjustment table {covariate_table_name} does not exist "
                f"(or `{covariate_metric_name}` not found in table), "
                f"falling back to unadjusted inferences"
            )
            logger.warning(
                log_msg,
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                    "metric": metric.name,
                    "analysis_basis": analysis_basis.value,
                    "segment": segment,
                    "analysis_period": period.value,
                },
            )
            return self._create_subset_metric_table_query_univariate(
                metric_table_name, segment, metric, analysis_basis, period
            )

        preenrollment_metric_select = f"pre.{covariate_metric_name} AS {covariate_metric_name}_pre"
        from_expression = dedent(
            f"""`{metric_table_name}` during
            LEFT JOIN `{covariate_table_name}` pre
            USING (analysis_id, branch)"""
        )

        query = dedent(
            f"""
        SELECT
            during.branch,
            during.{metric.name},
            {preenrollment_metric_select}
        FROM (
            {from_expression}
        )
        WHERE during.{metric.name} IS NOT NULL AND
        """
        )

        if analysis_basis == AnalysisBasis.ENROLLMENTS:
            basis_filter = """during.enrollment_date IS NOT NULL"""
        elif analysis_basis == AnalysisBasis.EXPOSURES:
            basis_filter = (
                """during.enrollment_date IS NOT NULL AND during.exposure_date IS NOT NULL"""
            )
        else:
            raise ValueError(
                f"AnalysisBasis {analysis_basis} not valid"
                + f"Allowed values are: {[AnalysisBasis.ENROLLMENTS, AnalysisBasis.EXPOSURES]}"
            )

        query += basis_filter

        if segment != "all":
            segment_filter = dedent(
                f"""
            AND during.{segment} = TRUE"""
            )
            query += segment_filter

        return query

    def _depends_on_table_names(
        self,
        metric: Metric,
        period: AnalysisPeriod,
        window_index: int,
        analysis_basis: AnalysisBasis,
    ) -> list[str]:
        """Returns the metrics tables of a `depends_on` metric's dependencies, in dependency
        order, for discrete-metrics mode. The subset metrics query uses the first table and
        LEFT JOINs the second table."""
        return [
            self._table_name(
                period.value, window_index, analysis_basis, dependency.metric.data_source.name
            )
            for dependency in metric.depends_on
        ]

    def _subset_metric_table_prerequisites(
        self,
        summary: Summary,
        metric_table_name: str,
        analysis_basis: AnalysisBasis,
        period: AnalysisPeriod,
        discrete_metrics: bool,
    ) -> set[str]:
        """Returns the BigQuery table names referenced by a subset_metric_table query
        that are NOT already covered by the metric_table_name positional arg.

        Used to build explicit Dask ordering edges so readers never run before their
        writers, regardless of parallel-scheduler ordering.
        """
        prereqs: set[str] = set()

        if covariate_params := summary.statistic.params.get("covariate_adjustment", False):  # type: ignore[attr-defined]
            covariate_period = AnalysisPeriod(covariate_params["period"])
            if covariate_period != period and period not in PREENROLLMENT_PERIODS:
                covariate_metric_name = covariate_params.get("metric", summary.metric.name)
                metric_name = self._covariate_table_metric_name(
                    summary.metric, covariate_metric_name, covariate_period, discrete_metrics
                )
                prereqs.add(
                    self._table_name(
                        covariate_period.value, 1, AnalysisBasis.ENROLLMENTS, metric=metric_name
                    )
                )

        if discrete_metrics and summary.metric.depends_on:
            window = int(metric_table_name.split("_")[-1])
            prereqs.update(
                t
                for t in self._depends_on_table_names(
                    summary.metric, period, window, analysis_basis
                )
                if t != metric_table_name
            )

        return prereqs

    def check_runnable(self, current_date: datetime | None = None) -> bool:
        if self.config.experiment.normandy_slug is None:
            # some experiments do not have a normandy slug
            raise errors.NoSlugException()

        if self.config.experiment.skip:
            raise errors.ExplicitSkipException(self.config.experiment.normandy_slug)

        if self.config.experiment.is_high_population:
            raise errors.HighPopulationException(self.config.experiment.normandy_slug)

        if not self.config.experiment.enrollment_period:
            raise errors.NoEnrollmentPeriodException(self.config.experiment.normandy_slug)

        if self.config.experiment.start_date is None:
            raise errors.NoStartDateException(self.config.experiment.normandy_slug)

        if (
            current_date
            and self.config.experiment.end_date
            and self.config.experiment.end_date < current_date
        ):
            print(f"Experiment is over: {current_date} past {self.config.experiment.end_date}")
            raise errors.EndedException(self.config.experiment.normandy_slug)

        if self.config.experiment.is_rollout:
            raise errors.RolloutSkipException(self.config.experiment.normandy_slug)

        if (
            self.config.experiment.app_name
            and self.config.experiment.app_name not in PLATFORM_CONFIGS
        ):
            raise errors.UnsupportedApplicationException(
                self.config.experiment.normandy_slug,
                self.config.experiment.app_name,
            )

        return True

    def resolve_use_glean_ids(self, use_glean_ids: bool) -> bool:
        """Safety check for `use_glean_ids`: use glean IDs if requested,
        or if the experiment starts on or after GLEAN_IDS_AS_DEFAULT_THRESHOLD.

        Only applies to legacy (normandy) enrollments; other platforms already use
        Glean IDs, and their data sources don't set `glean_client_id_column`, so we
        want to ensure we don't change their behavior at all.
        """
        enrollments_query_type = (
            self.config.experiment.enrollments_query_type
            or PLATFORM_CONFIGS[self.config.experiment.app_name].enrollments_query_type
        )
        if enrollments_query_type != EnrollmentsQueryType.NORMANDY:
            if use_glean_ids:
                logger.warning(
                    f"Ignoring use_glean_ids for {self.config.experiment.normandy_slug}: "
                    f"only applies to {EnrollmentsQueryType.NORMANDY.value} enrollments"
                )
            return False
        start_date = self.config.experiment.start_date
        return use_glean_ids or (
            GLEAN_IDS_AS_DEFAULT_THRESHOLD is not None
            and start_date is not None
            and start_date >= GLEAN_IDS_AS_DEFAULT_THRESHOLD
        )

    def _app_id_to_bigquery_dataset(self, app_id: str) -> str:
        return re.sub(r"[^a-zA-Z0-9]", "_", app_id).lower()

    def validate(
        self,
        use_glean_ids: bool = False,
        metric_slugs: list[str] | None = None,
        use_cloud_function: bool = True,
    ) -> int:
        """Validates enrollments and metrics queries for an experiment.

        Returns (int) the amount of data to be processed by the metrics query.
            If there are multiple metrics queries, this returns the highest processing estimate.
            -1 indicates that there is no data processing estimate available.
        """
        experiment_slug = self.config.experiment.normandy_slug
        self.check_runnable()
        assert self.config.experiment.start_date is not None  # for mypy
        use_glean_ids = self.resolve_use_glean_ids(use_glean_ids)

        dates_enrollment = self.config.experiment.enrollment_period + 1

        if self.config.experiment.end_date is not None:
            end_date = self.config.experiment.end_date
            analysis_length_dates = (
                (end_date - self.config.experiment.start_date).days - dates_enrollment + 1
            )
        else:
            analysis_length_dates = 21  # arbitrary
            end_date = self.config.experiment.start_date + timedelta(
                days=analysis_length_dates + dates_enrollment - 1
            )

        if analysis_length_dates < 0:
            logging.error(
                "Proposed enrollment longer than analysis dates length:" + f"{experiment_slug}"
            )
            raise Exception("Cannot validate experiment")

        limits = TimeLimits.for_single_analysis_window(
            last_date_full_data=end_date.strftime("%Y-%m-%d"),
            analysis_start_days=0,
            analysis_length_dates=analysis_length_dates,
            first_enrollment_date=self.config.experiment.start_date.strftime("%Y-%m-%d"),
            num_dates_enrollment=dates_enrollment,
        )

        exp = Experiment(
            experiment_slug=experiment_slug,
            start_date=self.config.experiment.start_date.strftime("%Y-%m-%d"),
            app_id=self._app_id_to_bigquery_dataset(self.config.experiment.app_id),
            analysis_unit=self.config.experiment.analysis_unit,
        )

        metrics: set[Metric] = set()
        for v in self.config.metrics.values():
            for metric_config in v:
                if metric_config.metric.select_expression:
                    metrics.add(
                        Metric.from_metric_config(metric_config.metric).to_mozanalysis_metric()
                    )

        exposure_signal = None
        if self.config.experiment.exposure_signal:
            exposure_signal = ExposureSignal.from_exposure_signal_config(
                self.config.experiment.exposure_signal
            )
            exposure_signal = exposure_signal.to_mozanalysis_exposure_signal(limits)

        segments = []
        for segment in self.config.experiment.segments:
            segments.append(Segment.from_segment_config(segment).to_mozanalysis_segment())

        enrollments_sql = exp.build_enrollments_query(
            limits,
            self.config.experiment.enrollments_query_type
            or PLATFORM_CONFIGS[self.config.experiment.app_name].enrollments_query_type,
            self.config.experiment.enrollment_query,
            None,
            exposure_signal,
            segments,
            self.config.experiment.sample_size or None,
            use_glean_ids=use_glean_ids,
        )

        self._write_sql_output(f"enrollments_{bq_normalize_name(experiment_slug)}", enrollments_sql)

        bytes_processed = dry_run_query(enrollments_sql, use_cloud_function=use_cloud_function)
        logger.info(f"Dry running enrollments query for {experiment_slug}:")
        logger.info(enrollments_sql)
        if bytes_processed and bytes_processed > 0:
            tb_processed = bytes_processed / 1024 / 1024 / 1024 / 1024
            logger.info(f"Enrollments query will process {round(tb_processed, 2)} TB")

        metrics_tb = 0.0
        if not metric_slugs:
            output_loc = f"metrics_{bq_normalize_name(experiment_slug)}"
            logger.info(f"Dry running metrics query for {experiment_slug}")
            metrics_tb = self.validate_metric_query(
                exp, metrics, limits, output_loc, use_glean_ids, use_cloud_function
            )
        else:
            selected_metrics = [m for m in metrics if m.name in metric_slugs]
            metrics_tb_async_list = []
            # dry run up to 8 metrics at a time
            num_procs = min(len(selected_metrics), 8)
            with Pool(num_procs) as pool:
                for i, metric in enumerate(selected_metrics):
                    output_loc = f"metrics_{bq_normalize_name(experiment_slug)}_{metric.name}"
                    logger.info(
                        f"Dry running metric [{metric.name}] query for {experiment_slug}"
                        f"({i + 1} of {len(metric_slugs)})"
                    )
                    metrics_tb_async_list.append(
                        pool.apply_async(
                            self.validate_metric_query,
                            (exp, [metric], limits, output_loc, use_glean_ids, use_cloud_function),
                        )
                    )
            # ensure we have all the async results, then get the max value
            metrics_tb_list = [m.get() for m in metrics_tb_async_list]
            metrics_tb = max(metrics_tb_list, default=0.0)

            logger.info(f"Validation complete: {len(metrics)} metric queries printed above.")

        return round(metrics_tb)

    def validate_metric_query(
        self,
        experiment: Experiment,
        metrics: Iterable[Metric],
        limits: TimeLimits,
        output_loc: str,
        use_glean_ids: bool = False,
        use_cloud_function: bool = True,
    ) -> float:
        metrics_sql = experiment.build_metrics_query(
            metrics,
            limits,
            "enrollments_table",
            AnalysisBasis.ENROLLMENTS,
            None,
            False,
            use_glean_ids,
        )

        # enrollments_table doesn't get created when performing a dry run;
        # the metrics SQL is modified to include a subquery for a mock enrollments_table
        # A UNION ALL is required here otherwise the dry run fails with
        # "cannot query over table without filter over columns"
        metrics_sql = metrics_sql.replace(
            "WITH analysis_windows AS (",
            """WITH enrollments_table AS (
                SELECT '00000' AS analysis_id,
                    'test' AS branch,
                    DATE('2020-01-01') AS enrollment_date,
                    DATE('2020-01-01') AS exposure_date,
                    1 AS num_enrollment_events,
                    1 AS num_exposure_events
                UNION ALL
                SELECT '00000' AS analysis_id,
                    'test' AS branch,
                    DATE('2020-01-01') AS enrollment_date,
                    DATE('2020-01-01') AS exposure_date,
                    1 AS num_enrollment_events,
                    1 AS num_exposure_events
            ), analysis_windows AS (""",
        )

        self._write_sql_output(output_loc, metrics_sql)

        bytes_processed = dry_run_query(metrics_sql, use_cloud_function=use_cloud_function)
        logger.info(metrics_sql)

        if bytes_processed and bytes_processed > 0:
            tb_processed = bytes_processed / 1024 / 1024 / 1024 / 1024
            logger.info(f"Metrics query will process {round(tb_processed, 2)} TB")
            return tb_processed

        return -1

    @dask.delayed
    def save_statistics(
        self,
        segment_results: list[dict[str, Any]],
        metric_table: str,
    ):
        """Write statistics to BigQuery."""
        job_config = bigquery.LoadJobConfig()
        job_config.schema = StatisticResult.bq_schema
        job_config.write_disposition = WriteDisposition.WRITE_TRUNCATE

        statistics_table = f"statistics_{metric_table}"

        try:
            # wait for the job to complete
            self.bigquery.load_table_from_json(
                segment_results,
                statistics_table,
                job_config=job_config,
                experiment_slug=self.config.experiment.normandy_slug,
                labels={"schema_version": StatisticResult.SCHEMA_VERSION},
            )
        except BadRequest as e:
            # There was a mismatch between the segment_results root dict
            # structure and the schema expected by bigquery. This error is
            # rather opaque, so we will do some extra manual logging to help
            # debugging these cases before re-raising the original exception.
            error_msg = """
            A BadRequest error from BigQuery likely indicates a mismatch between
            the statistics results data and the expected schema.
            """
            # logger.error(f"Expected schema: {StatisticResult.bq_schema}")
            # logger.error(f"Data received: {segment_results}")
            ve = ValueError(error_msg)
            logger.exception(
                str(ve),
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                },
            )
            raise ve from e
        except Exception as e:
            logger.exception(
                str(e),
                extra={
                    "experiment": self.config.experiment.normandy_slug,
                },
            )
            raise

    def run(
        self,
        current_date: datetime,
        dry_run: bool = False,
        statistics_only: bool = False,
        use_glean_ids: bool = False,
        discrete_metrics: bool = False,
        metric_slugs: list[str] | None = None,
    ) -> None:
        """
        Run analysis using mozanalysis for a specific experiment.
        """
        global _dask_cluster
        self.start_time = datetime.now(tz=pytz.utc)
        logger.info(
            f"Analysis.run invoked at {self.start_time}"
            f" for experiment {self.config.experiment.normandy_slug} and date {current_date.date()}"
        )

        self.check_runnable(current_date)
        assert self.config.experiment.start_date is not None  # for mypy
        use_glean_ids = self.resolve_use_glean_ids(use_glean_ids)

        # make sure enrollment is actually ended (and enrollment is not manually overridden)
        if (
            self.config.experiment.experiment.type == "v6"
            and self.config.experiment.enrollment_end_date is None
        ) and (
            self.config.experiment.proposed_enrollment
            == self.config.experiment.experiment.proposed_enrollment
            and self.config.experiment.enrollment_end_date
            == self.config.experiment.experiment.enrollment_end_date
            and self.config.experiment.experiment_spec.enrollment_period is None
        ):
            raise errors.EnrollmentNotCompleteException(self.config.experiment.normandy_slug)

        self.ensure_enrollments(current_date, use_glean_ids=use_glean_ids)

        # set up dask
        _dask_cluster = _dask_cluster or LocalCluster(
            dashboard_address=DASK_DASHBOARD_ADDRESS,
            processes=True,
            threads_per_worker=1,
            n_workers=DASK_N_PROCESSES,
        )
        client = Client(_dask_cluster)

        results = []
        metric_table_writers: dict[str, Delayed] = {}
        # track missing metrics tables for statistics-only so depends_on metrics can skip
        # without a second existence check
        missing_metric_tables: set[str] = set()

        if self.log_config:
            log_plugin = LogPlugin(self.log_config)
            client.register_plugin(log_plugin)

            # add profiling plugins
            # resource_profiling_plugin = ResourceProfilingPlugin(
            #     scheduler=_dask_cluster.scheduler,
            #     project_id=self.log_config.log_project_id,
            #     dataset_id=self.log_config.log_dataset_id,
            #     table_id=self.log_config.task_profiling_log_table_id,
            #     experiment=self.config.experiment.normandy_slug,
            # )
            # _dask_cluster.scheduler.add_plugin(resource_profiling_plugin)

            # task_monitoring_plugin = TaskMonitoringPlugin(
            #     scheduler=_dask_cluster.scheduler,
            #     project_id=self.log_config.log_project_id,
            #     dataset_id=self.log_config.log_dataset_id,
            #     table_id=self.log_config.task_monitoring_log_table_id,
            #     experiment=self.config.experiment.normandy_slug,
            # )
            # _dask_cluster.scheduler.add_plugin(task_monitoring_plugin)

        for period in self.config.metrics:
            if period not in self.analysis_periods:
                logger.info(f"Skipping {period};")
                continue

            stats_results = []
            segment_results = StatisticResultCollection.model_validate([])
            time_limits = self._get_timelimits_if_ready(period, current_date)

            if time_limits is None:
                logger.info(
                    "Skipping %s (%s); not ready [ENROLLMENT END: %s, CURRENT: %s]",
                    self.config.experiment.normandy_slug,
                    period.value,
                    (
                        self.config.experiment.enrollment_end_date.strftime("%Y-%m-%d")
                        if self.config.experiment.enrollment_end_date is not None
                        else "None"
                    ),
                    current_date.strftime("%Y-%m-%d"),
                )
                continue

            exp = Experiment(
                experiment_slug=self.config.experiment.normandy_slug,
                start_date=self.config.experiment.start_date.strftime("%Y-%m-%d"),
                app_id=self._app_id_to_bigquery_dataset(self.config.experiment.app_id),
                analysis_unit=self.config.experiment.analysis_unit,
            )

            analysis_bases = []
            period_has_metric_slugs = False

            for m in self.config.metrics[period]:
                if not metric_slugs:
                    period_has_metric_slugs = True
                elif metric_slugs and m.metric.name in metric_slugs:
                    period_has_metric_slugs = True
                    # for ratio metrics, ensure dependency metrics are not omitted
                    if m.metric.depends_on:
                        for summary in m.metric.depends_on:
                            if summary.metric.name not in metric_slugs:
                                logger.warning(
                                    f"`{m.metric.name}` requested without all dependency metrics"
                                    f" ... Adding `{summary.metric.name}`"
                                )
                                metric_slugs.append(summary.metric.name)

                for analysis_basis in m.metric.analysis_bases:
                    analysis_bases.append(analysis_basis)

            if not period_has_metric_slugs:
                logger.warning(
                    f"Skipping {period}; provided metric_slugs not found in period: {metric_slugs}"
                )
                continue

            analysis_bases = list(set(analysis_bases))

            if len(analysis_bases) == 0:
                continue

            segment_labels = ["all"] + [s.name for s in self.config.experiment.segments]
            # Derive the analysis window length (in days) from TimeLimits so that
            # normalize_over_analysis_period scales correctly for every period (day=1, week=7,
            # days28=28, overall=N, preenrollment_week=7, preenrollment_days28=28). All windows
            # in a period share the same length; start/end are inclusive days since enrollment,
            # so length = end - start + 1. (TimeLimits has no `analysis_length_dates` attribute.)
            last_window = time_limits.analysis_windows[-1]
            analysis_length_dates = last_window.end - last_window.start + 1

            for analysis_basis in analysis_bases:
                segment_data: DataFrame
                metrics_results = []
                all_metrics_by_ds: dict[str, list[str]] = {}
                if not discrete_metrics:
                    metrics_table = self.calculate_metrics(
                        exp,
                        time_limits,
                        period,
                        analysis_basis,
                        dry_run or statistics_only,
                        use_glean_ids=use_glean_ids,
                        metric_slugs=metric_slugs,
                    )
                    metrics_results.append(metrics_table)
                    # calculate_metrics returns a Delayed — compute the table name eagerly so we
                    # can register it for Dask dependency wiring before any readers are created.
                    metrics_table_name = self._table_name(
                        period.value,
                        len(time_limits.analysis_windows),
                        analysis_basis=analysis_basis,
                    )
                    metric_table_writers[metrics_table_name] = metrics_table

                    if dry_run:
                        results.append(metrics_table)

                        logger.info(
                            "Not calculating statistics %s (%s); dry run",
                            self.config.experiment.normandy_slug,
                            period.value,
                        )
                        continue

                    if statistics_only and not self.bigquery.table_exists(metrics_table_name):
                        logger.warning(
                            f"Cannot compute only statistics for period {period.value}; "
                            "metric table does not exist!",
                            extra={
                                "experiment": self.config.experiment.normandy_slug,
                                "analysis_basis": analysis_basis.value,
                                "analysis_period": period.value,
                            },
                        )
                        continue

                    for segment in segment_labels:
                        for summary in self.config.metrics[period]:
                            if (
                                summary.metric.analysis_bases != analysis_basis
                                and analysis_basis not in summary.metric.analysis_bases
                            ):
                                continue

                            prereq_tables = self._subset_metric_table_prerequisites(
                                summary, metrics_table_name, analysis_basis, period, False
                            )
                            prereqs = [
                                metric_table_writers[t]
                                for t in prereq_tables
                                if t in metric_table_writers
                            ]
                            subset_delayed = self.subset_metric_table(
                                metrics_table,
                                segment,
                                summary,
                                analysis_basis,
                                period,
                                False,
                            )
                            segment_data = (
                                bind(subset_delayed, prereqs) if prereqs else subset_delayed
                            )

                            segment_results.root += self.calculate_statistics(
                                summary,
                                segment_data,
                                segment,
                                analysis_basis,
                                analysis_length_dates,
                                period,
                            ).model_dump(warnings=False)

                        segment_results.root += self.counts(
                            self.population_subset_table(segment, analysis_basis),
                            segment,
                            analysis_basis,
                        ).model_dump(warnings=False)

                    # done with analysis_basis: publish metrics view
                    # bind ensures publish_view runs after the metric table is written
                    results.append(
                        bind(
                            self.publish_view(period, analysis_basis=analysis_basis.value),
                            metrics_results,
                        )
                    )

                else:
                    # convert metric configurations to mozanalysis metrics
                    summary_metrics: list[Summary] = [
                        m
                        for m in self.config.metrics[period]
                        if (
                            m.metric.analysis_bases == analysis_basis
                            or analysis_basis in m.metric.analysis_bases
                        )
                        and (metric_slugs is None or m.metric.name in metric_slugs)
                    ]
                    # metrics with depends_on have no select_expression and are handled separately
                    config_metrics: set[Metric] = (
                        {
                            Metric.from_metric_config(m.metric).to_mozanalysis_metric()
                            for m in summary_metrics
                            if m.metric.name in metric_slugs
                            and m.metric.select_expression is not None
                        }
                        if metric_slugs
                        else {
                            Metric.from_metric_config(m.metric).to_mozanalysis_metric()
                            for m in summary_metrics
                            if m.metric.select_expression is not None
                        }
                    )

                    metrics_by_ds = partition_metrics_by_data_source(config_metrics)

                    # create the full list of metrics to compute
                    # metrics = config_metrics
                    logger.debug(f"COMPUTING METRICS: {[m.name for m in config_metrics]}")
                    counted_segments: set[str] = set()
                    for data_source, ds_metrics in metrics_by_ds.items():
                        metric_table = self.calculate_metric_for_ds(
                            exp,
                            time_limits,
                            period,
                            analysis_basis,
                            ds_metrics,
                            dry_run or statistics_only,
                        )
                        metrics_results.append(metric_table)
                        # calculate_metric_for_ds returns a Delayed — compute the table name eagerly
                        # so we can register it as a Dask dep before trying to read from it.
                        metric_table_name = self._table_name(
                            period.value,
                            len(time_limits.analysis_windows),
                            analysis_basis=analysis_basis,
                            metric=data_source.name,
                        )
                        metric_table_writers[metric_table_name] = metric_table

                        # get sanity metrics for this data source (to include in view)
                        all_metrics_by_ds[data_source.name] = [
                            m.name
                            for m in (
                                ds_metrics
                                + data_source.get_sanity_metrics(
                                    self.config.experiment.normandy_slug
                                )
                            )
                        ]

                        if dry_run:
                            results.append(metric_table)

                            logger.info(
                                "Not calculating statistics %s (%s); dry run",
                                self.config.experiment.normandy_slug,
                                period.value,
                            )
                            continue

                        if statistics_only and not self.bigquery.table_exists(metric_table_name):
                            missing_metric_tables.add(metric_table_name)
                            for metric in ds_metrics:
                                logger.warning(
                                    f"Cannot compute only statistics for period {period.value};"
                                    "metrics table doesn't exist"
                                    f"for data source {data_source.name}!",
                                    extra={
                                        "experiment": self.config.experiment.normandy_slug,
                                        "metric": metric.name,
                                        "analysis_basis": analysis_basis.value,
                                        "analysis_period": period.value,
                                    },
                                )
                            continue

                        for segment in segment_labels:
                            for summary in summary_metrics:
                                if not (
                                    summary.metric.name in [m.name for m in ds_metrics]
                                    and summary.statistic
                                ):
                                    # metric not part of current data source
                                    continue

                                prereq_tables = self._subset_metric_table_prerequisites(
                                    summary, metric_table_name, analysis_basis, period, True
                                )
                                prereqs = [
                                    metric_table_writers[t]
                                    for t in prereq_tables
                                    if t in metric_table_writers
                                ]
                                subset_delayed = self.subset_metric_table(
                                    metric_table,
                                    segment,
                                    summary,
                                    analysis_basis,
                                    period,
                                    True,
                                )
                                segment_data = (
                                    bind(subset_delayed, prereqs) if prereqs else subset_delayed
                                )

                                segment_results.root += self.calculate_statistics(
                                    summary,
                                    segment_data,
                                    segment,
                                    analysis_basis,
                                    analysis_length_dates,
                                    period,
                                ).model_dump(warnings=False)

                            if segment not in counted_segments:
                                segment_results.root += self.counts(
                                    self.population_subset_table(segment, analysis_basis),
                                    segment,
                                    analysis_basis,
                                ).model_dump(warnings=False)
                                counted_segments.add(segment)

                    # metrics are done: now iterate over the depends_on metrics
                    for summary in summary_metrics:
                        if not summary.metric.depends_on or dry_run:
                            continue

                        # base the subset query on a dependency's own metrics table rather than
                        # whichever data source the loop above happened to visit last
                        dependency_tables = self._depends_on_table_names(
                            summary.metric,
                            period,
                            len(time_limits.analysis_windows),
                            analysis_basis,
                        )
                        base_table_name = dependency_tables[0]
                        if missing := missing_metric_tables.intersection(dependency_tables):
                            logger.warning(
                                f"Cannot compute only statistics for period {period.value}; "
                                f"metrics table(s) {sorted(missing)} do not exist "
                                f"for dependency of {summary.metric.name}!",
                                extra={
                                    "experiment": self.config.experiment.normandy_slug,
                                    "metric": summary.metric.name,
                                    "analysis_basis": analysis_basis.value,
                                    "analysis_period": period.value,
                                },
                            )
                            continue

                        prereq_tables = self._subset_metric_table_prerequisites(
                            summary, base_table_name, analysis_basis, period, True
                        )
                        prereqs = [
                            metric_table_writers[t]
                            for t in prereq_tables
                            if t in metric_table_writers
                        ]
                        for segment in segment_labels:
                            subset_delayed = self.subset_metric_table(
                                metric_table_writers.get(base_table_name, base_table_name),
                                segment,
                                summary,
                                analysis_basis,
                                period,
                                True,
                            )
                            segment_data = (
                                bind(subset_delayed, prereqs) if prereqs else subset_delayed
                            )

                            segment_results.root += self.calculate_statistics(
                                summary,
                                segment_data,
                                segment,
                                analysis_basis,
                                analysis_length_dates,
                                period,
                            ).model_dump(warnings=False)

                    # done with analysis_basis: publish metrics view for successful metrics only
                    filtered_dict = _successful_metrics_dict(metrics_results, all_metrics_by_ds)
                    results.append(
                        self.publish_view(
                            period,
                            analysis_basis=analysis_basis.value,
                            metrics_dict=filtered_dict,
                        )
                    )

            # done with period: save statistics results to table
            result = self.save_statistics(
                segment_results.model_dump(warnings=False),
                self._table_name(period.value, len(time_limits.analysis_windows), statistics=True),
            )
            results.append(result)
            stats_results.append(result)

            # done with period: publish statistic view
            results.append(
                bind(
                    self.publish_view(period, table_prefix="statistics"),
                    [stats_results],
                )
            )

        # submit all tasks, and log errors for failed tasks
        result_futures = client.compute(results)
        for future in as_completed(result_futures):
            if future.status != "error":
                continue
            try:
                future.result()
            except Exception:
                # we already logged any exceptions inside the delayed function, so just continue
                continue

    def enrollments_query(self, time_limits: TimeLimits, use_glean_ids: bool = False) -> str:
        """Returns the enrollments SQL query."""
        exp = Experiment(
            experiment_slug=self.config.experiment.normandy_slug,
            start_date=self.config.experiment.start_date.strftime("%Y-%m-%d"),
            app_id=self._app_id_to_bigquery_dataset(self.config.experiment.app_id),
            analysis_unit=self.config.experiment.analysis_unit,
        )

        exposure_signal = None
        if self.config.experiment.exposure_signal:
            exposure_signal = ExposureSignal.from_exposure_signal_config(
                self.config.experiment.exposure_signal
            )
            exposure_signal = exposure_signal.to_mozanalysis_exposure_signal(time_limits)

        segments = []
        for segment in self.config.experiment.segments:
            segments.append(Segment.from_segment_config(segment).to_mozanalysis_segment())

        return exp.build_enrollments_query(
            time_limits,
            self.config.experiment.enrollments_query_type
            or PLATFORM_CONFIGS[self.config.experiment.app_name].enrollments_query_type,
            self.config.experiment.enrollment_query,
            None,
            exposure_signal,
            segments,
            self.config.experiment.sample_size or None,
            use_glean_ids=self.resolve_use_glean_ids(use_glean_ids),
        )

    def ensure_enrollments(self, current_date: datetime, use_glean_ids: bool = False) -> None:
        """Ensure that enrollment tables for experiment are up-to-date or re-create."""
        time_limits = self._get_timelimits_if_ready(AnalysisPeriod.DAY, current_date)

        if time_limits is None:
            logger.info(
                "Skipping enrollments for %s; not ready", self.config.experiment.normandy_slug
            )
            return

        if self.config.experiment.start_date is None:
            raise errors.NoStartDateException(self.config.experiment.normandy_slug)

        normalized_slug = bq_normalize_name(self.config.experiment.normandy_slug)
        enrollments_table = f"enrollments_{normalized_slug}"

        logger.info(f"Create {enrollments_table}")
        enrollments_sql = self.enrollments_query(
            time_limits=time_limits, use_glean_ids=use_glean_ids
        )

        try:
            self._write_sql_output(enrollments_table, enrollments_sql)
            results = self.bigquery.execute(
                enrollments_sql,
                enrollments_table,
                WriteDisposition.WRITE_EMPTY,
                experiment_slug=self.config.experiment.normandy_slug,
            )
            logger.info(enrollments_sql)
            logger.info(
                "Enrollment query cost: " + f"{results.slot_millis * COST_PER_SLOT_MS}",
            )
        except Conflict:
            pass
