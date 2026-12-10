import datetime as dt
import json
import logging
import re
from pathlib import Path
from unittest.mock import MagicMock

import jsonschema
import numpy as np
import pandas as pd
import pytest
from metric_config_parser.experiment import Branch, BucketConfig, Experiment
from metric_config_parser.metric import AnalysisPeriod
from mozanalysis.bayesian_stats.bayesian_bootstrap import get_bootstrap_samples
from mozilla_nimbus_schemas.jetstream import AnalysisBasis

from jetstream.errors import StatisticComputationException
from jetstream.statistics import (
    Binomial,
    BootstrapMean,
    Count,
    Deciles,
    EmpiricalCDF,
    KernelDensityEstimate,
    LinearModelMean,
    LinearModelPopulationRatio,
    PerClientDAUImpact,
    PopulationRatio,
    StatisticResult,
    Sum,
    _make_grid,
)


@pytest.fixture
def wine():
    return pd.read_csv(Path(__file__).parent / "data/wine.data").rename(
        columns={"cultivar": "branch"}
    )


class SAME_DF:
    # Needed in order for `Mock.assert_called_with` to compare dataframe arguments
    # for equality. See https://stackoverflow.com/questions/44640717/python-unit-test-mock-valueerror-the-truth-value-of-a-dataframe-is-ambiguous
    # for more information
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def __eq__(self, other):
        return isinstance(other, pd.DataFrame) and other.equals(self.df)

    def __repr__(self):
        return repr(self.df)


class TestStatistics:
    def test_summary_from_config_injects_analysis_period_length(self):
        """normalize_over_analysis_period must receive the experiment's analysis period length
        on the resulting pre-treatment instance. Otherwise values are divided by the default
        of 1 (a no-op) and weekly/overall metrics are not scaled down."""
        from metric_config_parser.metric import Metric as ConfigMetric
        from metric_config_parser.metric import Summary as ConfigSummary
        from metric_config_parser.pre_treatment import PreTreatmentReference
        from metric_config_parser.statistic import Statistic as ConfigStatistic

        from jetstream.statistics import Summary

        summary_config = ConfigSummary(
            metric=ConfigMetric(
                name="dau_per_1000_clients", data_source=None, select_expression="1"
            ),
            statistic=ConfigStatistic(name="bootstrap_mean", params={}),
            pre_treatments=[PreTreatmentReference(name="normalize_over_analysis_period", args={})],
        )

        summary = Summary.from_config(summary_config, 7, AnalysisPeriod.WEEK)

        (pre_treatment,) = summary.pre_treatments
        assert pre_treatment.analysis_period_length == 7

        # the pre-treatment actually scales values by the period length (7-day week)
        df = pd.DataFrame({"dau_per_1000_clients": [1400.0, 7000.0]})
        out = pre_treatment.apply(df, "dau_per_1000_clients")
        assert list(out["dau_per_1000_clients"]) == [200.0, 1000.0]

    def test_bootstrap_means(self):
        stat = BootstrapMean(num_samples=10)
        test_data = pd.DataFrame(
            {"branch": ["treatment"] * 10 + ["control"] * 10, "value": list(range(20))}
        )
        results = stat.transform(
            test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root

        branch_results = [r for r in results if r.comparison is None]
        treatment_result = next(r for r in branch_results if r.branch == "treatment")
        control_result = next(r for r in branch_results if r.branch == "control")
        assert treatment_result.point < control_result.point
        assert treatment_result.lower
        assert treatment_result.upper

    def test_linear_model_mean(self):
        stat = LinearModelMean()
        test_data = pd.DataFrame(
            {"branch": ["treatment"] * 10 + ["control"] * 10, "value": list(range(20))}
        )

        results = stat.transform(
            test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root

        branch_results = [r for r in results if r.comparison is None]
        treatment_result = next(r for r in branch_results if r.branch == "treatment")
        control_result = next(r for r in branch_results if r.branch == "control")
        assert treatment_result.point < control_result.point
        assert treatment_result.lower
        assert treatment_result.upper

    def test_linear_model_mean_nullable_integer_dtype(self):
        """Metrics read from BigQuery can have pandas nullable Int64 dtype; the integer-dtype
        check in transform must not raise 'Cannot interpret Int64Dtype() as a data type'."""
        stat = LinearModelMean()
        test_data = pd.DataFrame(
            {"branch": ["treatment"] * 10 + ["control"] * 10, "value": list(range(20))}
        )
        test_data["value"] = test_data["value"].astype("Int64")
        assert pd.api.types.is_integer_dtype(test_data["value"].dtype)

        results = stat.transform(
            test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root

        branch_results = [r for r in results if r.comparison is None]
        treatment_result = next(r for r in branch_results if r.branch == "treatment")
        control_result = next(r for r in branch_results if r.branch == "control")
        assert treatment_result.point < control_result.point

    def test_linear_model_mean_all_zero_reference_branch(self, caplog):
        """When the reference branch has no non-zero values, log a clear warning."""
        stat = LinearModelMean()
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 100 + ["control"] * 100,
                "value": list(range(1, 101)) + [0] * 100,
            }
        )
        with caplog.at_level(logging.WARNING, logger="jetstream.statistics"):
            results = stat.transform(
                test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
            )
        assert len(results.root) == 0
        records = [r for r in caplog.records if "all metric values are zero" in r.message]
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING
        assert "Not enough clients" not in records[0].message

    @pytest.mark.parametrize(
        "stat_class", [LinearModelMean, PerClientDAUImpact, Binomial, BootstrapMean]
    )
    def test_apply_skips_small_reference_branches(self, stat_class, experiments, caplog):
        """Reference branches below the minimum client count are skipped with a warning."""
        stat = stat_class()
        test_data = pd.DataFrame(
            {"branch": ["treatment"] * 2 + ["control"] * 3, "value": [1, 1, 1, 1, 1]}
        )
        with caplog.at_level(logging.WARNING, logger="jetstream.statistics"):
            results = stat.apply(
                test_data, "value", experiments[1], AnalysisBasis.EXPOSURES, "activity_core"
            )
        assert len(results.root) == 0
        records = [r for r in caplog.records if "Not enough clients" in r.message]
        assert len(records) == 2
        assert all(r.levelno == logging.WARNING for r in records)
        assert not [r for r in caplog.records if "Error while computing" in r.message]

    def test_apply_skips_only_small_reference_branch(self, experiments, caplog):
        """A large reference branch is still compared against a small branch."""
        stat = Binomial()
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 10 + ["control"] * 100,
                "value": [True] * 5 + [False] * 5 + [True] * 50 + [False] * 50,
            }
        )
        with caplog.at_level(logging.WARNING, logger="jetstream.statistics"):
            results = stat.apply(
                test_data, "value", experiments[1], AnalysisBasis.ENROLLMENTS, "all"
            )
        assert {r.comparison_to_branch for r in results if r.comparison} == {"control"}
        records = [r for r in caplog.records if "Not enough clients" in r.message]
        assert len(records) == 1
        assert "'treatment'" in records[0].message

    def test_count_and_sum_not_skipped_for_small_branches(self, experiments):
        test_data = pd.DataFrame({"branch": ["treatment"] * 2 + ["control"] * 3, "value": 1})
        for stat in (Count(), Sum()):
            results = stat.apply(
                test_data, "value", experiments[1], AnalysisBasis.ENROLLMENTS, "all"
            )
            assert {r.branch: r.point for r in results} == {"treatment": 2, "control": 3}

    def test_linear_model_mean_reference_branch_zeroed_by_clipping(self, caplog):
        """When outlier clipping zeroes out the reference branch, log an error."""
        stat = LinearModelMean(drop_highest=0.005)
        # The non-zero value in control branch is clipped by the outlier clipping
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 101 + ["control"] * 101,
                "value": [0] * 101 + [0] * 100 + [1],
            }
        )
        with caplog.at_level(logging.WARNING, logger="jetstream.statistics"):
            results = stat.transform(
                test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
            )
        assert len(results.root) == 0
        records = [r for r in caplog.records if "outlier clipping" in r.message]
        assert len(records) == 1
        assert records[0].levelno == logging.ERROR

    @pytest.mark.parametrize(
        "period", [AnalysisPeriod.PREENROLLMENT_WEEK, AnalysisPeriod.PREENROLLMENT_DAYS_28]
    )
    def test_linear_model_mean_covariate(self, period: AnalysisPeriod):
        stat = LinearModelMean(covariate_adjustment={"metric": "value", "period": period.value})
        np.random.seed(42)
        control_mean, treatment_effect = 2, 1
        rel_diff = treatment_effect / control_mean
        y_c = np.random.normal(loc=control_mean, scale=1, size=200)
        te = np.random.normal(loc=treatment_effect, scale=1, size=200)
        y_t = y_c + te
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 100 + ["control"] * 100,
                "value": np.concatenate([y_t[:100], y_c[100:]]),
                "value_pre": y_c + np.random.normal(scale=1, size=200),
            }
        )

        results = stat.transform(
            test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root

        branch_results = [r for r in results if r.comparison is None]
        treatment_result = next(r for r in branch_results if r.branch == "treatment")
        control_result = next(r for r in branch_results if r.branch == "control")
        assert treatment_result.point > control_result.point
        assert treatment_result.lower
        assert treatment_result.upper

        rel_results = next(r for r in results if r.comparison == "relative_uplift")

        stat_unadj = LinearModelMean()
        results_unadj = stat_unadj.transform(
            test_data.drop(columns=["value_pre"]),
            "value",
            "control",
            None,
            AnalysisBasis.ENROLLMENTS,
            "all",
        ).root
        rel_results_unadj = next(r for r in results_unadj if r.comparison == "relative_uplift")
        # test that point estimate after adjustment is closer to truth
        assert np.abs(rel_results.point - rel_diff) < np.abs(rel_results_unadj.point - rel_diff)
        # test that confidence intervals are tighter
        assert rel_results.lower > rel_results_unadj.lower
        assert rel_results.upper < rel_results_unadj.upper

    @pytest.mark.parametrize(
        "period",
        [AnalysisPeriod.OVERALL, AnalysisPeriod.DAY, AnalysisPeriod.DAYS_28, AnalysisPeriod.WEEK],
    )
    def test_linear_model_mean_covariate_bad_period(self, period: AnalysisPeriod):
        with pytest.raises(
            ValueError,
            match=re.escape(
                "Covariate adjustment must be done using a pre-treatment analysis period (one of: ['preenrollment_week', 'preenrollment_days28'])"  # noqa: E501
            ),
        ):
            LinearModelMean(covariate_adjustment={"metric": "value", "period": period.value})

    @pytest.mark.parametrize(
        "period",
        [AnalysisPeriod.OVERALL, AnalysisPeriod.DAY, AnalysisPeriod.DAYS_28, AnalysisPeriod.WEEK],
    )
    def test_linear_model_mean_transform_good_period(self, period: AnalysisPeriod, monkeypatch):
        stat = LinearModelMean(
            covariate_adjustment={"metric": "value", "period": "preenrollment_week"}, period=period
        )
        m1, m2 = MagicMock(return_value=True), MagicMock(return_value=True)

        monkeypatch.setattr("mozanalysis.frequentist_stats.linear_models.compare_branches_lm", m1)
        monkeypatch.setattr("jetstream.statistics.flatten_simple_compare_branches_result", m2)

        df = pd.DataFrame({"value_pre": [0, 1]})
        stat.transform(df, "", "", None, None, "")

        m1.assert_called_with(
            SAME_DF(df),
            col_label="",
            ref_branch_label="",
            covariate_col_label="value_pre",
            threshold_quantile=1.0,
            alphas=[0.05],
            interactive=False,
        )

    @pytest.mark.parametrize(
        "period",
        [AnalysisPeriod.OVERALL, AnalysisPeriod.DAY, AnalysisPeriod.DAYS_28, AnalysisPeriod.WEEK],
    )
    def test_linear_model_mean_transform_missing_covariate_column(
        self, period: AnalysisPeriod, monkeypatch
    ):
        stat = LinearModelMean(
            covariate_adjustment={"metric": "value", "period": "preenrollment_week"}, period=period
        )
        m1, m2 = MagicMock(return_value=True), MagicMock(return_value=True)
        experiment = MagicMock(Experiment)
        experiment.normandy_slug = "slug"

        monkeypatch.setattr("mozanalysis.frequentist_stats.linear_models.compare_branches_lm", m1)
        monkeypatch.setattr("jetstream.statistics.flatten_simple_compare_branches_result", m2)

        df = pd.DataFrame({"any_column": [0, 1]})
        stat.transform(df, "", "", experiment, AnalysisBasis.ENROLLMENTS, "")

        m1.assert_called_with(
            SAME_DF(df),
            col_label="",
            ref_branch_label="",
            covariate_col_label=None,
            threshold_quantile=1.0,
            alphas=[0.05],
            interactive=False,
        )

    def test_linear_model_mean_transform_same_period(self, monkeypatch):
        stat = LinearModelMean(
            covariate_adjustment={"metric": "value", "period": "preenrollment_week"},
            period=AnalysisPeriod.PREENROLLMENT_WEEK,
        )
        m1, m2 = MagicMock(return_value=True), MagicMock(return_value=True)

        monkeypatch.setattr("mozanalysis.frequentist_stats.linear_models.compare_branches_lm", m1)
        monkeypatch.setattr("jetstream.statistics.flatten_simple_compare_branches_result", m2)

        stat.transform(None, None, None, None, None, None)

        m1.assert_called_with(
            None,
            col_label=None,
            ref_branch_label=None,
            covariate_col_label=None,
            threshold_quantile=1.0,
            alphas=[0.05],
            interactive=False,
        )

    def test_linear_model_mean_transform_other_preenrollment_period(self, monkeypatch):
        stat = LinearModelMean(
            covariate_adjustment={"metric": "value", "period": "preenrollment_week"},
            period=AnalysisPeriod.PREENROLLMENT_DAYS_28,
        )
        m1, m2 = MagicMock(return_value=True), MagicMock(return_value=True)

        monkeypatch.setattr("mozanalysis.frequentist_stats.linear_models.compare_branches_lm", m1)
        monkeypatch.setattr("jetstream.statistics.flatten_simple_compare_branches_result", m2)

        stat.transform(None, None, None, None, None, None)

        m1.assert_called_with(
            None,
            col_label=None,
            ref_branch_label=None,
            covariate_col_label=None,
            threshold_quantile=1.0,
            alphas=[0.05],
            interactive=False,
        )

    def test_per_client_dau_impact(self):
        stat = PerClientDAUImpact()
        test_data = pd.DataFrame(
            {
                "branch": ["control"] * 10 + ["treatment"] * 10,
                "value": [x / 20 for x in range(20)],
            }
        )
        experiment = Experiment(
            experimenter_slug="test_slug",
            type="pref",
            status="Live",
            start_date=dt.datetime.now(),
            end_date=None,
            proposed_enrollment=7,
            branches=[
                Branch(slug="control", ratio=1),
                Branch(slug="treatment", ratio=1),
            ],
            normandy_slug="normandy-test-slug",
            reference_branch=None,
            is_high_population=False,
            app_name="firefox_desktop",
            app_id="firefox-desktop",
            bucket_config=BucketConfig(
                randomization_unit="test-unit", namespace="test", start=50, count=100
            ),
        )
        result = stat.transform(
            test_data, "value", "control", experiment, AnalysisBasis.ENROLLMENTS, "all"
        ).root

        abs_difference = next(r for r in result if r.comparison == "difference")
        # analytically, we should see a point estimate of 10, with 95% CI of (7.155,12.844)
        # at these small sample sizes, mozanalysis's bootstrap can be quite variable
        # so use a large tolerance
        assert np.abs(abs_difference.point - 10) < 1.0
        assert np.abs(abs_difference.lower - 7.155) < 1.0
        assert np.abs(abs_difference.upper - 12.844) < 1.0

        rel_difference = next(r for r in result if r.comparison == "relative_uplift")

        # analytically, we should see a point estimate of 222%, with 95% CI of (108%,398%)
        # at these small sample sizes, mozanalysis's bootstrap can be quite variable
        # so use a large tolerance

        assert np.isclose(rel_difference.point, 2.22, atol=0.25)
        assert np.isclose(rel_difference.lower, 1.08, atol=0.25)
        assert np.isclose(rel_difference.upper, 3.98, atol=0.25)

    def test_binomial(self):
        stat = Binomial()
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 10 + ["control"] * 10,
                "value": [False] * 7 + [True] * 3 + [False] * 5 + [True] * 5,
            }
        )
        results = stat.transform(
            test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root
        branch_results = [r for r in results if r.comparison is None]
        treatment_result = next(r for r in branch_results if r.branch == "treatment")
        control_result = next(r for r in branch_results if r.branch == "control")
        assert treatment_result.point < control_result.point
        assert treatment_result.point - 0.7 < 1e-5

        difference = next(r for r in results if r.comparison == "difference")
        assert difference.point - 0.2 < 1e-5
        assert difference.lower
        assert difference.upper

    def test_binomial_pairwise_branch_comparisons(self, experiments):
        stat = Binomial()
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 100 + ["control"] * 100 + ["foo"] * 100,
                "value": [False] * 70
                + [True] * 30
                + [False] * 50
                + [True] * 50
                + [False] * 50
                + [True] * 50,
            }
        )
        results = stat.apply(
            test_data, "value", experiments[1], AnalysisBasis.ENROLLMENTS, "all"
        ).root

        branch_results = [r for r in results if r.comparison is None]
        treatment_result = next(r for r in branch_results if r.branch == "treatment")
        control_result = next(r for r in branch_results if r.branch == "control")
        assert treatment_result.point < control_result.point
        assert treatment_result.point - 0.7 < 1e-5

        difference = next(r for r in results if r.comparison == "difference")
        assert difference.point - 0.2 < 1e-5
        assert difference.lower
        assert difference.upper

        # there should only be 15 results (would be 21 without removing dupes)
        assert len(results) == 15

        comparison_branches = {(r.comparison_to_branch, r.branch, r.comparison) for r in results}
        all_comparisons = [
            (None, "control", None),
            (None, "foo", None),
            (None, "treatment", None),
            ("treatment", "control", "difference"),
            ("treatment", "control", "relative_uplift"),
            ("treatment", "foo", "difference"),
            ("treatment", "foo", "relative_uplift"),
            ("foo", "control", "difference"),
            ("foo", "control", "relative_uplift"),
            ("foo", "treatment", "difference"),
            ("foo", "treatment", "relative_uplift"),
            ("control", "treatment", "difference"),
            ("control", "treatment", "relative_uplift"),
            ("control", "foo", "difference"),
            ("control", "foo", "relative_uplift"),
        ]
        assert sorted(all_comparisons, key=lambda c: (str(c[0]), str(c[1]), str(c[2]))) == sorted(
            comparison_branches, key=lambda c: (str(c[0]), str(c[1]), str(c[2]))
        )

    def test_pairwise_branch_comparison_row_counts(self, experiments):
        # tests if each statistic outputs the correct number of rows
        # under pairwise comparisons. Several have 3 branches * 5 results = 15 rows
        # (one individual, and 4 comparative: an absolute & relative comparison
        # for each of the other 2 branches), but some have more
        expectations = {
            Binomial: 3 * 5,
            BootstrapMean: 3 * 5,
            Deciles: 3 * 5 * 9,  # 9 measurements, one for each decile
            EmpiricalCDF: 3 * 256,  # no comparative, default grid size of 256
            KernelDensityEstimate: 3 * 256,  # no comparative, default grid size of 256
            Sum: 3,  # no comparative
        }
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 100 + ["control"] * 100 + ["foo"] * 100,
                "value": [False] * 70
                + [True] * 30
                + [False] * 50
                + [True] * 50
                + [False] * 50
                + [True] * 50,
            }
        )
        for stat_class, expected_count in expectations.items():
            stat = stat_class()
            results = stat.apply(
                test_data, "value", experiments[1], AnalysisBasis.ENROLLMENTS, "all"
            ).root
            assert len(results) == expected_count

    def test_count(self):
        stat = Count()
        test_data = pd.DataFrame(
            {"branch": ["treatment"] * 20 + ["control"] * 10, "value": list(range(30))}
        )
        results = stat.transform(
            test_data, "identity", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root
        assert all(r.metric == "identity" for r in results)
        assert [r.point for r in results if r.branch == "treatment"] == [20]
        assert [r.point for r in results if r.branch == "control"] == [10]

    def test_sum_int(self):
        stat = Sum()
        treatment_values = [0] * 5 + [-1] * 5 + [1] * 10
        control_values = [0] * 5 + [1] * 5
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 20 + ["control"] * 10,
                "value": treatment_values + control_values,
            }
        )
        results = stat.transform(
            test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root
        assert all(r.metric == "value" for r in results)
        assert [r.point for r in results if r.branch == "treatment"] == [5]
        assert [r.point for r in results if r.branch == "control"] == [5]

    def test_sum_bool(self):
        stat = Sum()
        treatment_values = [False] * 5 + [True] * 15
        control_values = [False] * 5 + [True] * 5
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 20 + ["control"] * 10,
                "value": treatment_values + control_values,
            }
        )
        results = stat.transform(
            test_data, "value", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root
        assert all(r.metric == "value" for r in results)
        assert [r.point for r in results if r.branch == "treatment"] == [15]
        assert [r.point for r in results if r.branch == "control"] == [5]

    @pytest.mark.parametrize("geometric", [True, False])
    def test_make_grid_makes_a_grid(self, wine, geometric):
        result = _make_grid(wine["ash"], 256, geometric)
        assert result.grid.shape == (256,)
        assert result.geometric is geometric
        assert result.message is None

    def test_make_grid_handles_negatives(self, wine):
        ash = wine["ash"].copy()
        ash.iloc[0] = -1
        result = _make_grid(ash, 256, True)
        assert result.geometric is False
        assert result.grid.shape == (256,)
        assert result.message is not None

        result = _make_grid(ash, 256, False)
        assert result.geometric is False
        assert result.grid.shape == (256,)
        assert result.message is None
        assert result.grid.max() == ash.max()
        assert result.grid.min() == -1

    def test_make_grid_handles_zeros(self, wine):
        ash = wine["ash"].copy()
        ash.iloc[0] = 0
        result = _make_grid(ash, 256, True)
        assert result.geometric is True
        assert result.grid.shape == (256,)
        assert result.message is None
        assert result.grid.min() > 0

        result = _make_grid(ash, 256, False)
        assert result.geometric is False
        assert result.grid.shape == (256,)
        assert result.message is None
        assert result.grid.max() == ash.max()
        assert result.grid.min() == 0

    def test_kde(self, wine):
        stat = KernelDensityEstimate()
        results = sorted(
            stat.transform(wine, "ash", "*", None, AnalysisBasis.ENROLLMENTS, "all").root,
            key=lambda res: (res.branch, res.parameter),
        )

        assert len(results) > 0

        assert results[0].parameter == "2.04"
        assert results[0].point == pytest.approx(0.5, abs=0.1)

    def test_kde_with_geom_zero(self, wine):
        wine = wine.copy()
        wine.loc[0, "ash"] = 0
        stat = KernelDensityEstimate(log_space=True)
        results = stat.transform(wine, "ash", "*", None, AnalysisBasis.ENROLLMENTS, "all").root
        for r in results:
            assert isinstance(r.point, float)
        df = pd.DataFrame([r.model_dump(warnings=False) for r in results])
        assert float(df["parameter"].min()) == 0.0

    def test_ecdf(self, wine, experiments):
        stat = EmpiricalCDF()
        results = stat.transform(
            wine, "ash", "*", experiments[0], AnalysisBasis.ENROLLMENTS, "all"
        ).root
        assert len(results) > 0

        logstat = EmpiricalCDF(log_space=True)
        results = logstat.transform(
            wine, "ash", "*", experiments[0], AnalysisBasis.ENROLLMENTS, "all"
        ).root
        assert len(results) > 0

        wine["ash"] = -wine["ash"]
        results = logstat.transform(
            wine, "ash", "*", experiments[0], AnalysisBasis.ENROLLMENTS, "all"
        ).root
        assert len(results) > 0

        assert stat.name() == "empirical_cdf"

    def test_statistic_result_rejects_invalid_types(self):
        args = {"metric": "foo", "statistic": "bar", "branch": "baz"}
        StatisticResult(**args)
        with pytest.raises(ValueError, match="Input should be a valid number"):
            StatisticResult(point=[3], **args)

    def test_type_conversions(self):
        df = pd.array([1, 2, np.nan], dtype="Int64")

        d = np.array(df.to_numpy(dtype="float", na_value=np.nan))
        assert np.isnan(d).any()

    def test_mozanalysis_nan(self):
        df = pd.array([1, 2, np.nan], dtype="Int64")

        with pytest.raises(ValueError, match="'data' contains null values"):
            get_bootstrap_samples(df)

    def test_population_ratio(self):
        stat = PopulationRatio(num_samples=10, numerator="ad_click", denominator="sap")
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 10 + ["control"] * 10,
                "ad_click": list(range(10, 0, -1)) * 2,
                "sap": [10 * x for x in range(10, 0, -1)] * 2,
                "ad_ratio": np.nan,
            }
        )
        results = stat.transform(
            test_data, "ad_ratio", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root

        branch_results = [r for r in results if r.comparison is None]
        treatment_result = next(r for r in branch_results if r.branch == "treatment")
        control_result = next(r for r in branch_results if r.branch == "control")
        assert treatment_result.point == pytest.approx(control_result.point, rel=1e-5)
        assert treatment_result.point == pytest.approx(0.1, rel=1e-5)
        assert control_result.point == pytest.approx(0.1, rel=1e-5)

    def test_population_ratio_non_existing_metrics(self):
        stat = PopulationRatio(num_samples=10, numerator="non_existing", denominator="non_existing")
        test_data = pd.DataFrame(
            {"branch": ["treatment"] * 10 + ["control"] * 10, "ad_ratio": np.nan}
        )
        error_str = (
            "None of [Index(['non_existing', 'non_existing'], dtype='str')] are in the [columns]"
        )
        with pytest.raises(Exception, match=re.escape(error_str)):
            stat.transform(test_data, "ad_ratio", "control", None, AnalysisBasis.ENROLLMENTS, "all")

    def test_population_ratio_apply_ignores_placeholder_metric_column(self, experiments, caplog):
        """The NULL placeholder column for `depends_on` metrics doesn't trigger the skip."""
        stat = PopulationRatio(num_samples=10, numerator="ad_click", denominator="sap")
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 100 + ["control"] * 100,
                "ad_click": list(range(100, 0, -1)) * 2,
                "sap": [10 * x for x in range(100, 0, -1)] * 2,
                "ad_ratio": np.nan,
            }
        )
        with caplog.at_level(logging.WARNING, logger="jetstream.statistics"):
            results = stat.apply(
                test_data, "ad_ratio", experiments[1], AnalysisBasis.ENROLLMENTS, "all"
            )
        assert {r.branch for r in results if r.comparison is None} == {"treatment", "control"}
        assert not [r for r in caplog.records if "Not enough clients" in r.message]

    def test_population_ratio_apply_skips_small_reference_branches(self, experiments, caplog):
        stat = PopulationRatio(num_samples=10, numerator="ad_click", denominator="sap")
        test_data = pd.DataFrame(
            {
                "branch": ["treatment"] * 10 + ["control"] * 10,
                "ad_click": list(range(10, 0, -1)) * 2,
                "sap": [10 * x for x in range(10, 0, -1)] * 2,
                "ad_ratio": np.nan,
            }
        )
        with caplog.at_level(logging.WARNING, logger="jetstream.statistics"):
            results = stat.apply(
                test_data, "ad_ratio", experiments[1], AnalysisBasis.ENROLLMENTS, "all"
            )
        assert len(results.root) == 0
        records = [r for r in caplog.records if "Not enough clients" in r.message]
        assert len(records) == 2

    @staticmethod
    def _ratio_data(n_control=6000, n_treatment=4000, lift=1.05):
        rng = np.random.default_rng(42)
        frames = []
        for branch, n, rate in [
            ("control", n_control, 0.1),
            ("treatment", n_treatment, 0.1 * lift),
        ]:
            sap = rng.negative_binomial(1, 0.3, n)
            frames.append(
                pd.DataFrame({"branch": branch, "ad_click": rng.binomial(sap, rate), "sap": sap})
            )
        df = pd.concat(frames, ignore_index=True)
        df["ad_ratio"] = np.nan
        return df

    def test_linear_model_population_ratio(self):
        df = self._ratio_data()
        stat = LinearModelPopulationRatio(numerator="ad_click", denominator="sap")
        results = stat.transform(
            df, "ad_ratio", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root
        assert {r.statistic for r in results} == {"population_ratio_lm"}

        sums = df.groupby("branch")[["ad_click", "sap"]].sum()
        ratios = sums["ad_click"] / sums["sap"]
        individual = {r.branch: r for r in results if r.comparison is None}
        for branch, result in individual.items():
            assert result.point == pytest.approx(ratios[branch], rel=1e-9)
            # delta-method CI for the ratio
            b = df[df.branch == branch]
            y_bar = b.sap.mean()
            se = (b.ad_click - ratios[branch] * b.sap).std(ddof=1) / (y_bar * np.sqrt(len(b)))
            assert result.lower == pytest.approx(ratios[branch] - 1.96 * se, rel=1e-3)
            assert result.upper == pytest.approx(ratios[branch] + 1.96 * se, rel=1e-3)

        diff = next(r for r in results if r.comparison == "difference")
        assert diff.branch == "treatment"
        assert diff.point == pytest.approx(ratios["treatment"] - ratios["control"], rel=1e-9)
        rel = next(r for r in results if r.comparison == "relative_uplift")
        assert rel.point == pytest.approx(ratios["treatment"] / ratios["control"] - 1, rel=1e-6)

    def test_linear_model_population_ratio_drop_highest(self):
        df = self._ratio_data()
        stat = LinearModelPopulationRatio(
            numerator="ad_click", denominator="sap", drop_highest=0.01
        )
        results = stat.transform(
            df, "ad_ratio", "control", None, AnalysisBasis.ENROLLMENTS, "all"
        ).root
        control = next(r for r in results if r.comparison is None and r.branch == "control")
        b = df[df.branch == "control"]
        clipped_x = b.ad_click.clip(upper=b.ad_click.quantile(0.99))
        clipped_y = b.sap.clip(upper=b.sap.quantile(0.99))
        assert control.point == pytest.approx(clipped_x.sum() / clipped_y.sum(), rel=1e-9)

    @pytest.mark.parametrize(
        ("drop_highest", "n_nonzero", "level", "reason", "fix"),
        [
            (
                0.0,
                0,
                logging.WARNING,
                "has 6000 non-null client(s) and all ad_click values are zero",
                "check metric configuration",
            ),
            (
                0.01,
                10,
                logging.ERROR,
                "has 6000 non-null client(s) but outlier clipping results in all ad_click "
                "values being zero",
                "clipping threshold is '0.01'",
            ),
        ],
    )
    def test_linear_model_population_ratio_zero_reference_ratio(
        self, experiments, caplog, drop_highest, n_nonzero, level, reason, fix
    ):
        df = self._ratio_data()
        control = df.branch == "control"
        df.loc[control, "ad_click"] = 0
        df.loc[df[control].index[:n_nonzero], "ad_click"] = 5
        stat = LinearModelPopulationRatio(
            numerator="ad_click", denominator="sap", drop_highest=drop_highest
        )
        with caplog.at_level(logging.WARNING, logger="jetstream.statistics"):
            results = stat.apply(df, "ad_ratio", experiments[1], AnalysisBasis.ENROLLMENTS, "all")
        # control as reference is skipped; treatment as reference still produces results
        assert {r.comparison_to_branch for r in results.root if r.comparison} == {"treatment"}
        records = [r for r in caplog.records if "Skipping computing statistic" in r.message]
        assert len(records) == 1
        assert records[0].levelno == level
        assert f"reference branch 'control' {reason}" in records[0].message
        assert "when the reference ratio is zero" in records[0].message
        assert fix in records[0].message

    def test_linear_model_population_ratio_zero_denominator(self):
        df = self._ratio_data()
        df.loc[df.branch == "treatment", "sap"] = 0
        df.loc[df.branch == "treatment", "ad_click"] = 0
        stat = LinearModelPopulationRatio(numerator="ad_click", denominator="sap")
        with pytest.raises(
            StatisticComputationException,
            match=re.escape("all sap values are zero in branch(es) ['treatment']"),
        ):
            stat.transform(df, "ad_ratio", "control", None, AnalysisBasis.ENROLLMENTS, "all")


class TestStatisticExport:
    def test_data_schema(self):
        schema = json.loads((Path(__file__).parent / "data/Statistics_v1.0.json").read_text())

        jsonschema.validate([], schema)

        statistics_export_data = [
            {
                "metric": "tagged_sap_searches",
                "statistic": "deciles",
                "parameter": "0.8",
                "branch": "treatment-a",
                "comparison": "relative_uplift",
                "comparison_to_branch": "control",
                "ci_width": 0.95,
                "point": 0,
                "lower": 0,
                "upper": 0,
                "segment": "all",
                "analysis_basis": "enrollments",
                "window_index": "3",
            },
            {
                "metric": "tagged_sap_searches",
                "statistic": "deciles",
                "branch": "treatment-a",
                "comparison": "relative_uplift",
                "comparison_to_branch": "control",
                "ci_width": 0.95,
                "point": 0,
                "lower": 0,
                "upper": 0,
                "segment": "all",
                "analysis_basis": "exposures",
                "window_index": "3",
            },
            {
                "metric": "tagged_sap_searches",
                "statistic": "deciles",
                "parameter": 0.8,
                "branch": "treatment-a",
                "ci_width": 0.95,
                "point": 0,
                "lower": 0,
                "upper": 0,
                "segment": "all",
                "analysis_basis": "enrollments",
                "window_index": "3",
            },
        ]
        jsonschema.validate(statistics_export_data, schema)
