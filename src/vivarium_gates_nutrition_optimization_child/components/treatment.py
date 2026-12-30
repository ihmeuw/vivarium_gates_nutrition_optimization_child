"""Prevention and treatment models"""

from typing import Dict, List, Optional

import pandas as pd
from vivarium.engine import Component
from vivarium.engine.framework.engine import Builder
from vivarium.engine.framework.lookup import LookupTable

from vivarium_gates_nutrition_optimization_child.constants import (
    data_keys,
    data_values,
    models,
    scenarios,
)
from vivarium_gates_nutrition_optimization_child.constants.paths import (
    SQLNS_TARGETING_GHI,
)
from vivarium_gates_nutrition_optimization_child.location_level import (
    get_subnational,
    read_subnational_rows,
)


def _load_targeted_ghi(builder: Builder) -> dict[str, bool]:
    """Return whether targeted SQ-LNS covers each subnational of the artifact.

    Raises
    ------
    ValueError
        If the artifact holds national data, or if the targeting file does not
        have rows for exactly the subnationals of the artifact.
    """
    if get_subnational(builder) is None:
        raise ValueError(
            f"The {builder.configuration.intervention.child_scenario} scenario targets "
            "SQ-LNS by subnational, so it needs a subnational artifact. The artifact "
            "holds national data."
        )
    location = builder.data.load(data_keys.POPULATION.LOCATION)
    ghi = read_subnational_rows(builder, SQLNS_TARGETING_GHI, location)
    return dict(zip(ghi["location"], ghi["targeted_ghi"] == "yes"))


class SQLNSTreatment(Component):
    """Manages SQ-LNS prevention.

    Targeted SQ-LNS covers only the subnationals that the targeting file marks,
    so it needs a subnational artifact.
    """

    def __init__(self):
        super().__init__()
        self.propensity_name = data_values.SQ_LNS.PROPENSITY_NAME
        self.coverage_name = data_values.SQ_LNS.COVERAGE_NAME

    def setup(self, builder: Builder):
        self.randomness = builder.randomness.get_stream(f"initial_{self.name}_propensity")
        self.scenario = scenarios.INTERVENTION_SCENARIOS[
            builder.configuration.intervention.child_scenario
        ]
        self.coverage_value = self.get_coverage_value(builder)
        self.target_subnationals = self.scenario.sqlns_coverage == "targeted"

        required_resources = [self.propensity_name, "age"]
        if self.target_subnationals:
            self.targeted_ghi = _load_targeted_ghi(builder)
            required_resources.append("subnational")

        builder.value.register_attribute_producer(
            self.coverage_name,
            source=self.get_current_coverage,
            required_resources=required_resources,
            description=(
                "Each simulant's SQ-LNS coverage status (uncovered, covered or received) "
                "from propensity, age and, for targeted SQ-LNS, subnational"
            ),
        )

        builder.value.register_attribute_modifier(
            f"{models.WASTING.MILD_STATE_NAME}.incidence_rate",
            modifier=self.apply_tmrel_to_mild_wasting_treatment,
            required_resources=[self.coverage_name],
            description=(
                "Scale the mild wasting incidence rate by the SQ-LNS risk ratio for covered "
                "simulants"
            ),
        )

        builder.value.register_attribute_modifier(
            f"{models.WASTING.MILD_STATE_NAME}_to_{models.WASTING.BETTER_MODERATE_STATE_NAME}.transition_rate",
            modifier=self.apply_mild_to_mam_wasting_treatment,
            required_resources=[self.coverage_name],
            description=(
                "Scale the mild to better MAM transition rate by the SQ-LNS risk ratio for "
                "covered simulants"
            ),
        )

        builder.value.register_attribute_modifier(
            f"{models.WASTING.MILD_STATE_NAME}_to_{models.WASTING.WORSE_MODERATE_STATE_NAME}.transition_rate",
            modifier=self.apply_mild_to_mam_wasting_treatment,
            required_resources=[self.coverage_name],
            description=(
                "Scale the mild to worse MAM transition rate by the SQ-LNS risk ratio for "
                "covered simulants"
            ),
        )

        builder.value.register_attribute_modifier(
            f"{models.WASTING.BETTER_MODERATE_STATE_NAME}_to_{models.WASTING.SEVERE_STATE_NAME}.transition_rate",
            modifier=self.apply_mam_to_sam_wasting_treatment,
            required_resources=[self.coverage_name],
            description=(
                "Scale the better MAM to SAM transition rate by the SQ-LNS risk ratio for "
                "covered simulants"
            ),
        )

        builder.value.register_attribute_modifier(
            f"{models.WASTING.WORSE_MODERATE_STATE_NAME}_to_{models.WASTING.SEVERE_STATE_NAME}.transition_rate",
            modifier=self.apply_mam_to_sam_wasting_treatment,
            required_resources=[self.coverage_name],
            description=(
                "Scale the worse MAM to SAM transition rate by the SQ-LNS risk ratio for "
                "covered simulants"
            ),
        )

        builder.value.register_attribute_modifier(
            "risk_factor.child_stunting.exposure_parameters",
            modifier=self.apply_stunting_treatment,
            required_resources=[self.coverage_name],
            description=(
                "Move stunting probability from cat1 and cat2 to cat4 for simulants covered "
                "by or who received SQ-LNS"
            ),
        )

        self.tmrel_to_mild_wasting_risk_ratio_table = self.get_risk_ratios(
            builder, "tmrel_to_mild_wasting_risk_ratio", "tmrel_to_mild_rate"
        )
        self.mild_to_mam_wasting_risk_ratio_table = self.get_risk_ratios(
            builder, "mild_to_mam_wasting_risk_ratio", "mild_to_mam_rate"
        )
        self.mam_to_sam_wasting_risk_ratio_table = self.get_risk_ratios(
            builder, "mam_to_sam_wasting_risk_ratio", "mam_to_sam_rate"
        )
        self.severe_stunting_risk_ratio_table = self.get_risk_ratios(
            builder, "severe_stunting_risk_ratio", "severe_stunting_prevalence_ratio"
        )
        self.moderate_stunting_risk_ratio_table = self.get_risk_ratios(
            builder, "moderate_stunting_risk_ratio", "moderate_stunting_prevalence_ratio"
        )

        builder.population.register_initializer(
            self.initialize_propensity,
            self.propensity_name,
            required_resources=[self.randomness],
        )

    def get_coverage_value(self, builder: Builder) -> float:
        coverage_map = {
            "baseline": data_values.SQ_LNS.COVERAGE_BASELINE,
            "targeted": 1,
            "none": 0,
            "full": 1,
        }
        return coverage_map[self.scenario.sqlns_coverage]

    def get_risk_ratios(
        self, builder: Builder, table_name: str, affected_outcome: str
    ) -> LookupTable:
        sqlns_effect_size = builder.configuration.intervention.sqlns_effect_size
        risk_ratios = builder.data.load(data_keys.SQLNS_TREATMENT.RISK_RATIOS)
        risk_ratios = risk_ratios.query("affected_outcome==@affected_outcome").drop(
            "affected_outcome", axis=1
        )
        risk_ratios = risk_ratios.query("effect_size==@sqlns_effect_size").drop(
            "effect_size", axis=1
        )
        return self.build_lookup_table(
            builder, table_name, risk_ratios, value_columns="value"
        )

    def initialize_propensity(self, pop_data):
        self.population_view.initialize(
            pd.Series(self.randomness.get_draw(pop_data.index), name=self.propensity_name)
        )

    def get_current_coverage(self, index: pd.Index) -> pd.Series:
        age = self.population_view.get(index, "age")
        propensity = self.population_view.get(index, self.propensity_name)

        coverage = pd.Series("uncovered", index=index)

        covered = (
            (propensity < self.coverage_value)
            & (data_values.SQ_LNS.COVERAGE_START_AGE <= age)
            & (age <= data_values.SQ_LNS.COVERAGE_END_AGE)
        )
        if self.target_subnationals:
            subnational = self.population_view.get(index, "subnational")
            covered = covered & subnational.map(self.targeted_ghi)
        received = (propensity < self.coverage_value) & (
            data_values.SQ_LNS.COVERAGE_END_AGE < age
        )

        coverage[covered] = "covered"
        coverage[received] = "received"

        return coverage

    def apply_tmrel_to_mild_wasting_treatment(self, index: pd.Index) -> pd.Series:
        coverage = self.population_view.get(index, self.coverage_name)
        covered = coverage[coverage == "covered"].index
        treatment_effect = pd.Series(1, index=index)
        treatment_effect[covered] = self.tmrel_to_mild_wasting_risk_ratio_table(covered)
        return treatment_effect

    def apply_mild_to_mam_wasting_treatment(self, index: pd.Index) -> pd.Series:
        coverage = self.population_view.get(index, self.coverage_name)
        covered = coverage[coverage == "covered"].index
        treatment_effect = pd.Series(1, index=index)
        treatment_effect[covered] = self.mild_to_mam_wasting_risk_ratio_table(covered)
        return treatment_effect

    def apply_mam_to_sam_wasting_treatment(self, index: pd.Index) -> pd.Series:
        coverage = self.population_view.get(index, self.coverage_name)
        covered = coverage[coverage == "covered"].index
        treatment_effect = pd.Series(1, index=index)
        treatment_effect[covered] = self.mam_to_sam_wasting_risk_ratio_table(covered)
        return treatment_effect

    def apply_stunting_treatment(self, index: pd.Index, target: pd.DataFrame) -> pd.DataFrame:
        cat1_decrease = target.loc[:, "cat1"] * (
            1 - self.severe_stunting_risk_ratio_table(index)
        )
        cat2_decrease = target.loc[:, "cat2"] * (
            1 - self.moderate_stunting_risk_ratio_table(index)
        )

        coverages = self.population_view.get(index, self.coverage_name)
        covered = coverages != "uncovered"

        target.loc[covered, "cat1"] = target.loc[covered, "cat1"] - cat1_decrease.loc[covered]
        target.loc[covered, "cat2"] = target.loc[covered, "cat2"] - cat2_decrease.loc[covered]
        target.loc[covered, "cat4"] = (
            target.loc[covered, "cat4"]
            + cat1_decrease.loc[covered]
            + cat2_decrease.loc[covered]
        )

        return target
