"""
====================================
Low Birth Weight and Short Gestation
====================================

This is a module to subclass the LBWSG component in Vivrium Public Health to use its functionality but to do so on
simulants who are initialized from line list data.

"""

import itertools
import math
from typing import Dict

import numpy as np
import pandas as pd
from vivarium.engine.component import Component
from vivarium.engine.framework.engine import Builder
from vivarium.engine.framework.population import SimulantData
from vivarium.engine.framework.time import get_time_stamp
from vivarium.engine.framework.values import Pipeline
from vivarium.engine.types import LookupTableData
from vivarium.public_health.causal_factor.utilities import get_exposure_post_processor
from vivarium.public_health.risks.implementations import (
    low_birth_weight_and_short_gestation as vph_lbwsg,
)
from vivarium.public_health.risks.implementations.low_birth_weight_and_short_gestation import (
    AXES,
    LBWSGRisk,
    Risk,
)
from vivarium.public_health.utilities import TargetString

from vivarium_gates_nutrition_optimization_child.components.calibration_paf import (
    fill_paf_rows,
)
from vivarium_gates_nutrition_optimization_child.constants import data_keys


class LBWSGLineList(LBWSGRisk):
    """
    Component to initialize low birthweight and short gestation data for simulants based on existing line list data.
    """

    def __init__(self):
        super().__init__()
        self.raw_gestational_age_exposure_column_name = "raw_gestational_age_exposure"
        self.birth_weight_status_column_name = "birth_weight_status"

    def setup(self, builder: Builder):
        Risk.setup(self, builder)

        self.configuration_age_end = builder.configuration.population.initialization_age_max
        self.start_time = get_time_stamp(builder.configuration.time.start)

        self.register_birth_exposure_pipeline(builder)

        continuous_propensity_columns = [
            self.get_continuous_propensity_name(axis) for axis in AXES
        ]
        builder.population.register_initializer(
            initializer=self.initialize_categorical_and_continuous_propensities,
            columns=[self.categorical_propensity_name, *continuous_propensity_columns],
            required_resources=[self.randomness],
        )

        builder.population.register_initializer(
            initializer=self.initialize_exposure,
            columns=[self.get_exposure_name(axis) for axis in AXES]
            + [
                self.raw_gestational_age_exposure_column_name,
                self.birth_weight_status_column_name,
            ],
            required_resources=[self.birth_exposure_pipeline],
        )

    def register_birth_exposure_pipeline(self, builder: Builder) -> Dict[str, Pipeline]:
        builder.value.register_attribute_producer(
            self.birth_exposure_pipeline,
            source=lambda index: self.get_birth_exposure(index),
            preferred_post_processor=get_exposure_post_processor(builder, self.risk),
            description=(
                "The simulant's LBWSG exposure at birth, read from the maternal model's "
                "birth line list"
            ),
        )

    ########################
    # Event-driven methods #
    ########################

    # noinspection PyAttributeOutsideInit
    def initialize_exposure(self, pop_data: SimulantData) -> None:
        if pop_data.creation_time < self.start_time:
            # We initialize the simulation with no simulants so create an empty df
            columns = [self.get_exposure_name(axis) for axis in AXES] + [
                self.raw_gestational_age_exposure_column_name,
                self.birth_weight_status_column_name,
            ]
            new_simulants = pd.DataFrame(columns=columns, index=pop_data.index)
            self.population_view.initialize(new_simulants)
        else:
            self.new_births = pop_data.user_data["new_births"]
            self.new_births.index = pop_data.index
            # add raw gestational age exposure to state table
            gestational_age = pop_data.user_data["new_births"]["gestational_age"].copy()
            gestational_age.name = self.raw_gestational_age_exposure_column_name
            self.population_view.initialize(gestational_age)
            super().initialize_exposure(pop_data)

            # add birth weight status to state table
            birth_weight = self.population_view.get(pop_data.index, "birth_weight.exposure")
            birth_weight_status = np.where(
                birth_weight <= 2500, "low_birth_weight", "adequate_birth_weight"
            )
            birth_weight_status = pd.Series(
                birth_weight_status, name=self.birth_weight_status_column_name
            )
            self.population_view.initialize(birth_weight_status)

    ##################################
    # Pipeline sources and modifiers #
    ##################################

    def get_birth_exposure(self, index: pd.Index) -> pd.Series:
        return self.new_births.loc[index, AXES]


class LBWSGPAFCalculationRiskEffect(vph_lbwsg.LBWSGRiskEffect):
    """Risk effect component for calculating PAFs for LBWSG."""

    def get_calibration_constant_data(self, builder: Builder) -> float:
        """Return a zero PAF, so the simulation does not depend on a stored one."""
        return 0.0


class LBWSGRiskEffect(vph_lbwsg.LBWSGRiskEffect):
    """The vivarium_public_health ``LBWSGRiskEffect``, with its calibration PAF
    filled onto the shared PAF grid.

    Use in place of the vivarium_public_health class where LBWSG shares a target
    rate with the post-neonatal CGF effect (diarrheal/LRI excess mortality) so vph's
    ``raw_union`` can align the two PAFs. On a subnational artifact the fill
    also broadcasts the PAF across the subnationals.
    """

    def get_calibration_constant_data(self, builder: Builder) -> LookupTableData:
        """Fill the neonatal-only LBWSG PAF onto the shared grid."""
        paf = super().get_calibration_constant_data(builder)
        return fill_paf_rows(builder, paf)


class LBWSGPAFCalculationExposure(LBWSGRisk):
    """Exposure component for calculating PAFs for LBWSG."""

    # noinspection PyAttributeOutsideInit
    def setup(self, builder: Builder) -> None:
        self.lbwsg_categories = builder.data.load(data_keys.LBWSG.CATEGORIES)
        self.age_bins = builder.data.load(data_keys.POPULATION.AGE_BINS)

        builder.population.register_initializer(
            self.initialize_paf_categories,
            columns=["lbwsg_category", "age_bin"],
            required_resources=["age", "sex"],
        )
        super().setup(builder)

    def register_birth_exposure_pipeline(self, builder: Builder) -> None:
        builder.value.register_attribute_producer(
            self.birth_exposure_pipeline,
            source=self._get_birth_exposure_source,
            required_resources=["age_bin", "sex", "lbwsg_category"],
            preferred_post_processor=get_exposure_post_processor(builder, self.name),
            description="The simulant's LBWSG exposure at birth, on the PAF grid",
        )

    ########################
    # Event-driven methods #
    ########################

    def initialize_paf_categories(self, pop_data: SimulantData) -> None:
        pop = self.population_view.get(pop_data.index, ["age", "sex"])
        pop["age_bin"] = pd.cut(pop["age"], self.age_bins["age_start"])
        pop = pop.sort_values(["sex", "age"])

        lbwsg_categories = self.lbwsg_categories.keys()
        num_repeats, remainder = divmod(len(pop), 2 * len(lbwsg_categories))
        if remainder != 0:
            raise ValueError(
                "Population size should be multiple of double the number of LBWSG categories."
                f"Population size is {len(pop)}, but should be a multiple of "
                f"{2*len(lbwsg_categories)}."
            )

        assigned_categories = list(lbwsg_categories) * (2 * num_repeats)
        pop["lbwsg_category"] = assigned_categories
        self.population_view.initialize(pop[["age_bin", "lbwsg_category"]])

    ##################################
    # Pipeline sources and modifiers #
    ##################################

    def _get_birth_exposure_source(self, index: pd.Index) -> pd.DataFrame:
        pop = self.population_view.get(index, ["age_bin", "sex", "lbwsg_category"])
        lbwsg_categories = self.lbwsg_categories.keys()
        num_simulants_in_category = int(len(pop) / (len(lbwsg_categories) * 4))
        num_points_in_interval = int(math.sqrt(num_simulants_in_category))

        exposure_values = pd.DataFrame(index=pop.index, columns=AXES, dtype=float)

        for age_bin, sex, cat in itertools.product(
            pop["age_bin"].unique(), ["Male", "Female"], lbwsg_categories
        ):
            description = self.lbwsg_categories[cat]

            birthweight_endpoints = [
                float(val)
                for val in description.split(", [")[1].split(")")[0].split("]")[0].split(", ")
            ]
            birthweight_interval_values = np.linspace(
                birthweight_endpoints[0],
                birthweight_endpoints[1],
                num=num_points_in_interval + 2,
            )[1:-1]

            gestational_age_endpoints = [
                float(val)
                for val in description.split("- [")[1].split(")")[0].split("+")[0].split(", ")
            ]
            gestational_age_interval_values = np.linspace(
                gestational_age_endpoints[0],
                gestational_age_endpoints[1],
                num=num_points_in_interval + 2,
            )[1:-1]

            birthweight_points, gestational_age_points = np.meshgrid(
                birthweight_interval_values, gestational_age_interval_values
            )
            lbwsg_exposures = pd.DataFrame(
                {
                    "birth_weight": birthweight_points.flatten(),
                    "gestational_age": gestational_age_points.flatten(),
                }
            )

            subset_index = pop[
                (pop["lbwsg_category"] == cat)
                & (pop["age_bin"] == age_bin)
                & (pop["sex"] == sex)
            ].index
            for axis in AXES:
                exposure_values.loc[subset_index, axis] = lbwsg_exposures[axis].values

        return exposure_values


class LBWSGPAFObserver(Component):
    CONFIGURATION_DEFAULTS = {
        "stratification": {
            "lbwsg_paf": {
                "exclude": [],
                "include": [],
            }
        }
    }

    def __init__(self, target: str):
        super().__init__()
        self.target = TargetString(target)

    # noinspection PyAttributeOutsideInit
    def setup(self, builder: Builder) -> None:
        self.lbwsg_exposure = builder.data.load(data_keys.LBWSG.EXPOSURE)
        self.risk_effect = builder.components.get_component(
            f"risk_effect.low_birth_weight_and_short_gestation_on_{self.target}"
        )
        self.config = builder.configuration.stratification.lbwsg_paf

        builder.results.register_adding_observation(
            name=f"calculated_lbwsg_paf_on_{self.target}",
            pop_filter="is_alive == True",
            aggregator=self.calculate_paf,
            requires_attributes=[
                "is_alive",
                "age",
                "sex",
                "lbwsg_category",
                self.risk_effect.relative_risk_name,
            ],
            additional_stratifications=self.config.include,
            excluded_stratifications=self.config.exclude,
            when="time_step__prepare",
        )

    def calculate_paf(self, x: pd.DataFrame) -> float:
        if x.empty:
            # Strata with no living simulants are handed over empty.
            return 0.0

        relative_risk = x[self.risk_effect.relative_risk_name].rename("relative_risk")
        lbwsg_category = x["lbwsg_category"]
        lbwsg_prevalence = self._get_stratum_exposure(x).rename(
            {"parameter": "lbwsg_category", "value": "prevalence"}, axis=1
        )[["lbwsg_category", "prevalence"]]

        mean_rrs = (
            pd.concat([lbwsg_category, relative_risk], axis=1)
            .groupby("lbwsg_category", as_index=False)
            .mean()
        )
        mean_rrs = mean_rrs.merge(lbwsg_prevalence, on="lbwsg_category")

        mean_rr = np.average(mean_rrs["relative_risk"], weights=mean_rrs["prevalence"])
        paf = (mean_rr - 1) / mean_rr

        return paf

    def _get_stratum_exposure(self, x: pd.DataFrame) -> pd.DataFrame:
        """Return the LBWSG exposure rows for the one sex and age group of the simulants in x."""
        sexes = x["sex"].unique()
        if len(sexes) != 1:
            raise ValueError(
                f"An LBWSG PAF stratum holds simulants of sexes {sorted(sexes)}, but "
                "LBWSGPAFObserver needs one sex per stratum. Check that 'sex' is among the "
                "simulation's stratifications."
            )
        sex, youngest, oldest = sexes[0], x["age"].min(), x["age"].max()
        exposure = self.lbwsg_exposure
        rows = exposure[
            (exposure["sex"] == sex)
            & (exposure["age_start"] <= youngest)
            & (oldest < exposure["age_end"])
        ]
        if rows.empty:
            raise ValueError(
                f"No LBWSG exposure age group for sex {sex} holds all of an LBWSG PAF "
                f"stratum's ages ({youngest} to {oldest}). Check that 'age_group' is among the "
                "simulation's stratifications and that the simulated ages are neonatal."
            )
        if not rows["parameter"].is_unique:
            raise ValueError(
                f"The LBWSG exposure has more than one row per category for sex {sex} at "
                f"ages {youngest} to {oldest}, for example from more than one year."
            )
        return rows
