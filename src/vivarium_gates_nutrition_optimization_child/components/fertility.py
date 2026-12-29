"""
================
Fertility Models
================

Fertility module to create simulants from existing data

"""

from pathlib import Path

import numpy as np
import pandas as pd
from vivarium.engine import Component
from vivarium.engine.framework.engine import Builder
from vivarium.engine.framework.event import Event
from vivarium.public_health import utilities

from vivarium_gates_nutrition_optimization_child.constants import data_keys
from vivarium_gates_nutrition_optimization_child.utilities import sanitize_location

PREGNANCY_DURATION = pd.Timedelta(days=9 * utilities.DAYS_PER_MONTH)


def _get_fertility_data_directory(builder: Builder) -> Path:
    """Return the maternal-run output folder for the artifact's country.

    ``input_data.fertility_input_data_paths`` maps each lowercase country name to
    the ``child_data`` folder of a maternal model run.

    Raises
    ------
    ValueError
        If the mapping has no entry for the artifact's country.
    """
    country = sanitize_location(builder.data.load(data_keys.POPULATION.LOCATION))
    paths = builder.configuration.input_data.fertility_input_data_paths.to_dict()
    if country not in paths:
        raise ValueError(
            f"input_data.fertility_input_data_paths has no entry for {country}, the "
            f"country of the artifact. It has entries for {sorted(paths)}."
        )
    return Path(paths[country])


class FertilityLineList(Component):
    """
    This class will determine what simulants need to be added to the state table based on their birth data from existing
    line list data.  Simulants will be registered to the state table on the time steps in which their birth takes place.
    """

    #################
    # Setup methods #
    #################

    # noinspection PyAttributeOutsideInit
    def setup(self, builder: Builder):
        self.clock = builder.time.clock()
        self.simulant_creator = builder.population.get_simulant_creator()

        # Requirements for input data
        self.birth_records = self._get_birth_records(builder)

    @staticmethod
    def _get_birth_records(builder: Builder) -> pd.DataFrame:
        """
        Method to load existing fertility data to use as birth records.
        """
        data_directory = _get_fertility_data_directory(builder)
        scenario = builder.configuration.intervention.maternal_scenario
        draw = builder.configuration.input_data.input_draw_number
        seed = builder.configuration.randomness.random_seed

        # We changed the format and output type of the maternal model and so
        # we need to handle the different births datasets
        if (data_directory / f"scenario_{scenario}_draw_{draw}_seed_{seed}.hdf").exists():
            # old hdf format
            file_path = data_directory / f"scenario_{scenario}_draw_{draw}_seed_{seed}.hdf"
            birth_records = pd.read_hdf(file_path)
        else:
            # new parquet format
            births_path = (
                data_directory
                if not (data_directory / "births").exists()
                else data_directory / "births"
            )
            birth_records = pd.read_parquet(
                births_path,
                filters=[
                    ("scenario", "==", scenario),
                    ("input_draw", "==", draw),
                    ("random_seed", "==", seed),
                ],
            )
        birth_records["birth_date"] = pd.to_datetime(birth_records["birth_date"])
        return birth_records

    def on_time_step(self, event: Event) -> None:
        """Adds new simulants every time step determined by a simulant's birth date in the line list data.
        Parameters
        ----------
        event
            The event that triggered the function call.
        """
        birth_records = self.birth_records
        born_previous_step_mask = (birth_records["birth_date"] < self.clock()) & (
            birth_records["birth_date"] > self.clock() - event.step_size
        )
        born_previous_step = birth_records[born_previous_step_mask].copy()
        # everyone is currently born on the first time step so this is always empty after the first time step
        if born_previous_step.empty:
            return
        born_previous_step.loc[:, "maternal_id"] = born_previous_step.index
        # stillbirths should be initialized as dead and with exit time
        born_previous_step.loc[:, "is_alive"] = True
        born_previous_step.loc[:, "exit_time"] = np.datetime64("NaT")

        is_stillbirth = born_previous_step["pregnancy_outcome"] == "stillbirth"
        born_previous_step.loc[is_stillbirth, "alive"] = "dead"
        born_previous_step.loc[is_stillbirth, "exit_time"] = self.clock()

        simulants_to_add = len(born_previous_step)

        if simulants_to_add > 0:
            self.simulant_creator(
                simulants_to_add,
                population_configuration={
                    "age_start": 0,
                    "age_end": 0,
                    "sim_state": "time_step",
                    "new_births": born_previous_step,
                },
            )
