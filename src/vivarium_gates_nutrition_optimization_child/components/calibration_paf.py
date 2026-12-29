"""
====================
Calibration PAF fill
====================

Reindex a RiskEffect's calibration-constant (PAF) table onto a shared grid.

When two RiskEffects target the same rate -- here CGF and LBWSG on the
diarrheal/LRI excess mortality rate -- vph hands both PAF tables to the
``raw_union`` combiner, which aligns them by index. CGF is post-neonatal-specific
and LBWSG is neonatal-only. Left unaligned, the union produces NaN and setup
fails. Reindexing both onto ``sex x under-5 age bin x year`` with 0-fill lets
them combine. A simulation on a subnational artifact adds a ``subnational``
level with the subnationals of the artifact. Because the two risks are
age-disjoint, the fill changes no values.
"""

import pandas as pd
from vivarium.engine.framework.engine import Builder
from vivarium.engine.types import LookupTableData

from vivarium_gates_nutrition_optimization_child.components.location_level import (
    get_subnational,
    load_subnational_locations,
)
from vivarium_gates_nutrition_optimization_child.constants import data_keys

_NATIONAL_DIMENSION_COLUMNS = [
    "sex",
    "age_start",
    "age_end",
    "year_start",
    "year_end",
]
_SUBNATIONAL_DIMENSION_COLUMNS = ["subnational"] + _NATIONAL_DIMENSION_COLUMNS


def fill_paf_rows(builder: Builder, paf: LookupTableData) -> LookupTableData:
    """Reindex a PAF table onto the shared sex x under-5 age x year grid.

    On a subnational artifact the grid also has a ``subnational`` level with the
    subnationals of the artifact. When ``paf`` lacks that level its values are
    broadcast across every subnational. A ``location`` column is dropped. Missing
    rows are 0-filled. Non-DataFrame inputs (e.g. scalars) are returned unchanged.
    """
    if not isinstance(paf, pd.DataFrame):
        return paf

    # A national-level key keeps the artifact's country in a ``location`` column.
    # Every simulant has that country, so drop the column instead of letting it be
    # read as a value column, which the 0-fill would set to 0.0 on the new rows.
    paf = paf.drop(columns="location", errors="ignore")
    value_columns = [c for c in paf.columns if c not in _SUBNATIONAL_DIMENSION_COLUMNS]

    # Pull the canonical age bins from the artifact so boundaries match the
    # tables' own float representation exactly (avoids near-equal mismatches).
    age_bins = builder.data.load(data_keys.POPULATION.AGE_BINS)
    under_5 = (
        age_bins[age_bins["age_end"] <= 5.0][["age_start", "age_end"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    sexes = sorted(paf["sex"].unique())
    years = paf[["year_start", "year_end"]].drop_duplicates()

    grid = pd.DataFrame({"sex": sexes}).merge(under_5, how="cross").merge(years, how="cross")
    if get_subnational(builder) is None:
        dimension_columns = _NATIONAL_DIMENSION_COLUMNS
    else:
        dimension_columns = _SUBNATIONAL_DIMENSION_COLUMNS
        subnationals = pd.DataFrame({"subnational": load_subnational_locations(builder)})
        grid = subnationals.merge(grid, how="cross")

    merge_keys = [c for c in dimension_columns if c in paf.columns]
    filled = grid.merge(paf, on=merge_keys, how="left")
    filled[value_columns] = filled[value_columns].fillna(0.0)
    return filled[dimension_columns + value_columns]
