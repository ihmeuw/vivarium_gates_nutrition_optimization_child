from pathlib import Path

import vivarium_gates_nutrition_optimization_child
from vivarium_gates_nutrition_optimization_child.constants import metadata

BASE_DIR = Path(vivarium_gates_nutrition_optimization_child.__file__).resolve().parent
CLUSTER_BASE_DIR = Path(
    "/mnt/team/simulation_science/pub/models/vivarium_gates_nutrition_optimization_child/"
)

ARTIFACT_ROOT = BASE_DIR / "artifacts"
MODEL_SPEC_DIR = BASE_DIR / "model_specifications"
RAW_DATA_DIR = BASE_DIR / "data/raw"

BASELINE_IFA_COVERAGE_CSV = RAW_DATA_DIR / "baseline_ifa.csv"

IFA_GA_SHIFT_DATA_DIR = RAW_DATA_DIR / "ifa_gestational_age_shifts"
MMS_GA_SHIFT_1_DATA_DIR = RAW_DATA_DIR / "mms_gestational_age_shifts/shift1"
MMS_GA_SHIFT_2_DATA_DIR = RAW_DATA_DIR / "mms_gestational_age_shifts/shift2"
WASTING_TREATMENT_PARAMETERS_DIR = RAW_DATA_DIR / "wasting_treatment_parameters"
WASTING_RELATIVE_RISKS = (
    CLUSTER_BASE_DIR / "raw_data/wasting_rrs_with_subcategories_only_locations.csv"
)
PROBABILITIES_OF_WORSE_MAM_EXPOSURE = RAW_DATA_DIR / "worse_exp_frac_only_loc.csv"

# Inputs with a national and a subnational version, keyed by location level.
# The README section "Input data" lists the files.
_NATIONAL = metadata.LOCATION_LEVELS.NATIONAL
_SUBNATIONAL = metadata.LOCATION_LEVELS.SUBNATIONAL
SQLNS_RISK_RATIOS = {
    _NATIONAL: RAW_DATA_DIR / "sqlns_effects" / _NATIONAL / "sqlns_effects.csv",
    _SUBNATIONAL: RAW_DATA_DIR / "sqlns_effects" / _SUBNATIONAL / "sqlns_effects.csv",
}
WASTING_TRANSITIONS_DATA_DIR = {
    _NATIONAL: RAW_DATA_DIR / "wasting_transition_rates" / _NATIONAL,
    _SUBNATIONAL: RAW_DATA_DIR / "wasting_transition_rates" / _SUBNATIONAL,
}
UNDERWEIGHT_CONDITIONAL_DISTRIBUTIONS_DIR = {
    _NATIONAL: CLUSTER_BASE_DIR / "raw_data/underweight_exp" / _NATIONAL,
    _SUBNATIONAL: CLUSTER_BASE_DIR / "raw_data/underweight_exp" / _SUBNATIONAL,
}
CGF_PAFS_DIR = {
    _NATIONAL: CLUSTER_BASE_DIR / "raw_data/cgf_pafs" / _NATIONAL,
    _SUBNATIONAL: CLUSTER_BASE_DIR / "raw_data/cgf_pafs" / _SUBNATIONAL,
}
# The outputs of the LBWSG PAF simulation, which the artifact build reads.
LBWSG_PAF_OUTPUT_DIR = {
    _NATIONAL: BASE_DIR / "data/lbwsg_paf_outputs" / _NATIONAL,
    _SUBNATIONAL: BASE_DIR / "data/lbwsg_paf_outputs" / _SUBNATIONAL,
}

SUBNATIONAL_PERCENTAGES = RAW_DATA_DIR / "subnational_percentages.csv"
SQLNS_TARGETING_GHI = RAW_DATA_DIR / "sqlns_targeting_ghi.csv"
