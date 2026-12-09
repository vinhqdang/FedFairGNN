"""Experiment settings. E0 is the premise experiment, E1 checks how general its coding effect is,
E3 applies the approximate 2029 White coding to ACS data and measures the MENA group. E4 tests two E2/E3
observations on fresh data: years 2019 and 2022, sample seed 1, seeds 3..5.

E0 is the default everywhere, and every E0 setting stays as it was. E1 changes the states, the tasks,
the sample cap, the directories and the input rule for race and Hispanic origin. E3 changes the years,
the tasks, the directories and keeps the ancestry columns for group definitions.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

YEARS = (2019, 2021, 2022, 2023)
GROUP_COLUMNS = ("RAC1P", "RACWHT", "RACBLK", "HISP")
RACE_ETHNICITY_E0 = ("RAC1P", "RACAIAN", "RACASN", "RACBLK", "RACNH", "RACPI", "RACSOR", "RACWHT", "HISP")
LABEL = "label"
SAMPLE_SEED = 0

STATE_CODES = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08", "CT": "09", "DE": "10",
    "DC": "11", "FL": "12", "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18", "IA": "19",
    "KS": "20", "KY": "21", "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27",
    "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33", "NJ": "34", "NM": "35",
    "NY": "36", "NC": "37", "ND": "38", "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44",
    "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53",
    "WV": "54", "WI": "55", "WY": "56",
}

E0_STATES = ("CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI")
E0_TASKS = ("ACSIncome", "ACSEmployment", "ACSPublicCoverage")
E0_CATEGORICAL = {
    "ACSIncome": ("COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "SEX"),
    "ACSEmployment": ("SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
                      "NATIVITY", "DEAR", "DEYE", "DREM", "SEX"),
    "ACSPublicCoverage": ("SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
                          "NATIVITY", "DEAR", "DEYE", "DREM", "ESR", "ST", "FER"),
}

E1_STATES = tuple(sorted(STATE_CODES))
E1_TASKS = ("ACSIncome", "ACSEmployment", "ACSPublicCoverage", "ACSTravelTime", "ACSMobility",
            "ACSIncomePovertyRatio", "ACSHealthInsurance")
E1_CATEGORICAL = {
    "ACSIncome": E0_CATEGORICAL["ACSIncome"],
    "ACSEmployment": E0_CATEGORICAL["ACSEmployment"],
    "ACSPublicCoverage": E0_CATEGORICAL["ACSPublicCoverage"],
    "ACSTravelTime": ("SCHL", "MAR", "SEX", "DIS", "ESP", "MIG", "RELP", "PUMA", "ST", "CIT", "OCCP",
                      "JWTR", "POWPUMA"),
    "ACSMobility": ("SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIL", "ANC", "NATIVITY", "RELP",
                    "DEAR", "DEYE", "DREM", "GCL", "COW", "ESR"),
    "ACSIncomePovertyRatio": ("SCHL", "MAR", "SEX", "DIS", "ESP", "MIG", "CIT", "MIL", "ANC", "NATIVITY",
                              "RELP", "DEAR", "DEYE", "DREM", "GCL", "ESR", "OCCP"),
    "ACSHealthInsurance": ("SCHL", "MAR", "SEX", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY",
                           "DEAR", "DEYE", "DREM", "ESR", "ST", "FER"),
}


E3_YEARS = (2019, 2023)
E3_TASKS = ("ACSIncome", "ACSPublicCoverage", "ACSIncomePovertyRatio")
E3_EXTRA_COLUMNS = ("ANC1P", "ANC2P", "POBP")
E3_CATEGORICAL = {task: E1_CATEGORICAL[task] for task in E3_TASKS}

E4_YEARS = (2019, 2022)
E4_TASKS = ("ACSIncome", "ACSPublicCoverage")
E4_EXTRA_COLUMNS = ("ANC1P", "ANC2P", "POBP")
E4_SAMPLE_SEED = 1
E4_CATEGORICAL = {task: E1_CATEGORICAL[task] for task in E4_TASKS}

E5A_YEARS = (2019, 2021)
E5A_TASKS = ("ACSIncome", "ACSPublicCoverage")
E5A_EXTRA_COLUMNS = ("PWGTP",)
E5A_CATEGORICAL = {task: E1_CATEGORICAL[task] for task in E5A_TASKS}


@dataclass
class Experiment:
    name: str
    states: tuple
    tasks: tuple
    categorical: dict = field(repr=False)
    sample_cap: int
    processed_dir: str
    results_dir: Path
    race_rule: str
    per_state: bool
    years: tuple = YEARS
    extra_columns: tuple = ()
    sample_seed: int = 0
    record_filtered_count: bool = False

    def excludes_input(self, column):
        """True for columns that are never model inputs. Group columns are kept only for definitions."""
        if self.race_rule == "e0_set":
            return column in RACE_ETHNICITY_E0
        return column == "HISP" or column.startswith("RAC")


E0 = Experiment(
    name="e0", states=E0_STATES, tasks=E0_TASKS, categorical=E0_CATEGORICAL, sample_cap=50000,
    processed_dir="processed", results_dir=ROOT / "results" / "e0", race_rule="e0_set", per_state=False,
)

E1 = Experiment(
    name="e1", states=E1_STATES, tasks=E1_TASKS, categorical=E1_CATEGORICAL, sample_cap=20000,
    processed_dir="processed_e1", results_dir=ROOT / "results" / "e1", race_rule="prefix", per_state=True,
)

E3 = Experiment(
    name="e3", states=E1_STATES, tasks=E3_TASKS, categorical=E3_CATEGORICAL, sample_cap=20000,
    processed_dir="processed_e3", results_dir=ROOT / "results" / "e3", race_rule="prefix", per_state=False,
    years=E3_YEARS, extra_columns=E3_EXTRA_COLUMNS,
)

E4 = Experiment(
    name="e4", states=E1_STATES, tasks=E4_TASKS, categorical=E4_CATEGORICAL, sample_cap=20000,
    processed_dir="processed_e4", results_dir=ROOT / "results" / "e4", race_rule="prefix", per_state=False,
    years=E4_YEARS, extra_columns=E4_EXTRA_COLUMNS, sample_seed=E4_SAMPLE_SEED,
)

E5A = Experiment(
    name="e5a", states=E1_STATES, tasks=E5A_TASKS, categorical=E5A_CATEGORICAL, sample_cap=20000,
    processed_dir="processed_e5a", results_dir=ROOT / "results" / "e5a", race_rule="prefix", per_state=False,
    years=E5A_YEARS, extra_columns=E5A_EXTRA_COLUMNS, record_filtered_count=True,
)

EXPERIMENTS = {"e0": E0, "e1": E1, "e3": E3, "e4": E4, "e5a": E5A}


def get_experiment(name):
    try:
        return EXPERIMENTS[name]
    except KeyError:
        raise ValueError(f"unknown experiment {name!r}, expected one of {sorted(EXPERIMENTS)}")
