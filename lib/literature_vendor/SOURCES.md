# Clinical tool components

- `icustay_times.sql` is the unmodified MIT-LCP MIMIC Code PostgreSQL concept SQL from [mimic-iv/concepts_postgres/demographics/icustay_times.sql](https://raw.githubusercontent.com/MIT-LCP/mimic-code/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts_postgres/demographics/icustay_times.sql). The caller executes it against an in-memory database. License: MIMIC-CODE-LICENSE.txt.
- `mimic_anchor_range.py` contains only upstream `get_range` and its imports. [MIMIC-IV-Data-Pipeline source](https://raw.githubusercontent.com/healthylaife/MIMIC-IV-Data-Pipeline/338e17981ec1579f0f8c7dc5501752dbf851a1da/utils/hosp_preprocess_util.py). License: MIMIC-IV-PIPELINE-LICENSE.txt.
- `yaib_window.py` contains only upstream `stop_window_at` and its imports. [YAIB-cohorts source](https://raw.githubusercontent.com/rvandewater/YAIB-cohorts/d0e7d0cd7fe25f94ddbc2a6d89b6d6d12bc438ad/Python/src/ricu_utils.py). License: YAIB-COHORTS-LICENSE.txt.
