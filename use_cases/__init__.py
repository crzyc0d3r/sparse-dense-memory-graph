"""Practical domain use cases for `sparse_dense_memory`."""

from __future__ import annotations

from typing import Any

from .adaptive_support_calibration import (
    SupportCalibrationScenario,
    SupportEvalQuery,
    build_miscalibrated_initial_params,
    build_support_calibration_scenario,
    evaluate_support_query_set,
    run_adaptive_support_calibration,
)
from .clinical_care_continuity import (
    ClinicalCareScenario,
    ClinicalQuerySpec,
    build_clinical_care_scenario,
    run_clinical_care_continuity,
)
from .contract_compliance_audit import (
    ComplianceQuerySpec,
    ComplianceScenario,
    build_contract_compliance_scenario,
    run_contract_compliance_audit,
)

USE_CASE_RUNNERS = {
    "contract_compliance_audit": run_contract_compliance_audit,
    "clinical_care_continuity": run_clinical_care_continuity,
    "adaptive_support_calibration": run_adaptive_support_calibration,
}


def run_all_use_cases(*, seed: int = 42) -> dict[str, Any]:
    """Execute all practical use cases deterministically offline and return JSON payload."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")
    return {
        "use_cases": [
            run_contract_compliance_audit(seed=seed),
            run_clinical_care_continuity(seed=seed),
            run_adaptive_support_calibration(),
        ]
    }


__all__ = [
    "ClinicalCareScenario",
    "ClinicalQuerySpec",
    "ComplianceQuerySpec",
    "ComplianceScenario",
    "SupportCalibrationScenario",
    "SupportEvalQuery",
    "USE_CASE_RUNNERS",
    "build_clinical_care_scenario",
    "build_contract_compliance_scenario",
    "build_miscalibrated_initial_params",
    "build_support_calibration_scenario",
    "evaluate_support_query_set",
    "run_adaptive_support_calibration",
    "run_all_use_cases",
    "run_clinical_care_continuity",
    "run_contract_compliance_audit",
]
