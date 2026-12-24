"""SoftBus: Pure-PyTorch Pluggable Compatibility Cartridges & Soft-Energy Verification."""

from .chunker import Clause, chunk_document, chunk_file
from .energy_solver import (
    eval_ast,
    hard_sat_solve_question,
    rel_violation_energy,
    soft_min_energy_for_doc_subset,
    soft_solve_question,
)
from .torch_cartridges import (
    CARTRIDGE_SPECS,
    CQA_LABELS,
    REL_LABELS,
    AtomicClauseHead,
    CqaSharedHead,
    CrossEnergyHead,
    EnergyRelationHead,
    IsomorphicLogicOp,
    extract_gpa_threshold,
    extract_spec_thresholds,
    load_cartridge,
    numeric_override_label,
    predict_bienc_sym,
    spec_numeric_compare,
)

__all__ = [
    "CARTRIDGE_SPECS",
    "CQA_LABELS",
    "REL_LABELS",
    "Clause",
    "EnergyRelationHead",
    "CrossEnergyHead",
    "IsomorphicLogicOp",
    "AtomicClauseHead",
    "CqaSharedHead",
    "load_cartridge",
    "predict_bienc_sym",
    "extract_gpa_threshold",
    "extract_spec_thresholds",
    "numeric_override_label",
    "spec_numeric_compare",
    "eval_ast",
    "rel_violation_energy",
    "soft_min_energy_for_doc_subset",
    "soft_solve_question",
    "hard_sat_solve_question",
    "chunk_document",
    "chunk_file",
]
