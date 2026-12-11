"""Measure whether an LLM judge agrees with a human before letting it gate anything."""

from judge_agreement.metrics import (
                                     bootstrap_ci,
                                     cohen_kappa,
                                     fleiss_kappa,
                                     interpret,
                                     krippendorff_alpha,
                                     percent_agreement,
                                     scott_pi,
                                     weighted_kappa,
)

__version__ = "0.1.0"
__all__ = ["percent_agreement", "cohen_kappa", "weighted_kappa", "scott_pi",
           "fleiss_kappa", "krippendorff_alpha", "bootstrap_ci", "interpret",
           "__version__"]
