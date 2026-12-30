"""Python port of the OCRA mixed-model U-shaped assembly line decoder.

Source of truth: Dr.MoodiFiles\\New22Tasks\\*.m  (MATLAB R2014b/R2017b)
Ported 1:1 -- including MATLAB column-major linear indexing and the
first-minimum tie breaking rules -- so that results are comparable with
the existing report.txt / warmstart.inc artefacts.
"""

from .core import prepare_line, u_side, ga_decoder, validate_start
from .data22 import load_data22
from .data19 import load_data19
from .data61 import load_data61
from .data111 import load_data111
from .problem import OCRAProblem, make_objective, penalty, BIG

__all__ = ["prepare_line", "u_side", "ga_decoder", "validate_start",
           "load_data22", "load_data19", "load_data61", "load_data111",
           "OCRAProblem", "make_objective", "penalty", "BIG"]
