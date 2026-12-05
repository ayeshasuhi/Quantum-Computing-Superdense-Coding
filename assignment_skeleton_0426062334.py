# EEE 6516 midterm assignment: skeleton (replace every TODO).
# Copyright (c) 2026 Sajid Muhaimin Choudhury. All rights reserved.

"""Your midterm simulation study. Run with:  python assignment_skeleton.py

Keep eee6516_helpers.py in the same folder. One command must regenerate
every number and figure in your report. Use textbook qubit order
(qubit 0 leftmost) for every bit string you report.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                  # write figures to files
import matplotlib.pyplot as plt         # noqa: E402
from qiskit import QuantumCircuit       # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402,F401

import eee6516_helpers as hp           # noqa: E402

# ---- 1. Personal parameters (copy exactly from the issued table) ----
STUDENT_ID = "TODO"
FAMILY = "TODO"            # T, S, C or B
PARAMS = {}                # TODO: e.g. {"theta": ..., "phi": ...}
SHOTS = 0                  # TODO: issued N
SEED = 0                   # TODO: issued seed
P_ERR = 0.0                # TODO: issued error rate p


def build_circuit(measure=True):
    """TODO (Task 2): return the QuantumCircuit for your family."""
    raise NotImplementedError


def predictions():
    """TODO (Task 1): your hand predictions, typed in as numbers."""
    raise NotImplementedError


def exact_check():
    """TODO (Task 2): Statevector check in textbook order."""
    raise NotImplementedError


def sampled_run():
    """TODO (Task 3): run with SHOTS and SEED; estimates and SEs."""
    raise NotImplementedError


def error_against_shots():
    """TODO (Task 3): N = 100, 1000, 10000; save a plot."""
    raise NotImplementedError


def noise_study():
    """TODO (Task 4): rates 0, P_ERR/2, P_ERR, 2*P_ERR; save a plot."""
    raise NotImplementedError


def main():
    hp.print_environment(seed=SEED)
    print("student", STUDENT_ID, "family", FAMILY, PARAMS)
    # TODO: call the functions above in order and print every number
    # that appears in your report.


if __name__ == "__main__":
    main()
