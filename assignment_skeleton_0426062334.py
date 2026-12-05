"""EEE 6516 midterm, family S: superdense coding over a weakly entangled pair.

Student 0426062334: alpha = pi/8, message 00, N = 4000, seed 90843, p = 0.02.
Bit strings are in textbook order (qubit 0 leftmost).
Requires eee6516_helpers.py in the same folder.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

import eee6516_helpers as hp

STUDENT_ID = "0426062334"
FAMILY = "S"
ALPHA = np.pi / 8
MESSAGE = "00"
SHOTS = 4000
SEED = 90843
P_ERR = 0.02
OUT = "results_0426062334"
os.makedirs(OUT, exist_ok=True)

MESSAGES = ("00", "01", "10", "11")
# Wrong string that occurs for each message (only b0 flips).
WRONG = {"00": "10", "01": "11", "10": "00", "11": "01"}

# One counter for every sampled run: first run uses SEED, each further run adds 1.
_next_seed = SEED


def take_seed():
    global _next_seed
    s = _next_seed
    _next_seed += 1
    return s


# ---------------------------------------------------------------- analytics
def p_success_formula(alpha):
    """Task 1 result: P_succ = (1 + sin 2 alpha) / 2 for every message."""
    return (1 + np.sin(2 * alpha)) / 2


# ---------------------------------------------------------------- circuits
def build_circuit(alpha, message="00", measure=False):
    """Prepare |R_alpha>, encode Z^b0 X^b1 on qubit 0 (X first), decode at Bob."""
    if len(message) != 2 or any(bit not in "01" for bit in message):
        raise ValueError("message must be a two-bit string b0b1")
    qc = QuantumCircuit(2, 2 if measure else 0)
    # Preparation (two gates): Ry(2 alpha)|0> = cos(alpha)|0> + sin(alpha)|1>,
    # then CNOT(0 -> 1) gives cos(alpha)|00> + sin(alpha)|11>.
    qc.ry(2 * alpha, 0)
    qc.cx(0, 1)
    # Alice's encoding Z^b0 X^b1 (X is applied first).
    if message[1] == "1":
        qc.x(0)
    if message[0] == "1":
        qc.z(0)
    # Bob's decoding: CNOT 0 -> 1, then H on 0.
    qc.cx(0, 1)
    qc.h(0)
    if measure:
        qc.measure(0, 0)  # clbit 0 = b0
        qc.measure(1, 1)  # clbit 1 = b1
    return qc


def exact_distribution(alpha, message):
    """Exact decoded distribution from Statevector, textbook order."""
    qc = build_circuit(alpha, message, measure=False)
    sv = Statevector.from_instruction(qc).reverse_qargs()  # qubit 0 leftmost
    probs = sv.probabilities_dict()
    return {k: float(v) for k, v in sorted(probs.items()) if v > 1e-12}


def sample(alpha, message, shots, seed, p=0.0):
    qc = build_circuit(alpha, message, measure=True)
    return hp.run_counts(qc, shots=shots, seed=seed, p=p)


def success_stats(counts, message):
    n = sum(counts.values())
    k = counts.get(message, 0)
    est = k / n
    return est, hp.se_probability(est, n), k, n


# ---------------------------------------------------------------- Task 2
def task2_checks():
    print("\nTASK 2: exact Statevector distributions (textbook order b0b1)")
    ps = p_success_formula(ALPHA)
    for msg in MESSAGES:
        dist = exact_distribution(ALPHA, msg)
        print(f"alpha=pi/8, message={msg}: {dist}")
        assert np.isclose(dist.get(msg, 0.0), ps), "success probability mismatch"
        assert np.isclose(dist.get(WRONG[msg], 0.0), 1 - ps), "wrong-string mismatch"
        assert set(dist) <= {msg, WRONG[msg]}, "unexpected string has weight"
        # The helper's density-matrix routine at p = 0 must agree with Statevector.
        helper = hp.exact_probabilities(build_circuit(ALPHA, msg), p=0.0)
        for key in set(dist) | set(helper):
            assert np.isclose(dist.get(key, 0.0), helper.get(key, 0.0)), "helper mismatch"
    print(f"All four messages match P_succ = (1+sin 2a)/2 = {ps:.8f} "
          f"and P_wrong = {1 - ps:.8f}.")


# ---------------------------------------------------------------- Task 3
def task3a_four_messages():
    print("\nTASK 3A: four messages at alpha = pi/8, ideal sampling")
    for msg in MESSAGES:
        seed = take_seed()
        counts = sample(ALPHA, msg, SHOTS, seed)
        exact = exact_distribution(ALPHA, msg)
        est, se, k, n = success_stats(counts, msg)
        print(f"message={msg}, seed={seed}, counts={counts}")
        for key in sorted(counts):
            pk = counts[key] / n
            sek = hp.se_probability(pk, n)
            print(f"    P({key}) = {pk:.4f} +/- {sek:.4f}   (exact {exact.get(key, 0.0):.4f})")
        z = hp.z_score(est, exact.get(msg, 0.0), se)
        print(f"    success = {est:.4f} +/- {se:.4f}, z = {z:+.2f}")


def task3b_alpha_sweep():
    print("\nTASK 3B: message 00 over alpha, ideal sampling")
    alphas = [0.0, ALPHA, np.pi / 4, np.pi / 2 - ALPHA, np.pi / 2]
    labels = ["0", "pi/8", "pi/4", "3pi/8", "pi/2"]
    rows = []
    for a, lab in zip(alphas, labels):
        seed = take_seed()
        counts = sample(a, MESSAGE, SHOTS, seed)
        est, se, k, n = success_stats(counts, MESSAGE)
        exact = exact_distribution(a, MESSAGE).get(MESSAGE, 0.0)
        rows.append((a, est, se))
        print(f"alpha={lab}, seed={seed}, counts={counts}, "
              f"success={est:.4f} +/- {se:.4f}, exact={exact:.6f}, "
              f"z={hp.z_score(est, exact, se):+.2f}")

    grid = np.linspace(0, np.pi / 2, 201)
    plt.figure()
    plt.errorbar([r[0] for r in rows], [r[1] for r in rows],
                 yerr=[r[2] for r in rows], fmt="o", capsize=3, label="sampled (N = 4000)")
    plt.plot(grid, p_success_formula(grid), label=r"$(1+\sin 2\alpha)/2$")
    plt.xlabel(r"Entanglement angle $\alpha$ (rad)")
    plt.ylabel("Probability of decoding 00")
    plt.ylim(0.4, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "success_vs_alpha.png"), dpi=200)
    plt.close()


def task3c_error_vs_shots():
    print("\nTASK 3C: error against N, message 00 at alpha = pi/8")
    ns = [100, 200, 500, 1000, 2000, 4000, 8000, 16000]
    exact = exact_distribution(ALPHA, MESSAGE).get(MESSAGE, 0.0)
    errors, ses = [], []
    for n_shots in ns:
        seed = take_seed()
        counts = sample(ALPHA, MESSAGE, n_shots, seed)
        est, se, k, n = success_stats(counts, MESSAGE)
        err = abs(est - exact)
        errors.append(err)
        ses.append(se)
        print(f"N={n_shots}, seed={seed}, estimate={est:.5f}, SE={se:.5f}, "
              f"|error|={err:.5f}, exact={exact:.6f}")

    ref = np.array([np.sqrt(exact * (1 - exact) / n) for n in ns])  # true sigma/sqrt(N)
    plt.figure()
    # Zero errors cannot sit on a log axis, so floor them for display only.
    plt.loglog(ns, np.maximum(errors, 1e-5), "o", label="|estimate - exact|")
    plt.loglog(ns, ses, "s--", label="standard error")
    plt.loglog(ns, ref, ":", label=r"$\sqrt{P(1-P)/N}$")
    plt.xlabel("Shots N")
    plt.ylabel("Error in success probability")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "error_vs_shots.png"), dpi=200)
    plt.close()


# ---------------------------------------------------------------- Task 4
def task4_noise():
    print("\nTASK 4: success probability of message 00 under depolarising gate noise")
    rates = [0.0, P_ERR / 2, P_ERR, 2 * P_ERR]
    est_list, se_list, exact_list, exact_full = [], [], [], []
    for p in rates:
        seed = take_seed()
        counts = sample(ALPHA, MESSAGE, SHOTS, seed, p=p)
        est, se, k, n = success_stats(counts, MESSAGE)
        exact = hp.exact_probabilities(build_circuit(ALPHA, MESSAGE), p=p).get(MESSAGE, 0.0)
        full = hp.exact_probabilities(build_circuit(np.pi / 4, MESSAGE), p=p).get(MESSAGE, 0.0)
        est_list.append(est)
        se_list.append(se)
        exact_list.append(exact)
        exact_full.append(full)
        print(f"p={p:.4f}, seed={seed}, counts={counts}, success={est:.4f} +/- {se:.4f}, "
              f"exact noisy={exact:.6f}, z={hp.z_score(est, exact, se):+.2f}")

    print("\nLoss comparison (exact values)")
    ent_loss = 1 - exact_list[0]
    print(f"Weak-entanglement loss at p=0 (alpha=pi/8 vs 1): {ent_loss:.6f}")
    for p, ex, full in zip(rates, exact_list, exact_full):
        print(f"p={p:.4f}: gate-error loss at alpha=pi/8 = {exact_list[0] - ex:.6f}; "
              f"alpha=pi/4 (full entanglement) success = {full:.6f}, "
              f"gate-error loss there = {1 - full:.6f}")

    plt.figure()
    plt.errorbar(rates, est_list, yerr=se_list, fmt="o", capsize=4, label="sampled, alpha = pi/8")
    plt.plot(rates, exact_list, "s--", label="exact noisy, alpha = pi/8")
    plt.plot(rates, exact_full, "^:", label="exact noisy, alpha = pi/4 (reference)")
    plt.xlabel("Depolarising error rate per gate")
    plt.ylabel("Probability of decoding 00")
    plt.ylim(0.5, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "noise_study.png"), dpi=200)
    plt.close()


# ---------------------------------------------------------------- circuit figure
def drawing_circuit(alpha, message, measure=True):
    """Same gates as build_circuit, plus barriers so the three stages are visible.

    Used only for the figure; the simulated circuits are not changed.
    """
    qc = QuantumCircuit(2, 2 if measure else 0)
    qc.ry(2 * alpha, 0)
    qc.cx(0, 1)
    qc.barrier()
    if message[1] == "1":
        qc.x(0)
    if message[0] == "1":
        qc.z(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.h(0)
    if measure:
        qc.measure(0, 0)
        qc.measure(1, 1)
    return qc


def save_circuit_figures():
    """Save circuit diagrams (needs pylatexenc for Qiskit's matplotlib drawer)."""
    print("\nCIRCUIT FIGURES")
    # Message 00 (assigned): encoding is the identity, so nothing between the barriers.
    # Message 11: shows every possible encoding gate (X first, then Z).
    for msg in (MESSAGE, "11"):
        path = os.path.join(OUT, f"circuit_message{msg}.png")
        qc = drawing_circuit(ALPHA, msg)
        try:
            fig = qc.draw("mpl", style="iqp", fold=-1, scale=1.2)
            fig.savefig(path, dpi=250, bbox_inches="tight")
            plt.close(fig)
            print(f"saved {path}")
        except Exception as exc:
            # Fallback (e.g. pylatexenc missing): render the text diagram into a PNG.
            print(f"mpl circuit drawer failed ({exc!r}); using text drawing instead.\n"
                  f"  This script runs with: {sys.executable}\n"
                  f"  Install into THAT Python: \"{sys.executable}\" -m pip install pylatexenc")
            text = str(qc.draw("text", fold=-1))
            lines = text.splitlines()
            width = max(len(line) for line in lines)
            fig = plt.figure(figsize=(max(6.0, 0.085 * width), 0.2 * len(lines) + 0.4))
            fig.text(0.01, 0.98, text, family="monospace", fontsize=9, va="top", ha="left")
            fig.savefig(path, dpi=250, bbox_inches="tight")
            plt.close(fig)
            print(f"saved {path} (text version)")


def main():
    hp.print_environment(seed=SEED)
    print("student", STUDENT_ID, "family", FAMILY,
          {"alpha": ALPHA, "message": MESSAGE}, "shots", SHOTS, "p", P_ERR)
    print("Circuit for assigned message:")
    print(build_circuit(ALPHA, MESSAGE, measure=True).draw())
    save_circuit_figures()
    task2_checks()
    task3a_four_messages()
    task3b_alpha_sweep()
    task3c_error_vs_shots()
    task4_noise()
    print(f"\nFigures saved in ./{OUT}/ ; last seed used: {_next_seed - 1}")


if __name__ == "__main__":
    main()
