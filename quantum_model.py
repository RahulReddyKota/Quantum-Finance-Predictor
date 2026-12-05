"""Quantum models — Qiskit Machine Learning, Aer simulator only.

QSVC is the main model: a quantum kernel (ZZFeatureMap) + classical SVM.
It is fast enough for a weekend and has no variational training loop.

VQC is the stretch goal: ZZFeatureMap + RealAmplitudes ansatz, COBYLA.
It is slower — keep the training set small.

Both expect 4 scaled features (StandardScaler output, clipped).
"""
from __future__ import annotations

import time


def make_feature_map(n_features: int = 4, reps: int = 2):
    from qiskit.circuit.library import ZZFeatureMap

    return ZZFeatureMap(feature_dimension=n_features, reps=reps, entanglement="linear")


def train_qsvc(X_train, y_train, reps: int = 2):
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_machine_learning.kernels import FidelityQuantumKernel

    kernel = FidelityQuantumKernel(feature_map=make_feature_map(X_train.shape[1], reps))
    model = QSVC(quantum_kernel=kernel)
    t0 = time.time()
    model.fit(X_train, y_train)
    return model, time.time() - t0


def train_vqc(X_train, y_train, reps: int = 2, maxiter: int = 50):
    from qiskit.circuit.library import RealAmplitudes
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.optimizers import COBYLA

    feature_map = make_feature_map(X_train.shape[1], reps)
    ansatz = RealAmplitudes(num_qubits=X_train.shape[1], reps=reps)
    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=maxiter),
    )
    t0 = time.time()
    vqc.fit(X_train, y_train)
    return vqc, time.time() - t0
