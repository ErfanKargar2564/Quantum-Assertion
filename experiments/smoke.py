"""Closed-form checks on Bell, GHZ and a marked two-qubit Grover search."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def check(circuit, expected):
    actual = Statevector.from_instruction(circuit).probabilities()
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    print(circuit.name, np.round(actual, 4).tolist())

for n in (2, 3):
    circuit = QuantumCircuit(n, name='Bell' if n == 2 else 'GHZ')
    circuit.h(0)
    for q in range(1, n):
        circuit.cx(0,q)
    expected = np.zeros(2**n)
    expected[[0,-1]] = 0.5
    check(circuit, expected)
g = QuantumCircuit(2, name='Grover target 11')
g.h([0,1])
g.cz(0,1)
g.h([0,1])
g.x([0,1])
g.cz(0,1)
g.x([0,1])
g.h([0,1])
check(g, [0,0,0,1])
