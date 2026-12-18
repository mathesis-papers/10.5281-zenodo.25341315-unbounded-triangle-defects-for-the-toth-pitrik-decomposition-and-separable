from fractions import Fraction
from itertools import product


def verify(predicate):
    if not predicate:
        raise ValueError("A witness identity failed")


def pauli_expectations(ket):
    left, right = ket
    cross = left.conjugate() * right
    readings = (2 * cross.real, 2 * cross.imag,
                (left.conjugate() * left - right.conjugate() * right).real)
    return tuple(Fraction(int(reading), 2) for reading in readings)


def readings(block, ket):
    x_axis, y_axis, z_axis = pauli_expectations(ket)
    if block == 0:
        return (x_axis, y_axis, z_axis, 0, 0, 0, 0)
    if block == 1:
        return (x_axis, z_axis, 0, y_axis, 0, 0, 1)
    return (0, 0, 0, x_axis, y_axis, z_axis, 2)


def check_plan(left, right):
    left_block, left_basis = left
    right_block, right_basis = right
    marginal_costs = []
    for left_ket, right_ket in zip(left_basis, right_basis):
        left_values = readings(left_block, left_ket)
        right_values = readings(right_block, right_ket)
        marginal_costs.append(sum(Fraction(value_left - value_right)**2
                                  for value_left, value_right in zip(left_values, right_values)) / 2)
    return sum(marginal_costs) / 2


x_basis = ((1 + 0j, 1 + 0j), (1 + 0j, -1 + 0j))
y_basis = ((1 + 0j, 1j), (1 + 0j, -1j))
ensembles = ((0, x_basis), (1, x_basis), (1, y_basis), (2, x_basis))

for _, basis in ensembles:
    for row, col in product(range(2), repeat=2):
        entry_times_four = sum(ket[row] * ket[col].conjugate() for ket in basis)
        verify(entry_times_four == (2 if row == col else 0))

first, midpoint_x, midpoint_y, last = ensembles
costs = (check_plan(first, midpoint_x), check_plan(midpoint_y, last), check_plan(first, last))
verify(costs == (Fraction(1, 2), Fraction(1, 2), Fraction(3)))
verify(costs[2] > 4 * costs[0])
print("Four ensembles: the two equal-weight projectors sum to the required half-projection.")
print("Paired plan costs (A–B, B–C, A–C): 1/2, 1/2, 3.")
print("The long plan cost exceeds four times either short plan cost.")

for epsilon in (Fraction(1, 2), Fraction(1, 10), Fraction(1, 100)):
    scalar_contribution = (Fraction(1, 2), Fraction(1, 2), Fraction(2))
    weighted_costs = tuple(cost - removed + epsilon**2
                           for cost, removed in zip(costs, scalar_contribution))
    verify(weighted_costs == (epsilon**2, epsilon**2, 1 + epsilon**2))
    verify(weighted_costs[2] > 4 * weighted_costs[0])
print("Weighted-plan squared costs checked at epsilon = 1/2, 1/10, 1/100: epsilon^2, epsilon^2, 1 + epsilon^2.")
