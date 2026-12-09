import numpy as np
import pytest

from src.domain_assignment.sparse_lowrank import greedy_V


@pytest.mark.parametrize(
    ("predictions", "expected_assignment", "expected_loss"),
    [
        (
            [[0.91, 0.54, 0.12], [0.54, 0.91, 0.17], [0.12, 0.17, 0.11]],
            [[1], [1], [0]],
            0.5380999508738542,
        ),
        ([[0.5, 0.7], [0.7, 0.5]], [[1], [1]], 0.680000014305115),
    ],
)
def test_greedy_v_preserves_legacy_float32_scoring(predictions, expected_assignment, expected_loss):
    assignment, loss = greedy_V(np.array(predictions, dtype=np.float32))

    # These assignments and losses come from the original integer-matrix implementation.
    np.testing.assert_array_equal(assignment, expected_assignment)
    assert loss == expected_loss
