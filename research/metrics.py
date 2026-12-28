"""Compare two compression assignments from four video ROC AUC values.

The core functions use the Python standard library. All arguments and returned
differences use the original AUC scale. Multiply differences by 100 for points.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CompressionGrid:
    """AUC for a genuine/fake class encoding pair. Stronger compression is CRF 32."""

    g23_f23: float
    g32_f23: float
    g23_f32: float
    g32_f32: float

    def __post_init__(self):
        if not all(0 <= value <= 1 for value in vars(self).values()):
            raise ValueError("Each AUC must lie between zero and one")

    @property
    def full_gap(self):
        return self.g32_f23 - self.g23_f32

    @property
    def matched_loss(self):
        return self.g23_f23 - self.g32_f32

    def fixed_total_gap(self, ratio: float):
        """Expected gap when half the clips receive each setting.

        ratio is the target genuine count divided by the fake count. The
        interpolation at non-integer counts is a sensitivity calculation.
        The probability that any fake gets CRF 32 is q in the first assignment
        and 1-q in the other. Every genuine clip in an assignment is alike in
        its CRF. Linearity of expectation applies to each fake's rank.
        """
        if not 0 < ratio <= 1:
            raise ValueError("The genuine-to-fake ratio must be in (0, 1]")
        q = (1 - ratio) / 2
        return (1 - q) * self.full_gap - q * self.matched_loss
