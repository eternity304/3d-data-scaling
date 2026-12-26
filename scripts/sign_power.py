"""Exact sensitivity of the pilot's two-sided sign diagnostic, conditional on no ties."""

from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class SignTest:
    """Symmetric binomial test, with an empty rejection region if n is too small."""

    pairs: int
    minimum_wins: int

    @classmethod
    def design(cls, pairs: int, alpha: float = 0.05) -> "SignTest":
        if pairs < 1 or not 0 < alpha < 1:
            raise ValueError("Require positive pair count and 0 < alpha < 1")
        tail_count = 0
        for wins in range(pairs, pairs // 2, -1):
            tail_count += comb(pairs, wins)
            if 2 * tail_count / (2**pairs) > alpha:
                return cls(pairs, wins + 1)
        return cls(pairs, pairs // 2 + 1)

    def rejection_probability(self, win_probability: float) -> float:
        """Sum both rejection tails under independent Bernoulli trials."""
        if not 0 <= win_probability <= 1:
            raise ValueError("Require a win probability in [0, 1]")
        n, p = self.pairs, win_probability
        return sum(
            comb(n, k) * p**k * (1 - p) ** (n - k)
            for k in range(n + 1)
            if k >= self.minimum_wins or k <= n - self.minimum_wins
        )


def main() -> None:
    print("pairs  min_wins  size    p=.65   p=.75   p=.85")
    for pairs in (8, 16, 24, 32, 40, 48, 64):
        test = SignTest.design(pairs)
        rates = [test.rejection_probability(p) for p in (0.5, 0.65, 0.75, 0.85)]
        print(f"{pairs:5}  {test.minimum_wins:8}  " + "  ".join(f"{r:.4f}" for r in rates))


if __name__ == "__main__":
    main()
