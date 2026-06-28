"""Symbolic substitutions and their Perron-Frobenius geometry.

A *substitution* on the alphabet ``{0, 1, ..., A-1}`` replaces each symbol by a
finite word over the same alphabet, e.g. the Fibonacci substitution
``0 -> [0, 1]``, ``1 -> [0]``.  Iterating the rule from a seed produces longer
and longer words.

The associated *incidence matrix* ``M`` (with ``M[i, k]`` = how many times symbol
``k`` appears in the image of symbol ``i``) governs the long-term geometry.  By
the Perron-Frobenius theorem, a primitive non-negative matrix has a unique
largest real eigenvalue whose left and right eigenvectors are strictly positive;
the right eigenvector sets the natural relative *durations* of the tiles this
package turns into music.

Symbols are 0-based integers throughout, which keeps them usable directly as
array indices.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Union

import numpy as np

__all__ = ["Substitution"]

Rule = Union[Mapping[int, Sequence[int]], Sequence[Sequence[int]]]


class Substitution:
    """A symbolic substitution over the alphabet ``{0, ..., A-1}``.

    Parameters
    ----------
    rule:
        Either a mapping ``{symbol: word}`` or a list ``[word_0, word_1, ...]``
        where index ``i`` is the image of symbol ``i``.  Keys (or list indices)
        must be exactly ``0, 1, ..., A-1`` and every symbol on a right-hand side
        must be a valid symbol.

    Examples
    --------
    >>> fib = Substitution({0: [0, 1], 1: [0]})
    >>> fib.alphabet_size
    2
    >>> fib.iterate(0, 3)
    [0, 1, 0, 0, 1]
    >>> round(fib.pf_eigenvalue, 6)
    1.618034
    """

    def __init__(self, rule: Rule):
        if isinstance(rule, Mapping):
            normalized: Dict[int, List[int]] = {int(k): list(v) for k, v in rule.items()}
        else:
            normalized = {i: list(word) for i, word in enumerate(rule)}

        if not normalized:
            raise ValueError("rule is empty; provide at least one symbol.")

        size = len(normalized)
        if set(normalized) != set(range(size)):
            raise ValueError(
                "rule keys must be exactly the contiguous alphabet "
                f"0..{size - 1}; got {sorted(normalized)}. Symbols are 0-based."
            )

        for sym, word in normalized.items():
            if len(word) == 0:
                raise ValueError(f"symbol {sym} maps to an empty word, which is not allowed.")
            for s in word:
                if not (0 <= s < size):
                    raise ValueError(
                        f"symbol {sym} maps to out-of-range symbol {s} "
                        f"(alphabet is 0..{size - 1})."
                    )

        self._rule: Dict[int, List[int]] = normalized
        self._size = size
        self._matrix = self._build_matrix()
        self._pf_value, self._right_pf, self._left_pf = self._perron_frobenius()

    # -- basic accessors ---------------------------------------------------

    @property
    def rule(self) -> Dict[int, List[int]]:
        """The substitution rule as a dict ``{symbol: word}`` (a copy)."""
        return {k: list(v) for k, v in self._rule.items()}

    @property
    def alphabet_size(self) -> int:
        """Number of symbols, ``A``."""
        return self._size

    @property
    def matrix(self) -> np.ndarray:
        """Incidence matrix ``M`` with ``M[i, k]`` = count of ``k`` in image of ``i``."""
        return self._matrix.copy()

    # -- Perron-Frobenius geometry ----------------------------------------

    @property
    def pf_eigenvalue(self) -> float:
        """The Perron-Frobenius (largest real) eigenvalue of the incidence matrix."""
        return self._pf_value

    @property
    def right_pf(self) -> np.ndarray:
        """Positive right Perron-Frobenius eigenvector (sets relative tile durations)."""
        return self._right_pf.copy()

    @property
    def left_pf(self) -> np.ndarray:
        """Positive left Perron-Frobenius eigenvector (asymptotic symbol frequencies)."""
        return self._left_pf.copy()

    # -- word generation ---------------------------------------------------

    def iterate(self, seed: int, n: int) -> List[int]:
        """Return ``S^n(seed)``: the word after applying the rule ``n`` times.

        ``iterate(seed, 0)`` is ``[seed]``.
        """
        self._check_symbol(seed, "seed")
        if n < 0:
            raise ValueError("n must be non-negative.")
        word = [seed]
        for _ in range(n):
            word = [s for sym in word for s in self._rule[sym]]
        return word

    def words(self, seed: int, n: int) -> List[List[int]]:
        """Return all iterates ``[S^0(seed), S^1(seed), ..., S^n(seed)]``."""
        self._check_symbol(seed, "seed")
        if n < 0:
            raise ValueError("n must be non-negative.")
        out = [[seed]]
        for _ in range(n):
            out.append([s for sym in out[-1] for s in self._rule[sym]])
        return out

    # -- internals ---------------------------------------------------------

    def _build_matrix(self) -> np.ndarray:
        M = np.zeros((self._size, self._size), dtype=float)
        for i in range(self._size):
            for s in self._rule[i]:
                M[i, s] += 1.0
        return M

    def _perron_frobenius(self):
        # Only the leading (largest-real-part) eigenpair is ever used, so we
        # select it directly rather than sorting the full spectrum. The left
        # eigenvectors of M are the right eigenvectors of M.T.
        right_vals, right_vecs = np.linalg.eig(self._matrix)
        left_vals, left_vecs = np.linalg.eig(self._matrix.T)

        i_right = int(np.argmax(right_vals.real))
        i_left = int(np.argmax(left_vals.real))

        pf_value = float(right_vals[i_right].real)
        right = self._positive(right_vecs[:, i_right].real.astype(float), "right")
        left = self._positive(left_vecs[:, i_left].real.astype(float), "left")
        return pf_value, right, left

    @staticmethod
    def _positive(vec: np.ndarray, which: str) -> np.ndarray:
        total = vec.sum()
        if abs(total) < 1e-12:
            raise ValueError(
                f"the {which} Perron-Frobenius eigenvector is numerically "
                "degenerate; is the substitution primitive?"
            )
        if total < 0:
            vec = -vec
        if np.any(vec <= 0):
            raise ValueError(
                f"the {which} Perron-Frobenius eigenvector is not strictly "
                "positive, so tile durations are not well-defined. This happens "
                "when the substitution is not primitive (no power of the "
                "incidence matrix is strictly positive)."
            )
        return vec

    def _check_symbol(self, sym: int, name: str) -> None:
        if not (0 <= sym < self._size):
            raise ValueError(f"{name} {sym} is out of range; alphabet is 0..{self._size - 1}.")

    def __repr__(self) -> str:
        body = ", ".join(f"{k}->{v}" for k, v in self._rule.items())
        return f"Substitution({body})"
