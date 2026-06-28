"""Fibonacci substitution -> a two-layer MIDI piece.

The Fibonacci substitution ``0 -> 0 1``, ``1 -> 0`` has Perron-Frobenius
eigenvalue equal to the golden ratio, so the two layers relate by that ratio.
Run this file to write ``fibonacci.mid`` in the current directory.
"""

from quasimusic import Composition, Substitution


def main() -> None:
    fib = Substitution({0: [0, 1], 1: [0]})

    # One voice per layer, finest layer first.
    # Finest layer plays a melody; the coarse layer plays slow bass notes.
    notes = [
        {0: [60, 64, 67], 1: [62, 65]},   # symbol 0 -> C major, symbol 1 -> Dm-ish
        {0: [36], 1: [41]},               # bass: C2 / F2
    ]

    comp = Composition(
        fib,
        seed=0,
        iterations=9,
        layers=2,
        tempo=120,
        notes=notes,
    )

    print(f"golden ratio (PF eigenvalue): {fib.pf_eigenvalue:.6f}")
    print(f"total duration: {comp.duration:.2f} s")
    print(f"tiles per layer: {[len(t) for t in comp.tiles]}")
    print(f"total notes: {len(comp.notes())}")

    comp.to_midi("fibonacci.mid")
    print("wrote fibonacci.mid")


if __name__ == "__main__":
    main()
