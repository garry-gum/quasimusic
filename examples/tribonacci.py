"""Tribonacci substitution -> a three-layer MIDI piece with a rest.

``0 -> 0 1``, ``1 -> 0 2``, ``2 -> 0`` has Perron-Frobenius eigenvalue equal to
the tribonacci constant (~1.8393).  This example also shows a rest: symbol 2 is
silent in the middle layer (``None``).
"""

from quasimusic import Composition, Substitution


def main() -> None:
    trib = Substitution({0: [0, 1], 1: [0, 2], 2: [0]})

    notes = [
        {0: [72], 1: [74], 2: [76]},        # finest: high melody
        {0: [60, 64], 1: [62, 65], 2: None},  # middle: chords, symbol 2 rests
        {0: [36], 1: [38], 2: [41]},        # coarse: bass
    ]

    comp = Composition(
        trib,
        seed=0,
        iterations=8,
        layers=3,
        tempo=100,
        notes=notes,
    )

    print(f"tribonacci constant (PF eigenvalue): {trib.pf_eigenvalue:.6f}")
    print(f"total duration: {comp.duration:.2f} s")
    print(f"tiles per layer: {[len(t) for t in comp.tiles]}")

    comp.to_midi("tribonacci.mid")
    print("wrote tribonacci.mid")


if __name__ == "__main__":
    main()
