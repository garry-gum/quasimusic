# quasimusic

Turn symbolic substitutions into self-similar MIDI music.

A *substitution* replaces each symbol of an alphabet by a short word over the
same alphabet (for example the Fibonacci rule `0 -> 0 1`, `1 -> 0`). Iterating
the rule produces longer and longer self-similar words. `quasimusic` reads the
geometry of that substitution from its Perron-Frobenius eigenvector, lays the
iterates out as stacked layers of tiles that all span the same total time, and
lets you assign notes or chords to each symbol to produce a MIDI file.

This approach was studied in the paper [Quasimusic: tilings and meter](https://www.tandfonline.com/doi/abs/10.1080/17513472.2022.2082003) by
Rodrigo Trevino published in the Journal of Mathematisc and the Arts.

This is a Python port and clean-up of an original MATLAB project. 
Please send all issues/comments to rodrigo@trevino.cat

## Install

From a local clone:

```bash
pip install -e .
```

Dependencies are `numpy` and [`mido`](https://mido.readthedocs.io/) (a small,
pure-Python MIDI library). They install automatically.

## Quick start

```python
from quasimusic import Substitution, Composition

# The Fibonacci substitution. Symbols are 0-based integers.
fib = Substitution({0: [0, 1], 1: [0]})

# One "voice" per layer, finest layer first: notes[layer][symbol].
# A value can be a single note, a chord (list), or None / [] for a rest.
# The note numbers are in MIDI: 60 is middle C (a.k.a. C4). For example
# the chord [60, 64, 67] below is a C major chord.
notes = [
    {0: [60, 64, 67], 1: [62, 65]},   # finest layer: chords
    {0: [36],          1: [41]},       # coarse layer: slow bass
]

comp = Composition(
    fib,
    seed=0,          # starting symbol
    iterations=9,    # how many times to apply the rule (N)
    layers=2,        # how many stacked layers (L), 1 <= L <= N
    tempo=120,       # higher tempo -> shorter tiles
    notes=notes,
)

comp.to_midi("fibonacci.mid")
print(comp.duration)          # total length in seconds
print([len(t) for t in comp.tiles])   # tiles per layer
```

See the [`examples/`](examples) folder for runnable scripts
(`fibonacci.py`, `tribonacci.py`).

## How it works

1. **Incidence matrix.** For an alphabet of size `A`, the matrix `M` has
   `M[i, k]` equal to the number of times symbol `k` appears in the image of
   symbol `i`.

2. **Perron-Frobenius eigenvector.** For a primitive non-negative matrix there
   is a unique largest real eigenvalue (the expansion factor of the tiling)
   with a strictly positive right eigenvector. The components of that
   eigenvector give the natural relative *durations* of each symbol's tile.

3. **Tempo scaling.** Durations are scaled to seconds by
   `R = 60 * sum(left_pf) / ((right_pf . left_pf) * tempo)`, so the
   frequency-weighted mean base-tile duration is `60 / tempo` seconds. In other
   words `tempo` behaves like "base tiles per minute". The output does not
   depend on how the eigenvectors happen to be normalised.

4. **Layered tiling.** Layer `t` (counting from the finest, `t = 0`) realises
   the word `S^(N-t)(seed)` with every tile stretched by `pf_eigenvalue ** t`.
   Coarser layers therefore have fewer, longer tiles, and every layer spans the
   same total length. That shared length is what makes the layers stack into a
   self-similar hierarchy.

5. **Notes.** Each layer is decorated by a voice mapping symbols to notes. A
   tile of symbol `s` in layer `t` sounds `notes[t][s]` for the tile's duration.
   Empty entries are rests.

6. **MIDI.** Each layer becomes its own MIDI track. Times are kept in seconds
   internally and converted to ticks on write.

## API reference

### `Substitution(rule)`

`rule` is a dict `{symbol: word}` or a list `[word_0, word_1, ...]`. Symbols
must be the contiguous 0-based alphabet `0 .. A-1`.

- `alphabet_size` -> `A`
- `matrix` -> the incidence matrix `M`
- `pf_eigenvalue` -> Perron-Frobenius eigenvalue
- `right_pf`, `left_pf` -> positive PF eigenvectors
- `iterate(seed, n)` -> the word `S^n(seed)` (with `iterate(seed, 0) == [seed]`)
- `words(seed, n)` -> the list `[S^0(seed), ..., S^n(seed)]`

### `Composition(substitution, seed, iterations, layers, tempo, notes, velocity=120, channel=0)`

- `tiles` -> `tiles[layer]` is a list of `Tile(symbol, start, duration)` in time
  order (layer 0 is finest). Handy for plotting the geometry.
- `duration` -> total length in seconds
- `notes()` -> a flat list of `Note(track, channel, pitch, velocity, start, end)`
- `to_midi(path, ticks_per_beat=480, bpm=120)` -> write a Standard MIDI File

## License

MIT. See [LICENSE](LICENSE).
