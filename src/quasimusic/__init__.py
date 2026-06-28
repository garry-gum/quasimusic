"""quasimusic: turn symbolic substitutions into self-similar MIDI music.

Quick start
-----------
>>> from quasimusic import Substitution, Composition
>>> fib = Substitution({0: [0, 1], 1: [0]})
>>> notes = [
...     {0: [60, 64, 67], 1: [62]},   # finest track
...     {0: [48], 1: [50]},           # coarser track
... ]
>>> comp = Composition(fib, seed=0, iterations=8, layers=2, tempo=120, notes=notes)
>>> comp.to_midi("fibonacci.mid")
"""

from .composition import Composition, Note, Tile
from .substitution import Substitution

__all__ = ["Substitution", "Composition", "Tile", "Note"]
__version__ = "0.1.0"
