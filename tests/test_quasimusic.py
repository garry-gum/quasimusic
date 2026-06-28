"""Tests for quasimusic.

Run with:  pytest

The most important tests are mathematical: the Perron-Frobenius eigenvalue of
known substitutions, the self-similarity invariant (every track has the same
total length), and an explicit check that the first-tile bug from the original
MATLAB is fixed.
"""

import math
import os
import tempfile

import numpy as np
import pytest

from quasimusic import Composition, Substitution


# -- Substitution -------------------------------------------------------------

def test_fibonacci_matrix_and_eigenvalue():
    fib = Substitution({0: [0, 1], 1: [0]})
    assert fib.alphabet_size == 2
    assert np.array_equal(fib.matrix, np.array([[1.0, 1.0], [1.0, 0.0]]))
    golden = (1 + math.sqrt(5)) / 2
    assert fib.pf_eigenvalue == pytest.approx(golden)


def test_tribonacci_eigenvalue():
    # 0->[0,1], 1->[0,2], 2->[0]; PF eigenvalue is the tribonacci constant.
    trib = Substitution({0: [0, 1], 1: [0, 2], 2: [0]})
    assert trib.pf_eigenvalue == pytest.approx(1.839286755214161, abs=1e-9)


def test_iterate_and_words():
    fib = Substitution({0: [0, 1], 1: [0]})
    assert fib.iterate(0, 0) == [0]
    assert fib.iterate(0, 1) == [0, 1]
    assert fib.iterate(0, 3) == [0, 1, 0, 0, 1]
    assert fib.iterate(0, 4) == [0, 1, 0, 0, 1, 0, 1, 0]
    ws = fib.words(0, 3)
    assert ws == [[0], [0, 1], [0, 1, 0], [0, 1, 0, 0, 1]]


def test_pf_vectors_positive():
    sub = Substitution({0: [0, 1], 1: [0, 0]})
    assert np.all(sub.right_pf > 0)
    assert np.all(sub.left_pf > 0)


def test_invalid_rules_raise():
    with pytest.raises(ValueError):
        Substitution({0: [0, 1], 2: [0]})        # non-contiguous keys
    with pytest.raises(ValueError):
        Substitution({0: [0, 5]})                # out-of-range symbol
    with pytest.raises(ValueError):
        Substitution({0: []})                    # empty image


# -- Composition geometry -----------------------------------------------------

def _simple_voices(layers, alphabet):
    # every symbol -> a single note, distinct per track
    return [{s: 60 + s for s in range(alphabet)} for _ in range(layers)]


def test_all_tracks_have_equal_length():
    fib = Substitution({0: [0, 1], 1: [0]})
    comp = Composition(fib, seed=0, iterations=8, layers=4, tempo=120,
                       notes=_simple_voices(4, 2))
    lengths = [track[-1].end for track in comp.tiles]
    assert max(lengths) - min(lengths) < 1e-9
    assert comp.duration == pytest.approx(lengths[0])


def test_track_uses_expected_word_length():
    fib = Substitution({0: [0, 1], 1: [0]})
    N, L = 8, 3
    comp = Composition(fib, seed=0, iterations=N, layers=L, tempo=120,
                       notes=_simple_voices(L, 2))
    # track t realises S^(N-t)(seed)
    for t in range(L):
        assert len(comp.tiles[t]) == len(fib.iterate(0, N - t))


def test_tiles_are_contiguous_and_durations_match_symbols():
    fib = Substitution({0: [0, 1], 1: [0]})
    comp = Composition(fib, seed=0, iterations=7, layers=2, tempo=90,
                       notes=_simple_voices(2, 2))
    base = {s: comp.tiles[0][i].duration
            for i, s in enumerate(fib.iterate(0, 7))}  # finest track => base durs
    for track in comp.tiles:
        for a, b in zip(track, track[1:]):
            assert a.end == pytest.approx(b.start)     # no gaps/overlaps
    # base durations are in proportion to the right PF eigenvector
    ratio = base[0] / base[1]
    assert ratio == pytest.approx(fib.right_pf[0] / fib.right_pf[1])


def test_first_tile_bug_is_fixed():
    # A substitution whose seed does NOT begin its own image: the leading symbol
    # of S^n(seed) alternates, so the original MATLAB's first-tile bug would
    # assign the wrong duration. Here the first tile must match its own symbol.
    sub = Substitution({0: [1, 0], 1: [0]})        # seed 0 -> starts with 1
    N, L = 6, 3
    comp = Composition(sub, seed=0, iterations=N, layers=L, tempo=120,
                       notes=_simple_voices(L, 2))
    # base durations from the finest track (stretch == 1)
    base = {s: None for s in range(2)}
    for tile in comp.tiles[0]:
        base[tile.symbol] = tile.duration
    for t, track in enumerate(comp.tiles):
        stretch = sub.pf_eigenvalue ** t
        first = track[0]
        assert first.start == 0.0
        # first tile duration is set by its OWN symbol, not some other word's
        assert first.duration == pytest.approx(stretch * base[first.symbol])


# -- Notes, chords, rests -----------------------------------------------------

def test_chords_and_rests():
    fib = Substitution({0: [0, 1], 1: [0]})
    voices = [
        {0: [60, 64, 67], 1: None},   # symbol 1 is a rest in finest track
        {0: 48, 1: []},               # scalar note; empty-list rest
    ]
    comp = Composition(fib, seed=0, iterations=6, layers=2, tempo=120, notes=voices)
    notes = comp.notes()
    # no note should ever have pitch from a rest symbol on its track
    # count chord notes on track 0: 3 per symbol-0 tile, 0 per symbol-1 tile
    n_sym0_track0 = sum(1 for s in fib.iterate(0, 6) if s == 0)
    track0_notes = [n for n in notes if n.track == 0]
    assert len(track0_notes) == 3 * n_sym0_track0
    assert all(0 <= n.pitch <= 127 for n in notes)


def test_missing_voice_entry_raises():
    fib = Substitution({0: [0, 1], 1: [0]})
    with pytest.raises(KeyError):
        Composition(fib, seed=0, iterations=5, layers=1, tempo=120,
                    notes=[{0: 60}]).notes()   # symbol 1 missing


def test_layers_must_not_exceed_iterations():
    fib = Substitution({0: [0, 1], 1: [0]})
    with pytest.raises(ValueError):
        Composition(fib, seed=0, iterations=3, layers=4, tempo=120,
                    notes=_simple_voices(4, 2))


# -- MIDI output --------------------------------------------------------------

def test_to_midi_roundtrip():
    mido = pytest.importorskip("mido")
    fib = Substitution({0: [0, 1], 1: [0]})
    comp = Composition(fib, seed=0, iterations=7, layers=2, tempo=120,
                       notes=[{0: [60, 64], 1: [62]}, {0: [48], 1: [50]}])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "out.mid")
        comp.to_midi(path)
        assert os.path.exists(path)
        mid = mido.MidiFile(path)
        assert len(mid.tracks) == 2
        # number of note_on events with velocity>0 equals number of sounding notes
        on = sum(1 for tr in mid.tracks for m in tr
                 if m.type == "note_on" and m.velocity > 0)
        assert on == len(comp.notes())
