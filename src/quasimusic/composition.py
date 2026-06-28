"""Turn a substitution into a layered, self-similar piece of music.

Given a :class:`~quasimusic.substitution.Substitution`, a seed symbol, a number
of iterations ``N`` and a number of layers ``L``, a :class:`Composition` builds
``L`` tracks of tiles.  Each tile carries a symbol, a start time and a duration
(seconds).  All tracks span the *same* total length but subdivide it at
different scales, so they stack into a self-similar hierarchy:

* track ``0`` is the finest: the full word ``S^N(seed)`` with base tile
  durations;
* track ``t`` uses the shorter word ``S^(N-t)(seed)`` with every tile stretched
  by ``pf_eigenvalue ** t``, so it stays the same total length with fewer,
  longer tiles.

Each track is decorated by a *voice*: a mapping from symbol to the notes played
while that symbol's tile sounds.  A voice entry may be a single MIDI note, a
chord (list of notes), or empty / ``None`` for a rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from .substitution import Substitution

__all__ = ["Tile", "Note", "Composition"]

# A voice maps each symbol to the notes it sounds: a single note, a chord,
# or None/[] for a rest.
Chord = Union[int, Sequence[int], None]
Voice = Mapping[int, Chord]


@dataclass(frozen=True)
class Tile:
    """One tile: symbol ``symbol`` occupying ``[start, start + duration)`` seconds."""

    symbol: int
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass(frozen=True)
class Note:
    """One sounding note, with times in seconds."""

    track: int
    channel: int
    pitch: int
    velocity: int
    start: float
    end: float


class Composition:
    """A self-similar musical composition built from a substitution.

    Parameters
    ----------
    substitution:
        The substitution rule.
    seed:
        Starting symbol (0-based) the rule is iterated from.
    iterations:
        Number of substitution steps, ``N``.  Larger ``N`` means a longer,
        finer piece.
    layers:
        Number of layers / tracks, ``L``.  Must satisfy ``1 <= L <= N``.  Track
        ``t`` realises ``S^(N-t)(seed)``.
    tempo:
        Tempo parameter (see Notes).  Higher tempo means shorter tiles.
    notes:
        One :data:`Voice` per track, finest track first, indexed
        ``notes[track][symbol]``.  May be a list of dicts or a dict of dicts.
        Each value is a MIDI note, a chord (list of notes), or ``None`` / ``[]``
        for a rest.
    velocity:
        MIDI velocity (0-127) for every emitted note. Default 120.
    channel:
        MIDI channel (0-15) for every emitted note. Default 0.

    Notes
    -----
    Tile durations reproduce the scaling of the original ``quasimusic.m``:
    base duration of symbol ``s`` is ``R * right_pf[s]`` seconds with
    ``R = 60 * sum(left_pf) / ((right_pf . left_pf) * tempo)``.  This makes the
    frequency-weighted mean base-tile duration equal to ``60 / tempo`` seconds,
    so ``tempo`` behaves like "base tiles per minute".  The result does not
    depend on how the eigenvectors are normalised.

    This is the corrected geometry: each tile (including the first of every
    track) takes its duration from its own symbol.  The original MATLAB had a
    bug where the first tile of each layer drew its duration from a different
    word; it was invisible whenever the seed begins its own image (e.g.
    Fibonacci) but wrong otherwise.
    """

    def __init__(
        self,
        substitution: Substitution,
        seed: int,
        iterations: int,
        layers: int,
        tempo: float,
        notes: Union[Sequence[Voice], Mapping[int, Voice]],
        velocity: int = 120,
        channel: int = 0,
    ):
        if iterations < 1:
            raise ValueError("iterations (N) must be at least 1.")
        if not (1 <= layers <= iterations):
            raise ValueError(
                f"need 1 <= layers <= iterations; got layers={layers}, iterations={iterations}."
            )
        if tempo <= 0:
            raise ValueError("tempo must be positive.")
        if not (0 <= velocity <= 127):
            raise ValueError("velocity must be in 0..127.")
        if not (0 <= channel <= 15):
            raise ValueError("channel must be in 0..15.")

        self.substitution = substitution
        self.seed = seed
        self.iterations = iterations
        self.layers = layers
        self.tempo = tempo
        self.velocity = velocity
        self.channel = channel
        self._voices = self._normalize_voices(notes, layers)

        self._tiles = self._build_tiles()

    # -- geometry ----------------------------------------------------------

    @property
    def tiles(self) -> List[List[Tile]]:
        """The tiling as ``tiles[track]`` -> list of :class:`Tile` in time order.

        Track 0 is the finest. Useful for plotting the substitution geometry.
        """
        return [list(track) for track in self._tiles]

    @property
    def duration(self) -> float:
        """Total length of the piece in seconds (identical for every track)."""
        return max((track[-1].end for track in self._tiles if track), default=0.0)

    def _build_tiles(self) -> List[List[Tile]]:
        sub = self.substitution
        pf = sub.pf_eigenvalue
        right = sub.right_pf
        left = sub.left_pf

        # Base duration (seconds) per symbol; see class Notes for the scaling.
        scale = (60.0 * left.sum()) / (float(right @ left) * self.tempo)
        base = scale * right  # base[s] = duration of symbol s at the finest scale

        words = sub.words(self.seed, self.iterations)  # words[k] == S^k(seed)

        tracks: List[List[Tile]] = []
        for t in range(self.layers):
            word = words[self.iterations - t]   # S^(N-t)(seed)
            stretch = pf ** t                   # tiles get longer as tracks coarsen
            track: List[Tile] = []
            place = 0.0
            for sym in word:
                d = stretch * base[sym]
                track.append(Tile(sym, place, d))
                place += d
            tracks.append(track)
        return tracks

    # -- notes -------------------------------------------------------------

    def notes(self) -> List[Note]:
        """Return every sounding :class:`Note`, ordered by start time then track."""
        out: List[Note] = []
        for t, track in enumerate(self._tiles):
            voice = self._voices[t]
            for tile in track:
                chord = self._chord_for(voice, tile.symbol, t)
                for pitch in chord:
                    out.append(
                        Note(
                            track=t,
                            channel=self.channel,
                            pitch=int(pitch),
                            velocity=self.velocity,
                            start=tile.start,
                            end=tile.end,
                        )
                    )
        out.sort(key=lambda n: (n.start, n.track, n.pitch))
        return out

    # -- output ------------------------------------------------------------

    def to_midi(self, path: str, ticks_per_beat: int = 480, bpm: float = 120.0) -> None:
        """Write the composition to a Standard MIDI File at ``path``.

        Note times are stored in seconds internally and converted to ticks
        using ``ticks_per_beat`` and ``bpm``; the chosen ``bpm`` only affects
        tick resolution, not the audible timing, which is fixed in seconds.
        Each track becomes its own MIDI track.
        """
        # Imported here so importing quasimusic.substitution stays dependency-light.
        import mido

        tempo_us = mido.bpm2tempo(bpm)

        def to_ticks(seconds: float) -> int:
            return int(round(mido.second2tick(seconds, ticks_per_beat, tempo_us)))

        mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
        all_notes = self.notes()

        for t in range(self.layers):
            track = mido.MidiTrack()
            mid.tracks.append(track)
            track.append(mido.MetaMessage("track_name", name=f"layer {t}", time=0))
            if t == 0:
                track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))

            # Build absolute-tick on/off events for this track.
            events = []  # (tick, is_on, pitch, velocity)
            for n in all_notes:
                if n.track != t:
                    continue
                events.append((to_ticks(n.start), 1, n.pitch, n.velocity))
                events.append((to_ticks(n.end), 0, n.pitch, 0))
            # At equal ticks, process note-offs before note-ons.
            events.sort(key=lambda e: (e[0], e[1]))

            prev = 0
            for tick, is_on, pitch, vel in events:
                delta = tick - prev
                prev = tick
                msg_type = "note_on" if is_on else "note_off"
                track.append(
                    mido.Message(
                        msg_type, note=pitch, velocity=vel,
                        channel=self.channel, time=delta,
                    )
                )
            track.append(mido.MetaMessage("end_of_track", time=0))

        mid.save(path)

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _normalize_voices(
        notes: Union[Sequence[Voice], Mapping[int, Voice]], layers: int
    ) -> List[Dict[int, Chord]]:
        if isinstance(notes, Mapping):
            if set(notes) != set(range(layers)):
                raise ValueError(
                    f"notes must specify tracks 0..{layers - 1}; got {sorted(notes)}."
                )
            seq = [notes[t] for t in range(layers)]
        else:
            seq = list(notes)
            if len(seq) != layers:
                raise ValueError(
                    f"notes must have one voice per layer ({layers}); got {len(seq)}."
                )
        voices: List[Dict[int, Chord]] = []
        for v in seq:
            if not isinstance(v, Mapping):
                raise ValueError("each voice must be a mapping {symbol: notes}.")
            voices.append(dict(v))
        return voices

    @staticmethod
    def _chord_for(voice: Mapping[int, Chord], symbol: int, track: int) -> List[int]:
        if symbol not in voice:
            raise KeyError(
                f"voice for track {track} has no entry for symbol {symbol}; "
                "add it (use None or [] for a rest)."
            )
        chord = voice[symbol]
        if chord is None:
            return []
        if np.isscalar(chord):
            return [int(chord)]  # type: ignore[arg-type]
        return [int(p) for p in chord]  # type: ignore[union-attr]
