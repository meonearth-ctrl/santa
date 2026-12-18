# santa/live.py
# Transcribe a long dictation while it is still being spoken. Every second a
# background thread looks at the audio recorded since the last piece; once
# ~20 s are waiting it cuts at the quietest pause and sends that piece to the
# Santa server, which recognizes it straight away. On key release only the
# audio after the last cut is left, so a 3-minute dictation finishes about as
# fast as a 20-second one. Short dictations never produce a piece, so they
# take exactly the normal path.

import itertools
import threading
import uuid
from typing import Callable, Optional

import numpy as np

# ── Tuning ───────────────────────────────────────────────────────────────────
PIECE_MIN_S = 20.0     # start looking for a cut once this much new audio waits
PIECE_MAX_S = 27.0     # never longer: one Whisper window on the GPU path (28 s)
SEARCH_FROM_S = 8.0    # a piece is at least this long
TAIL_GUARD_S = 0.8     # never cut in the last moment: the speaker may continue
PAUSE_S = 0.4          # width of the quiet stretch a cut is placed in
QUIET_RATIO = 0.3      # "a pause" = window level below this share of the median
CHECK_EVERY_S = 1.0


# ── Where to cut (pure, unit-tested) ─────────────────────────────────────────
def find_cut(mono: np.ndarray, rate: int, force: bool = False) -> Optional[int]:
    """Sample index in the middle of the quietest PAUSE_S stretch between
    SEARCH_FROM_S and min(PIECE_MAX_S, end - TAIL_GUARD_S). Returns None
    unless that stretch is a real pause, or `force` is set (the piece would
    otherwise grow past PIECE_MAX_S; then the quietest point is used)."""
    frame = max(1, rate // 50)                                    # 20 ms
    frames = len(mono) // frame
    if frames == 0:
        return None
    levels = np.sqrt(np.mean(mono[:frames * frame].reshape(frames, frame) ** 2, axis=1))
    width = max(1, int(PAUSE_S * 50))
    lo = int(SEARCH_FROM_S * 50)
    hi = min(int(PIECE_MAX_S * 50), int((len(mono) / rate - TAIL_GUARD_S) * 50)) - width
    if hi <= lo:
        return None
    window = np.convolve(levels, np.ones(width) / width, mode='valid')[lo:hi + 1]
    best = int(np.argmin(window))
    speech_level = float(np.median(levels[:hi + width])) or 1e-9
    if not force and float(window[best]) >= QUIET_RATIO * speech_level:
        return None
    return (lo + best + width // 2) * frame


# ── Live dictation session (one per recording) ───────────────────────────────
class LiveDictation:
    """Follows one recording. `recorder` is Whisper Local's AudioRecorder;
    `send_piece(session_id, index, samples_16k)` delivers a processed piece and
    raises on failure (the audio then simply stays for the final pass)."""

    def __init__(self, recorder, send_piece: Callable[[str, int, np.ndarray], None]):
        self.recorder = recorder
        self.send_piece = send_piece
        self.session_id = uuid.uuid4().hex
        self.rate = recorder._get_recording_sample_rate()
        self.pieces_sent = 0
        # Committed position in the recorder's chunk list: whole chunks plus an
        # offset into the next one (raw recording-rate samples).
        self._chunk_index = 0
        self._chunk_offset = 0
        self._stop = threading.Event()
        self._failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True, name='santa-live-dictation')

    def start(self) -> None:
        self._thread.start()

    def finish(self) -> None:
        """Stop looking for pieces (called before the recording is stopped)."""
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=10)

    @property
    def has_pieces(self) -> bool:
        return self.pieces_sent > 0

    def tail(self, chunks: list) -> np.ndarray:
        """Raw audio after the last piece, from the recording's final chunk list."""
        rest = chunks[self._chunk_index:]
        if not rest:
            return np.zeros((0,) + chunks[0].shape[1:], dtype=chunks[0].dtype) if chunks else np.zeros(0)
        return np.concatenate(rest, axis=0)[self._chunk_offset:]

    # ── Background loop ──────────────────────────────────────────────────
    def _loop(self) -> None:
        while not self._stop.wait(CHECK_EVERY_S):
            if self._failed:
                return
            try:
                self._maybe_send_piece()
            except Exception as exc:
                # The server refused or vanished: stop sending pieces. Audio not
                # yet sent stays in the recording, but sent pieces live only on
                # the server, so the final pass must still go through it.
                print(f'   ⚠ Live transcription paused ({type(exc).__name__}); finishing at the end.')
                self._failed = True

    def _pending_raw(self) -> np.ndarray:
        rec = self.recorder
        with rec._buffer_lock:
            if not rec.is_recording:
                return np.zeros(0)
            chunks = list(itertools.islice(rec._buffer, self._chunk_index, None))
        if not chunks:
            return np.zeros(0)
        return np.concatenate(chunks, axis=0)[self._chunk_offset:]

    def _maybe_send_piece(self) -> None:
        raw = self._pending_raw()
        seconds = len(raw) / self.rate
        if seconds < PIECE_MIN_S:
            return
        mono = raw.mean(axis=1) if raw.ndim > 1 else raw
        cut = find_cut(mono.astype(np.float32), self.rate,
                       force=seconds >= PIECE_MAX_S + TAIL_GUARD_S)
        if cut is None:
            return
        # Same processing the final recording gets (resample, noise, pause trims).
        piece = self.recorder._build_audio_array([raw[:cut]])
        if piece is not None and len(piece):
            self.send_piece(self.session_id, self.pieces_sent, np.asarray(piece, dtype=np.float32))
            self.pieces_sent += 1
        self._advance(cut)

    def _advance(self, samples: int) -> None:
        """Move the committed position forward by `samples` raw samples."""
        rec = self.recorder
        with rec._buffer_lock:
            chunks = list(itertools.islice(rec._buffer, self._chunk_index, None))
        offset = self._chunk_offset + samples
        for chunk in chunks:
            if offset < len(chunk):
                break
            offset -= len(chunk)
            self._chunk_index += 1
        self._chunk_offset = offset
