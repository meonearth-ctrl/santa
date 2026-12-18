# santa/accel_parakeet.py
# Optional English-only engine: NVIDIA Parakeet TDT 0.6B v2 through the MLX
# library (parakeet-mlx) on the Apple GPU. Parakeet is a transducer model, not
# Whisper: no 30 s window, no initial prompt, and it is reported to be much
# faster than Whisper on Apple Silicon. It knows no Hindi, Hinglish, Arabic or
# Bengali, so Santa uses it ONLY when the language is set to English and the
# setting `english_engine` is 'parakeet'. Anything else, and any failure,
# goes to Whisper as before. Run santa-app/benchmark_english.py on the Mac to
# compare it with Whisper before switching it on.

import logging
import sys
import platform
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)

REPO = 'mlx-community/parakeet-tdt-0.6b-v2'      # English; v3 adds European languages only
ENGINE_LABEL = 'Parakeet TDT 0.6B v2 · MLX GPU'
RATE = 16000
LEAD_SILENCE_S = 0.25   # Parakeet can drop a first word that starts at sample 0
MAX_PIECE_S = 60.0      # longer audio is split at pauses to bound GPU memory


def is_supported_platform() -> bool:
    return sys.platform == 'darwin' and platform.machine() == 'arm64'


def is_installed() -> bool:
    try:
        import parakeet_mlx  # noqa: F401
        return True
    except Exception:
        return False


class ParakeetError(Exception):
    pass


# ── Result shaping (pure, unit-tested) ───────────────────────────────────────
def sentences_to_segments(sentences, lead_s: float, offset_s: float, duration_s: float) -> list:
    """parakeet-mlx sentences (text/start/end) -> Santa segments on the clip's
    own timeline: the added lead silence is subtracted, then the piece offset
    added, and times are kept inside the clip."""
    segments = []
    for sentence in sentences:
        text = (getattr(sentence, 'text', '') or '').strip()
        if not text:
            continue
        start = max(0.0, float(sentence.start) - lead_s) + offset_s
        end = max(start, float(sentence.end) - lead_s + offset_s)
        segments.append({'start': round(min(start, duration_s), 2),
                         'end': round(min(end, duration_s), 2), 'text': ' ' + text})
    return segments


# ── Engine ───────────────────────────────────────────────────────────────────
class ParakeetEngine:
    """Loaded in the background on first need; one decode at a time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._thread = None
        self.status = {'state': 'off', 'message': 'Parakeet (English) is off.'}

    def available(self) -> bool:
        return is_supported_platform() and is_installed()

    def ready(self) -> bool:
        return self._model is not None

    def get_status(self) -> dict:
        return dict(self.status)

    def ensure_loading(self) -> None:
        if not self.available():
            self.status = {'state': 'unavailable',
                           'message': 'Parakeet needs Apple Silicon and parakeet-mlx (run the installer).'}
            return
        if self._model is not None or (self._thread and self._thread.is_alive()):
            return
        self.status = {'state': 'loading', 'message': 'Preparing Parakeet (English)…'}
        self._thread = threading.Thread(target=self._load, daemon=True, name='santa-parakeet-loader')
        self._thread.start()

    def _load(self) -> None:
        try:
            from huggingface_hub import snapshot_download
            try:
                path = snapshot_download(REPO, local_files_only=True)
            except Exception:
                self.status = {'state': 'downloading',
                               'message': 'Downloading Parakeet (English) model (once)…'}
                path = snapshot_download(REPO)
            from parakeet_mlx import from_pretrained
            started = time.time()
            model = from_pretrained(path)
            load_seconds = round(time.time() - started, 2)
            self.status = {'state': 'loading', 'message': 'Warming up Parakeet…'}
            warmup_seconds = self._warmup(model)
            self._model = model
            self.status = {'state': 'ready', 'message': 'Parakeet (English) ready.',
                           'load_seconds': load_seconds, 'warmup_seconds': warmup_seconds}
        except Exception as exc:
            logger.warning('Parakeet unavailable: %s: %s', type(exc).__name__, exc)
            self.status = {'state': 'error',
                           'message': f'Parakeet failed to load ({type(exc).__name__}); using Whisper.'}

    def _warmup(self, model):
        """First decode compiles the GPU kernels; do it before the user's first clip."""
        try:
            started = time.time()
            self._decode(model, np.zeros(RATE, dtype=np.float32))
            return round(time.time() - started, 2)
        except Exception as exc:
            logger.info('Parakeet warm-up skipped: %s', type(exc).__name__)
            return None

    @staticmethod
    def _decode(model, samples: np.ndarray):
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel
        audio = mx.array(np.asarray(samples, dtype=np.float32)).astype(mx.bfloat16)
        mel = get_logmel(audio, model.preprocessor_config)
        return model.generate(mel)[0]

    def transcribe(self, samples, cancel_event=None) -> dict:
        """Same result shape as models.run_transcription. Raises ParakeetError
        when it can't (the caller then uses Whisper)."""
        if self._model is None:
            raise ParakeetError('not loaded')
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        duration = len(samples) / RATE
        if duration <= MAX_PIECE_S:
            pieces = [(0, len(samples))]
        else:
            from .accel_cpp import plan_chunks
            pieces = plan_chunks(samples, max_seconds=MAX_PIECE_S) or [(0, len(samples))]
        lead = np.zeros(int(LEAD_SILENCE_S * RATE), dtype=np.float32)
        segments, elapsed = [], 0.0
        for start, end in pieces:
            if cancel_event is not None and cancel_event.is_set():
                from .models import TranscriptionCancelled
                raise TranscriptionCancelled()
            with self._lock:
                began = time.time()
                try:
                    result = self._decode(self._model, np.concatenate([lead, samples[start:end]]))
                except Exception as exc:
                    raise ParakeetError(f'{type(exc).__name__}: {exc}') from exc
                elapsed += time.time() - began
            segments += sentences_to_segments(result.sentences, LEAD_SILENCE_S, start / RATE, duration)
        if any('\ufffd' in seg['text'] for seg in segments):
            raise ParakeetError('broken character in output')
        return {'segments': segments, 'detected_language': 'en', 'language_probability': None,
                'transcribe_seconds': round(elapsed, 2), 'engine': ENGINE_LABEL}
