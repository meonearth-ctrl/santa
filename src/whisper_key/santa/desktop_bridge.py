# santa/desktop_bridge.py
# Lets the original Whisper Local desktop dictation (hold Fn+Ctrl, speak, text is
# pasted at the cursor of ANY app) use Santa as its speech engine. The hotkey,
# recording, paste-at-cursor and menu-bar parts stay in whisper_key; only the
# "audio -> text" step is replaced by a call to the local Santa server, so:
#   * one model in memory for both the Santa window and hotkey dictation,
#   * the language chosen in the Santa window (incl. Hinglish) applies to both,
#   * the Metal fast path and Unicode-safe post-processing are shared.
# Audio goes over as raw PCM in a single request that returns the finished text
# (no WAV file, no decoder, no polling), and silent taps never leave the Mac's
# recorder. Long dictations are sent in pieces while they are being spoken
# (santa/live.py); the final request then carries only the tail.
# Selected with `whisper.backend: santa` in ~/.whisperkey/user_settings.yaml
# (santa-dictation sets this for you).

import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

import numpy as np

from .audio_input import is_silent_clip, samples_to_pcm16

logger = logging.getLogger(__name__)

BASE_URL = os.environ.get('SANTA_URL', 'http://127.0.0.1:8765')
LAST_RESULT = None      # last successful result, shown by the floating pill
PASTE_BLOCKED = False   # set when macOS refused the paste (no Accessibility permission)
_HEADERS = {'X-Santa': '1'}
DICTATE_WAIT_SECONDS = 120   # the server answers within this; longer jobs are polled


# ── Tiny HTTP client ─────────────────────────────────────────────────────────
def _request(method: str, path: str, body: bytes = None, headers: dict = None, timeout: float = 10):
    req = urllib.request.Request(BASE_URL + path, data=body, method=method,
                                 headers={**_HEADERS, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def server_running() -> bool:
    try:
        return _request('GET', '/api/status', timeout=1.5).get('app') == 'Santa'
    except Exception:
        return False


def ensure_server(wait_seconds: float = 30.0) -> bool:
    """Start the Santa server in the background if it isn't running yet."""
    if server_running():
        return True
    from .settings import santa_home
    log_dir = os.path.join(santa_home(), 'logs')
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'server-from-dictation.log'), 'ab') as log:
        subprocess.Popen([sys.executable, '-m', 'whisper_key.santa.cli', '--no-browser'],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if server_running():
            return True
        time.sleep(0.3)
    return False


def _format_timings(timings: Optional[dict]) -> str:
    """'[transcribe 0.84s · polish 0.31s]' for the console (no transcript text)."""
    if not timings:
        return ''
    parts = [f'{name} {seconds:.2f}s' for name, seconds in timings.items()
             if name != 'total' and seconds >= 0.005]
    return '[' + ' · '.join(parts) + ']' if parts else ''


# ── Live dictation (santa/live.py): pieces sent while the user is talking ─────
class LiveTail(np.ndarray):
    """The audio recorded after the last live piece. It carries its session id
    so the final request finishes exactly that dictation and no other."""
    santa_session = None


def as_live_tail(samples: np.ndarray, session_id: str) -> 'LiveTail':
    tail = np.asarray(samples, dtype=np.float32).reshape(-1).view(LiveTail)
    tail.santa_session = session_id
    return tail


def send_live_piece(session_id: str, index: int, samples: np.ndarray) -> None:
    """Raises on any failure; the caller then keeps the audio for the end."""
    _request('POST', f'/api/dictate/piece?session={session_id}&index={index}',
             body=samples_to_pcm16(samples), headers={'Content-Type': 'application/octet-stream'},
             timeout=10)


def warm_up() -> None:
    """A dictation just started: let the server load the grammar model while
    the user speaks. Fire-and-forget; never delays the recording."""
    def send():
        try:
            _request('POST', '/api/dictate/warm', body=b'', timeout=3)
        except Exception:
            pass
    threading.Thread(target=send, daemon=True, name='santa-warm').start()


def cancel_live_session(session_id: str) -> None:
    try:
        _request('POST', f'/api/dictate/cancel?session={session_id}', body=b'', timeout=3)
    except Exception:
        pass                         # the server forgets abandoned sessions on its own


# ── Engine adapter (mirrors WhisperEngine's public surface) ──────────────────
class SantaHttpEngine:
    def __init__(self, model_key: str = 'santa', device: str = 'cpu', compute_type: str = 'int8',
                 language: str = None, beam_size: int = 5, initial_prompt: str = '',
                 hotwords: list = None, task: str = 'transcribe', vad_manager=None,
                 model_registry=None, log_transcriptions: bool = False, timeout: float = 600.0):
        # These attributes exist because state_manager/tray read and write them.
        # Santa decides language/prompt from its own settings (the Santa window).
        self.model_key = 'santa'
        self.device, self.compute_type, self.beam_size = device, compute_type, beam_size
        self.language, self.initial_prompt, self.hotwords, self.task = language, initial_prompt, hotwords, task
        self.timeout = timeout
        print('🎅 Using Santa as the speech engine (language is set in the Santa window).')
        if not ensure_server():
            print('   ⚠ Santa server did not start yet; dictation will retry on first use.')

    def is_loading(self) -> bool:
        return False

    def change_model(self, new_model_key: str, progress_callback=None) -> bool:
        if progress_callback:
            progress_callback('Choose the model in the Santa window (Settings).')
        return False

    def transcribe_audio(self, audio_data: Optional[np.ndarray]) -> Optional[str]:
        session = getattr(audio_data, 'santa_session', None)
        query = f'wait={DICTATE_WAIT_SECONDS}' + (f'&session={session}' if session else '')
        if session is None:
            if audio_data is None or len(audio_data) == 0:
                return None
            if is_silent_clip(audio_data):
                print('   · Nothing was said (silent clip skipped).')
                return None
        if not ensure_server(wait_seconds=20):
            print('   ✗ Santa server is not running.')
            return None
        try:
            # One request: raw PCM in, finished result out. The server uses the
            # language chosen in the Santa window, so no settings round trip.
            started = time.time()
            job = _request('POST', f'/api/dictate?{query}',
                           body=samples_to_pcm16(np.asarray(audio_data)),
                           headers={'Content-Type': 'application/octet-stream'},
                           timeout=DICTATE_WAIT_SECONDS + 15)
            # Only a very long recording outlives the wait: keep checking.
            while job['state'] not in ('done', 'error', 'cancelled'):
                if time.time() - started > self.timeout:
                    _request('POST', f"/api/jobs/{job['id']}/cancel", body=b'')
                    print('   ✗ Santa timed out.')
                    return None
                time.sleep(0.25)
                job = _request('GET', f"/api/jobs/{job['id']}")
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read().decode('utf-8'))['error']['message']
            except Exception:
                message = str(exc)
            print(f'   ✗ Santa: {message}')
            return None
        except Exception as exc:
            print(f'   ✗ Santa request failed: {type(exc).__name__}: {exc}')
            return None
        if job['state'] != 'done':
            if job.get('error'):
                print(f"   ✗ Santa: {job['error']['message']}")
            return None
        result = job['result']
        global LAST_RESULT
        LAST_RESULT = result
        print(f"   ✓ Santa: {result['audio_seconds']:.1f}s → {len(result['text'])} chars in "
              f"{time.time() - started:.2f}s ({result.get('engine')}, {result['language_mode']}) "
              f"{_format_timings(result.get('timings'))}")
        note = (result.get('polish') or {}).get('note')
        if note:
            print(f'   ⚠ {note}')
        return result['text'] or None
