# santa/service.py
# The reusable transcription service. Accepts audio (a file or bytes) + options,
# runs it through FIFO job queues and returns structured results. Two lanes:
#   interactive  dictation, recordings, small uploads — max 3 pending
#   batch        watch-folder files and big uploads (long interview videos)
# Each lane has one worker. The GPU path works in <= 28 s pieces and takes a
# lock per piece, so a dictation clip waits at most one piece behind a batch job.
# Optional steps after recognition: Wispr-Flow-style clean-up / grammar
# correction (santa/polish.py), speaker separation (files only) and an
# explicit, labelled translation to English/Arabic. It has no knowledge of HTTP,
# browsers, hotkeys or the clipboard, so the Mac window, the iPhone page and the
# floating assistant all call the same code.
# Hotkey dictation uses submit_samples(): 16 kHz samples already in memory, no
# temp file or decoder, and the caller blocks on wait() instead of polling.
# Long dictations are transcribed while the user is still talking: the recorder
# sends finished pieces (cut at pauses) to a live session, and on key release
# only the tail is left to recognize before the pieces are joined.

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import os
import re

from . import audio_input, textproc, accel_cpp, accel_parakeet, export, links, polish, speakers, translate
from .history import HistoryStore
from .languages import (LANGUAGE_MODES, WHISPER_LANGUAGE_NAMES, resolve_decode_params,
                        UnknownLanguageMode, language_name)
from .models import ModelManager, ModelUnavailable, TranscriptionCancelled, run_transcription
from .romanize import contains_devanagari, romanize_hinglish
from .settings import SettingsStore, upload_limit_bytes, duration_limit_seconds

logger = logging.getLogger(__name__)

MAX_PENDING_JOBS = 3          # interactive lane: queued + running; more is refused (HTTP 429)
MAX_BATCH_JOBS = 50           # batch lane
BATCH_BYTES = 25_000_000      # uploads bigger than this go to the batch lane
FILE_SOURCES = ('upload', 'watch', 'path', 'link')   # exported when export is on; may be diarized
JOB_TTL_SECONDS = 15 * 60     # finished jobs are forgotten after this
MAX_LIVE_SESSIONS = 4         # dictations being transcribed while they are recorded
LIVE_TTL_SECONDS = 60 * 60    # abandoned live sessions (app crashed mid-recording)
_SESSION_ID = re.compile(r'^[0-9a-f]{8,32}$')


class QueueFull(Exception):
    code = 'busy'
    message = 'Santa is already busy with other transcriptions. Try again in a moment.'


@dataclass
class Job:
    id: str
    language_mode: str
    source: str                      # 'recording' | 'upload' | 'watch' | 'path' | 'link' | 'api'
    audio_path: Optional[str]        # file to decode (None for a link or in-memory samples)
    ext: str
    options: dict = field(default_factory=dict)   # per-job overrides: output_language, diarize, num_speakers
    url: Optional[str] = None        # link jobs: downloaded by the worker
    source_name: str = ''            # original file name (for exports)
    delete_after: bool = True        # temp files are deleted; watch-folder videos are not
    lane: str = 'interactive'
    created: float = field(default_factory=time.time)
    state: str = 'queued'            # queued | decoding | waiting_model | transcribing | done | error | cancelled
    progress: Optional[float] = None
    result: Optional[dict] = None
    error: Optional[dict] = None
    finished: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)   # set by _finish
    samples: Optional[np.ndarray] = None   # dictation: 16 kHz float32, dropped once decoded
    session_id: Optional[str] = None       # live dictation whose pieces come before these samples
    voiceprints: dict = field(default_factory=dict)   # 'Speaker N' -> (vector, seconds); never sent out

    def public(self) -> dict:
        return {'id': self.id, 'state': self.state, 'progress': self.progress,
                'language_mode': self.language_mode, 'source': self.source,
                'source_name': self.source_name, 'lane': self.lane,
                'result': self.result, 'error': self.error, 'created': self.created}


class LiveSessionError(Exception):
    code = 'bad_session'

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


@dataclass
class LivePart:
    samples: np.ndarray              # kept until the session ends, to redo a failed piece
    raw: Optional[dict] = None       # recognition result; None while pending or failed
    error: Optional[str] = None


@dataclass
class LiveSession:
    """One dictation recognized piece by piece while it is being recorded.
    Pieces run in order on the session's own thread; the language (and, for
    auto-detect, the language found in the first piece) is fixed for all."""
    id: str
    language_mode: str
    job: Job                         # carries cancel_event/state for the shared helpers
    params: object = None
    parts: list = field(default_factory=list)
    pending: queue.Queue = field(default_factory=queue.Queue)
    thread: Optional[threading.Thread] = None
    created: float = field(default_factory=time.time)


class TranscriptionService:
    def __init__(self, settings: SettingsStore = None, model_manager: ModelManager = None,
                 history: HistoryStore = None, transcribe_fn=None, accelerator=None,
                 polisher: polish.OllamaPolisher = None, english_engine=None):
        self.settings = settings or SettingsStore()
        s = self.settings.get()
        self.models = model_manager or ModelManager(s['compute_type'], s['cpu_threads'])
        # Optional Metal fast path for short clips (None in tests / other platforms).
        self.accel = accelerator
        # Optional Parakeet engine for English dictation (None in tests / elsewhere).
        self.parakeet = english_engine
        self.history = history or HistoryStore(self.settings.home)
        self._transcribe_fn = transcribe_fn or run_transcription   # injectable for tests
        self.speakers = speakers.SpeakerEngine(self.settings.home)   # models download on first use
        self.voices = speakers.VoiceBook(self.settings.home)
        self.translator = translate.Translator(self.settings.home)
        self.polisher = polisher or polish.OllamaPolisher()    # local Ollama, used only at level "grammar"
        self._jobs = {}
        self._jobs_lock = threading.Lock()
        self._queues = {'interactive': queue.Queue(), 'batch': queue.Queue()}
        self._live = {}                 # session id -> LiveSession (guarded by _jobs_lock)
        for lane, q in self._queues.items():
            threading.Thread(target=self._work, args=(q,), daemon=True, name=f'santa-{lane}').start()

    # ── Public API ───────────────────────────────────────────────────────
    def preload(self) -> None:
        s = self.settings.get()
        self.models.ensure_loading(s['model'], s['compute_type'], s['cpu_threads'])
        if self._accel_wanted(s):
            self.accel.ensure_loading()
        if self.parakeet is not None and s['english_engine'] == 'parakeet':
            self.parakeet.ensure_loading()
        self.warm_polish()

    def warm_polish(self) -> bool:
        """Load the grammar model now (a dictation is starting), so the edit
        after it doesn't wait for Ollama to load. No-op unless level is grammar."""
        s = self.settings.get()
        warm = getattr(self.polisher, 'warm', None)
        if s['polish'] != 'grammar' or warm is None:
            return False
        return warm(s['polish_model'])

    def _accel_wanted(self, s: dict) -> bool:
        return (self.accel is not None and s['engine'] == 'auto'
                and s['model'] == accel_cpp.SERVES_MODEL and self.accel.available())

    def status(self) -> dict:
        with self._jobs_lock:
            active = [j.id for j in self._jobs.values() if j.state not in ('done', 'error', 'cancelled')]
        s = self.settings.get()
        accel = self.accel.get_status() if self._accel_wanted(s) else None
        parakeet = self.parakeet.get_status() if (self.parakeet is not None
                                                  and s['english_engine'] == 'parakeet') else None
        return {'model': self.models.get_status(), 'accelerator': accel, 'active_jobs': active,
                'polish': self.polish_status(s), 'english_engine': parakeet}

    def polish_status(self, s: dict = None) -> dict:
        """Clean-up level plus whether the local grammar model is ready to use."""
        s = s or self.settings.get()
        status = {'level': s['polish'], 'model': s['polish_model']}
        if s['polish'] == 'grammar':
            status['ollama'] = self.polisher.status(s['polish_model'])
        return status

    def submit(self, audio_bytes: bytes, filename: str, language_mode: str,
               source: str = 'upload') -> Job:
        """Bytes in memory (recordings, API). Validates, stores a private temp file, enqueues."""
        s = self.settings.get()
        ext = audio_input.check_upload(filename, len(audio_bytes or b''), upload_limit_bytes(s))
        self._check_language(language_mode)
        path = audio_input.write_temp(audio_bytes, ext)
        try:
            return self.submit_file(path, filename, language_mode, source=source, delete_after=True)
        except Exception:
            audio_input.remove_temp(path)
            raise

    def submit_file(self, path: str, filename: str, language_mode: str, source: str = 'upload',
                    delete_after: bool = True, options: dict = None) -> Job:
        """A file already on disk (streamed upload, watch folder, pasted path). Enqueues it."""
        self._check_language(language_mode)
        ext = os.path.splitext(filename or path)[1].lower() or '.wav'
        if ext not in audio_input.SUPPORTED_EXTENSIONS:
            audio_input.check_upload(filename, 1, 1)          # raises the friendly error
        size = os.path.getsize(path)
        lane = 'batch' if source == 'watch' or size > BATCH_BYTES else 'interactive'
        self._forget_old_jobs()
        with self._jobs_lock:
            active = sum(1 for j in self._jobs.values()
                         if j.lane == lane and j.state not in ('done', 'error', 'cancelled'))
            if active >= (MAX_PENDING_JOBS if lane == 'interactive' else MAX_BATCH_JOBS):
                raise QueueFull()
            job = Job(id=uuid.uuid4().hex[:16], language_mode=language_mode, source=source,
                      audio_path=path, ext=ext, source_name=os.path.basename(filename or path),
                      delete_after=delete_after, lane=lane, options=clean_options(options))
            self._jobs[job.id] = job
        self._queues[lane].put(job.id)
        return job

    def submit_samples(self, samples, language_mode: str, source: str = 'recording',
                       session_id: str = None) -> Job:
        """Hotkey dictation: 16 kHz mono samples already in memory. Skips the
        temp file and the decoder; always the interactive lane. With session_id
        these samples are the tail of a live dictation (they may be empty)."""
        if session_id is not None:
            with self._jobs_lock:
                session = self._live.get(session_id)
            if session is None:
                raise LiveSessionError('That dictation is no longer available; please dictate again.')
            language_mode = session.language_mode          # the language it started with
        self._check_language(language_mode)
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(samples) == 0 and session_id is None:
            raise audio_input.EmptyAudio('The recording is empty.')
        self._forget_old_jobs()
        with self._jobs_lock:
            active = sum(1 for j in self._jobs.values()
                         if j.lane == 'interactive' and j.state not in ('done', 'error', 'cancelled'))
            if active >= MAX_PENDING_JOBS:
                raise QueueFull()
            job = Job(id=uuid.uuid4().hex[:16], language_mode=language_mode, source=source,
                      audio_path=None, ext='.pcm', source_name='dictation', samples=samples,
                      session_id=session_id)
            self._jobs[job.id] = job
        self._queues['interactive'].put(job.id)
        return job

    # ── Live dictation: pieces recognized while the user is still talking ──
    def add_live_piece(self, session_id: str, index: int, samples, language_mode: str) -> int:
        """Queue piece `index` (0, 1, 2…) of a live dictation; the first piece
        opens the session. Returns how many pieces the session has."""
        if not _SESSION_ID.match(session_id or ''):
            raise LiveSessionError('Invalid dictation session.')
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        self._forget_old_live_sessions()
        with self._jobs_lock:
            session = self._live.get(session_id)
            if session is None:
                if index != 0:
                    raise LiveSessionError('That dictation is no longer available; please dictate again.')
                self._check_language(language_mode)
                if len(self._live) >= MAX_LIVE_SESSIONS:
                    raise QueueFull()
                session = LiveSession(id=session_id, language_mode=language_mode,
                                      job=Job(id=session_id, language_mode=language_mode,
                                              source='recording', audio_path=None, ext='.pcm'))
                session.thread = threading.Thread(target=self._live_worker, args=(session,),
                                                  daemon=True, name=f'santa-live-{session_id[:6]}')
                self._live[session_id] = session
                session.thread.start()
            if index != len(session.parts):
                if index < len(session.parts):
                    return len(session.parts)            # a retried send: already have it
                raise LiveSessionError('A piece of this dictation went missing; please dictate again.')
            part = LivePart(samples=samples)
            session.parts.append(part)
        session.pending.put(part)
        return len(session.parts)

    def cancel_live(self, session_id: str) -> bool:
        session = self._take_live_session(session_id)
        if session is None:
            return False
        session.job.cancel_event.set()
        session.pending.put(None)
        return True

    def _take_live_session(self, session_id: str) -> Optional[LiveSession]:
        with self._jobs_lock:
            return self._live.pop(session_id, None)

    def _forget_old_live_sessions(self) -> None:
        cutoff = time.time() - LIVE_TTL_SECONDS
        with self._jobs_lock:
            stale = [sid for sid, sess in self._live.items() if sess.created < cutoff]
        for sid in stale:
            self.cancel_live(sid)

    def _live_worker(self, session: LiveSession) -> None:
        """Recognize pieces in order as they arrive. A failed piece keeps its
        audio and is retried once when the dictation finishes."""
        while True:
            part = session.pending.get()
            if part is None or session.job.cancel_event.is_set():
                return
            try:
                self._recognize_live_part(session, part)
            except TranscriptionCancelled:
                return

    def _recognize_live_part(self, session: LiveSession, part: LivePart) -> None:
        s = self.settings.get()
        if session.params is None:
            session.params = resolve_decode_params(session.language_mode, s['hinglish_strategy'],
                                                   s['user_prompt'])
        try:
            part.raw = self._recognize(session.job, part.samples, session.params, s)
            part.error = None
        except TranscriptionCancelled:
            raise
        except Exception as exc:
            logger.warning('live session %s: piece failed (%s)', session.id, type(exc).__name__)
            part.error = type(exc).__name__
            return
        # Auto-detect: the first piece decides the language for the rest, so a
        # long dictation can't flip language halfway.
        if session.params.language is None and part.raw.get('detected_language'):
            session.params = replace(session.params, language=part.raw['detected_language'])

    @staticmethod
    def _live_tail(samples, max_duration_s: float):
        """The audio recorded after the last piece. It may be empty or silent
        (the user stopped right at a pause): then there is simply no tail."""
        if samples is None or len(samples) == 0:
            return None
        try:
            return audio_input.check_samples(samples, max_duration_s)
        except audio_input.EmptyAudio:
            return None

    def _finish_live(self, job: Job, session: LiveSession, tail, s: dict):
        """Wait for the pieces still running, recognize the tail with the
        session's language, and join everything into one raw result."""
        session.pending.put(None)
        job.state, job.progress = 'transcribing', None
        session.job.cancel_event = job.cancel_event          # cancelling the job stops the pieces
        while session.thread.is_alive():
            session.thread.join(0.05)
            if job.cancel_event.is_set():
                raise TranscriptionCancelled()
        for part in session.parts:                        # redo a failed piece once
            if part.raw is None:
                self._recognize_live_part(session, part)
                if part.raw is None:
                    raise RuntimeError(f'live piece failed twice ({part.error})')
        params = session.params or resolve_decode_params(session.language_mode, s['hinglish_strategy'],
                                                         s['user_prompt'])
        pieces = [(part.raw, len(part.samples) / 16000.0) for part in session.parts]
        if tail is not None:
            pieces.append((self._recognize(job, tail.samples, params, s), tail.duration_s))
        if job.cancel_event.is_set():
            raise TranscriptionCancelled()
        return merge_live_pieces(pieces, len(session.parts)), sum(sec for _, sec in pieces)

    @staticmethod
    def wait(job: Job, timeout: float = None) -> bool:
        """Block until the job is done, failed or cancelled. False on timeout."""
        return job.done_event.wait(timeout)

    def submit_source(self, source: str, language_mode: str, options: dict = None) -> Job:
        """A pasted local file path (read in place, never moved) or a web link
        (downloaded by the worker into a private temp file)."""
        self._check_language(language_mode)
        if links.classify(source) == 'path':
            path = links.resolve_path(source)
            return self.submit_file(path, os.path.basename(path), language_mode, source='path',
                                    delete_after=False, options=options)
        url = source.strip()
        links.check_public_url(url)
        self._forget_old_jobs()
        with self._jobs_lock:
            active = sum(1 for j in self._jobs.values()
                         if j.lane == 'batch' and j.state not in ('done', 'error', 'cancelled'))
            if active >= MAX_BATCH_JOBS:
                raise QueueFull()
            job = Job(id=uuid.uuid4().hex[:16], language_mode=language_mode, source='link',
                      audio_path=None, ext='', source_name=url[:200], delete_after=True,
                      lane='batch', options=clean_options(options), url=url)
            self._jobs[job.id] = job
        self._queues['batch'].put(job.id)
        return job

    @staticmethod
    def _check_language(language_mode: str) -> None:
        if language_mode not in LANGUAGE_MODES:
            raise UnknownLanguageMode(f"Unknown language '{language_mode}'.")

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if not job or job.state in ('done', 'error', 'cancelled'):
            return False
        job.cancel_event.set()
        if job.state == 'queued':
            self._finish(job, 'cancelled')
        return True

    def transcribe_sync(self, audio_bytes: bytes, filename: str, language_mode: str,
                        timeout: float = None) -> dict:
        """Convenience for scripts/benchmarks: submit and wait."""
        job = self.submit(audio_bytes, filename, language_mode, source='api')
        deadline = None if timeout is None else time.time() + timeout
        if not self.wait(job, None if deadline is None else max(0.0, deadline - time.time())):
            self.cancel(job.id)
            raise TimeoutError('transcription timed out')
        return job.public()

    # ── Worker ───────────────────────────────────────────────────────────
    def _work(self, jobs_queue) -> None:
        while True:
            job_id = jobs_queue.get()
            job = self.get_job(job_id)
            if job is None or job.state == 'cancelled':
                continue
            try:
                self._run(job)
            except TranscriptionCancelled:
                self._finish(job, 'cancelled')
            except (audio_input.AudioInputError, ModelUnavailable) as exc:
                self._finish(job, 'error', error={'code': exc.code, 'message': exc.message})
            except MemoryError:
                self._finish(job, 'error', error={'code': 'out_of_memory', 'message':
                             'Ran out of memory. Close other apps or use a smaller model.'})
            except Exception as exc:
                logger.exception('Unexpected transcription failure')
                self._finish(job, 'error', error={'code': 'internal', 'message':
                             f'Unexpected error: {type(exc).__name__}. See the Santa log.'})
            finally:
                self._release_audio(job)
                if job.state == 'error' and job.source == 'watch':
                    self._export_error(job)

    def _run(self, job: Job) -> None:
        s = self.settings.get()
        if job.url:
            job.state, job.progress = 'downloading', None

            def download_progress(p):
                job.progress = p
            job.audio_path, job.source_name = links.download_link(
                job.url, upload_limit_bytes(s), job.cancel_event, download_progress)
            job.progress = None
        started = time.time()
        timings = {'queued': round(started - job.created, 3)}
        job.state = 'decoding'
        session = self._take_live_session(job.session_id) if job.session_id else None
        if session is not None:
            decoded = self._live_tail(job.samples, duration_limit_seconds(s))
            job.samples = None
        elif job.samples is not None:
            decoded = audio_input.check_samples(job.samples, duration_limit_seconds(s))
            job.samples = None
        else:
            decoded = audio_input.decode_path(job.audio_path, duration_limit_seconds(s))
        self._release_audio(job)   # decoded samples are in memory; drop the temp file now
        timings['decode'] = round(time.time() - started, 3)
        if job.cancel_event.is_set():
            raise TranscriptionCancelled()

        params = resolve_decode_params(job.language_mode, s['hinglish_strategy'], s['user_prompt'])

        def progress(p):
            job.progress = p

        opts = resolve_options(job, s)
        timestamps = self._wants_export(job, s) or opts['diarize']
        if session is not None:
            raw, duration_s = self._finish_live(job, session, decoded, s)
            timings['live_pieces'] = len(session.parts)
        else:
            raw = self._recognize(job, decoded.samples, params, s, timestamps=timestamps,
                                  on_progress=progress)
            duration_s = decoded.duration_s
        timings['transcribe'] = round(time.time() - started - timings['decode'], 3)
        model_key = s['model']
        result = self._build_result(job, raw, duration_s, model_key, params, s)
        if self._wants_polish(job, s, opts) and result['text']:
            polish_started = time.time()
            self._polish(job, result, s)
            timings['polish'] = round(time.time() - polish_started, 3)
        if opts['diarize'] and result['segments']:
            self._add_speakers(job, result, decoded.samples, opts, s)
        if opts['output_language'] != 'same' and result['text']:
            self._translate(job, result, opts['output_language'])
        if self._wants_export(job, s) and result['segments']:
            try:
                result['exported'] = export.write_transcript(s['export_dir'], job.source_name, result)
            except OSError as exc:
                result['export_error'] = f'Could not save transcript files: {exc}'
                logger.warning('job %s: export failed: %s', job.id, exc)
        if s['history_enabled'] and result['text']:
            self.history.add(result['text'], job.language_mode, result['detected_language'],
                             model_key, duration_s, raw_text=result['raw_text'])
        timings['total'] = round(time.time() - started, 3)
        result['timings'] = timings
        # Log sizes and timings only — never transcript content.
        logger.info('job %s: %.1fs audio -> %d chars in %.2fs (%s, %s) stages %s', job.id,
                    duration_s, len(result['text']), raw['transcribe_seconds'],
                    model_key, job.language_mode, timings)
        self._finish(job, 'done', result=result)

    # ── Optional steps after recognition ─────────────────────────────────
    @staticmethod
    def _wants_polish(job: Job, s: dict, opts: dict) -> bool:
        """Dictation is always polished (unless the level is off). Files only when
        asked to; watch-folder transcripts feed Hiring Right word for word, and
        speaker-separated transcripts are rebuilt from the timed segments."""
        if s['polish'] not in ('clean', 'grammar') or job.source == 'watch' or opts['diarize']:
            return False
        return job.source not in FILE_SOURCES or s['polish_files']

    def _polish(self, job: Job, result: dict, s: dict) -> None:
        """Remove fillers and fix grammar on the native-script text, then redo the
        Hinglish romanization from the polished wording. Raw text is untouched."""
        job.state, job.progress = 'polishing', None
        spoken = 'hinglish' if job.language_mode == 'hinglish' else \
            (result['whisper_language'] or result['detected_language'])
        outcome = polish.polish_text(
            result['native_text'], s['polish'], spoken,
            language_name=language_name(job.language_mode, result['detected_language']),
            model=s['polish_model'], vocabulary=s['user_prompt'], polisher=self.polisher,
            cancel_event=job.cancel_event)
        if job.cancel_event.is_set():
            raise TranscriptionCancelled()
        result['native_text'] = outcome.text
        result['text'], result['romanized_text'] = _output_text(outcome.text, job, s)
        result['rtl'] = textproc.is_rtl_dominant(result['text'])
        result['polish'] = outcome.public()

    def _add_speakers(self, job: Job, result: dict, samples, opts: dict, s: dict) -> None:
        """Label who spoke each segment. A failure here never loses the
        transcript: it is reported next to it instead."""
        if not self.speakers.available():
            result['speaker_error'] = 'Speaker separation is not installed (run the Santa installer again).'
            return
        job.state, job.progress = 'speakers', None
        try:
            started = time.time()
            turns = self.speakers.diarize(samples, num_speakers=opts['num_speakers'],
                                          cancel_event=job.cancel_event)
            vectors = self.speakers.speaker_embeddings(samples, turns) if turns else {}
            names = self.voices.match(vectors) if vectors and self.voices.list() else {}
            assigned = speakers.assign_speakers(result['segments'], turns)
            labelled, speaker_list = speakers.label_speakers(assigned, names)
        except speakers.DiarizationCancelled:
            raise TranscriptionCancelled()
        except Exception as exc:
            logger.warning('job %s: speaker separation failed: %s', job.id, type(exc).__name__)
            result['speaker_error'] = f'Speaker separation failed ({type(exc).__name__}); the transcript is unchanged.'
            return
        if job.cancel_event.is_set():
            raise TranscriptionCancelled()
        labels = speakers.speaker_labels(assigned)
        talk = {sp['id']: sp['seconds'] for sp in speaker_list}
        # Keep voiceprints (not audio) briefly so the user can say "this is me".
        job.voiceprints = {labels[raw]: (vec, min(talk.get(labels[raw], 0.0), 30.0))
                           for raw, vec in vectors.items() if raw in labels}
        result['segments'] = labelled
        result['speakers'] = speaker_list
        result['speaker_seconds'] = round(time.time() - started, 2)
        dialogue = speakers.format_dialogue(labelled)
        result['native_text'] = textproc.light_cleanup(dialogue) if s['polish'] != 'off' else dialogue
        result['text'] = self._finish_text(dialogue, job, s)
        result['diarized'] = True

    def _translate(self, job: Job, result: dict, target: str) -> None:
        """Explicit translation chosen by the user; the original stays in
        result['original_text'] and the result says it was translated."""
        source = 'hi' if job.language_mode == 'hinglish' else (result.get('detected_language')
                                                              or result.get('whisper_language'))
        if source == target:
            return
        job.state, job.progress = 'translating', None
        original = result['text']
        native = result.get('native_text') or original      # translate the mixed script, not the romanized form
        try:
            if result.get('diarized'):
                translated = '\n\n'.join(self._translate_turn(p, source, target, job)
                                          for p in native.split('\n\n'))
            else:
                translated = self.translator.translate(native, source, target, job.cancel_event)
        except translate.TranslationError as exc:
            result['translation_error'] = exc.message
            return
        result['original_text'] = original
        result['text'] = translated
        result['translation'] = {'from': source, 'to': target,
                                 'from_name': translate.LANGUAGE_NAMES.get(source, source),
                                 'to_name': translate.LANGUAGE_NAMES[target],
                                 'engine': 'Argos Translate models (offline, on this Mac)'}
        result['rtl'] = textproc.is_rtl_dominant(translated)

    def _translate_turn(self, paragraph: str, source, target, job) -> str:
        # "Speaker 1: text" -> keep the label, translate only what was said
        match = re.match(r'^([^:\n]{1,45}): (.*)$', paragraph, re.S)
        if not match:
            return self.translator.translate(paragraph, source, target, job.cancel_event)
        return f'{match.group(1)}: ' + self.translator.translate(match.group(2), source, target,
                                                                  job.cancel_event)

    def voices_list(self) -> list:
        return self.voices.list()

    def enroll_voice(self, name: str, samples) -> dict:
        """Remember a voice from a dedicated sample recording (>= 5 s of speech)."""
        seconds = len(samples) / 16000.0
        if seconds < 5:
            raise ValueError('Record at least 5 seconds of the person speaking.')
        vector = self.speakers.embedding(samples)
        return self.voices.enroll(name, vector, seconds)

    def enroll_from_job(self, job_id: str, speaker_id: str, name: str) -> dict:
        """Name a speaker found in a finished transcript ("Speaker 1 is me")."""
        job = self.get_job(job_id)
        if not job or speaker_id not in job.voiceprints:
            raise ValueError('That transcript is no longer available; transcribe it again first.')
        vector, seconds = job.voiceprints[speaker_id]
        entry = self.voices.enroll(name, vector, max(seconds, 1.0))
        if job.result and job.result.get('speakers'):
            for sp in job.result['speakers']:
                if sp['id'] == speaker_id:
                    sp['name'], sp['known'] = entry.get('name', name), True
        return entry

    # ── Recognition (shared by whole jobs and live dictation pieces) ─────
    def _recognize(self, job: Job, samples, params, s: dict, timestamps: bool = False,
                   on_progress=None) -> dict:
        """Audio -> raw result. Fast path: Metal accelerator ready; long audio is
        split at pauses into <= 28 s pieces. Any doubt about its output -> CPU
        engine for the whole clip. English dictation may go to Parakeet first."""
        if self._parakeet_wanted(job, s):
            job.state, job.progress = 'transcribing', None
            try:
                return self.parakeet.transcribe(samples, cancel_event=job.cancel_event)
            except accel_parakeet.ParakeetError as exc:
                logger.info('job %s: Parakeet failed (%s); using Whisper', job.id, exc)
        if self._accel_wanted(s) and self.accel.ready() and not params.multilingual:
            job.state, job.progress = 'transcribing', None
            try:
                return self._gpu_transcribe(samples, params, job, timestamps=timestamps)
            except accel_cpp.AcceleratorError as exc:
                logger.info('job %s: GPU fast path rejected (%s); using CPU engine', job.id, exc)
        job.state = 'waiting_model'
        model = self.models.wait_ready(s['model'], cancel_event=job.cancel_event)
        job.state, job.progress = 'transcribing', 0.0
        raw = self._transcribe_fn(model, samples, params, beam_size=s['beam_size'],
                                  vad_filter=s['vad_filter'], cancel_event=job.cancel_event,
                                  on_progress=on_progress)
        raw.setdefault('engine', 'faster-whisper · CPU')
        return raw

    def _parakeet_wanted(self, job: Job, s: dict) -> bool:
        """Parakeet only for dictation set to English, and only once it is
        loaded. Files and other languages always use Whisper."""
        return (self.parakeet is not None and s['english_engine'] == 'parakeet'
                and job.language_mode == 'en' and job.source == 'recording'
                and self.parakeet.ready())

    def _gpu_transcribe(self, samples, params, job: Job, timestamps: bool = False) -> dict:
        if len(samples) / 16000.0 <= accel_cpp.MAX_CLIP_SECONDS:
            return self.accel.transcribe(samples, params, cancel_event=job.cancel_event, timestamps=timestamps)
        chunks = accel_cpp.plan_chunks(samples)
        if not chunks:
            raise accel_cpp.AcceleratorError('no speech regions found for chunking')
        segments, seconds, detected, redone = [], 0.0, None, 0
        chunk_params = replace(params)
        for n, (start, end) in enumerate(chunks, 1):
            piece = samples[start:end]
            try:
                part = self.accel.transcribe(piece, chunk_params, cancel_event=job.cancel_event,
                                             timestamps=timestamps)
            except accel_cpp.AcceleratorError as exc:
                # Only this piece failed the output checks: redo just this piece
                # on the CPU engine instead of throwing away the whole file.
                logger.info('job %s: piece %d/%d redone on CPU (%s)', job.id, n, len(chunks), exc)
                part = self._cpu_piece(piece, chunk_params, job)
                redone += 1
            if chunk_params.language is None and part.get('detected_language'):
                # Auto-detect: decide the language once, on the first piece, so
                # later pieces can't flip language mid-document.
                chunk_params = replace(chunk_params, language=part['detected_language'])
            detected = detected or part.get('detected_language')
            offset = start / 16000.0
            for seg in part['segments']:                 # piece-relative -> file times
                segments.append({'start': round(seg['start'] + offset, 2),
                                 'end': round(seg['end'] + offset, 2), 'text': seg['text']})
            seconds += part['transcribe_seconds']
            job.progress = n / len(chunks)
        note = f', {redone} redone on CPU' if redone else ''
        return {'segments': segments, 'detected_language': detected, 'language_probability': None,
                'transcribe_seconds': round(seconds, 2),
                'engine': f'whisper.cpp · Metal GPU ({len(chunks)} pieces split at pauses{note})'}

    def _cpu_piece(self, piece, params, job: Job) -> dict:
        s = self.settings.get()
        model = self.models.wait_ready(s['model'], cancel_event=job.cancel_event)
        return self._transcribe_fn(model, piece, params, beam_size=s['beam_size'],
                                   vad_filter=s['vad_filter'], cancel_event=job.cancel_event)

    @staticmethod
    def _wants_export(job: Job, s: dict) -> bool:
        return bool(s['export_enabled'] and s['export_dir'] and job.source in FILE_SOURCES)

    def _export_error(self, job: Job) -> None:
        s = self.settings.get()
        if self._wants_export(job, s) and job.error:
            try:
                export.write_error(s['export_dir'], job.source_name, job.error['message'])
            except OSError:
                pass

    @staticmethod
    def _release_audio(job: Job) -> None:
        if job.audio_path and job.delete_after:
            audio_input.remove_temp(job.audio_path)
        job.audio_path = None

    @staticmethod
    def _finish_text(text: str, job: Job, s: dict) -> str:
        """Cleanup + Hinglish output script, applied to the final wording."""
        text = textproc.light_cleanup(text) if s['polish'] != 'off' else text
        if job.language_mode == 'hinglish' and s['hinglish_output'] == 'roman' and contains_devanagari(text):
            text = romanize_hinglish(text)
        return text

    @staticmethod
    def _build_result(job: Job, raw: dict, duration_s: float, model_key: str, params, s: dict) -> dict:
        raw_text = textproc.join_segments(seg['text'] for seg in raw['segments'])
        native = textproc.light_cleanup(raw_text) if s['polish'] != 'off' else raw_text
        text, romanized = _output_text(native, job, s)
        mode = LANGUAGE_MODES[job.language_mode]
        detected = raw.get('detected_language')
        return {
            'text': text,
            'native_text': native,
            'raw_text': raw_text,
            'romanized_text': romanized,
            'segments': raw['segments'],
            'language_mode': job.language_mode,
            'whisper_language': params.language,
            'detected_language': detected,
            'detected_language_name': WHISPER_LANGUAGE_NAMES.get(detected, detected),
            'language_probability': raw.get('language_probability'),
            'rtl': textproc.is_rtl_dominant(text),
            'script_warning': textproc.script_warning(raw_text, mode.script),
            'empty': not raw_text,
            'audio_seconds': round(duration_s, 2),
            'transcribe_seconds': raw.get('transcribe_seconds'),
            'model': model_key,
            'engine': raw.get('engine'),
            'notes': params.notes,
            'source_name': job.source_name,
        }

    def _finish(self, job: Job, state: str, result: dict = None, error: dict = None) -> None:
        job.state, job.result, job.error = state, result, error
        self._release_audio(job)
        job.progress = 1.0 if state == 'done' else job.progress
        job.finished = time.time()
        job.samples = None
        job.done_event.set()

    def _forget_old_jobs(self) -> None:
        cutoff = time.time() - JOB_TTL_SECONDS
        with self._jobs_lock:
            for jid in [j.id for j in self._jobs.values() if j.finished and j.finished < cutoff]:
                del self._jobs[jid]


def merge_live_pieces(pieces: list, live_count: int) -> dict:
    """[(raw result, seconds)] in recording order -> one raw result with
    segment times shifted onto a single timeline."""
    segments, offset, seconds = [], 0.0, 0.0
    detected, probability, engine = None, None, ''
    for raw, duration in pieces:
        for seg in raw['segments']:
            segments.append({'start': round(seg['start'] + offset, 2),
                             'end': round(seg['end'] + offset, 2), 'text': seg['text']})
        offset += duration
        seconds += raw.get('transcribe_seconds') or 0.0
        detected = detected or raw.get('detected_language')
        probability = probability if probability is not None else raw.get('language_probability')
        engine = raw.get('engine') or engine
    note = f'{live_count} piece{"s" if live_count != 1 else ""} done while you spoke'
    return {'segments': segments, 'detected_language': detected, 'language_probability': probability,
            'transcribe_seconds': round(seconds, 2), 'engine': f'{engine} ({note})'}


def _output_text(native: str, job: Job, s: dict) -> tuple:
    """(text to deliver, romanized form or None) for native-script wording:
    Hinglish is romanized when the user asked for Latin output."""
    if job.language_mode == 'hinglish' and contains_devanagari(native):
        romanized = romanize_hinglish(native)
        return (romanized if s['hinglish_output'] == 'roman' else native), romanized
    return native, None


# ── Per-job options ──────────────────────────────────────────────────────────
def clean_options(options: dict = None) -> dict:
    """Keep only known per-job overrides with valid values."""
    out = {}
    for key, value in (options or {}).items():
        if key == 'output_language' and value in translate.OUTPUT_LANGUAGES:
            out[key] = value
        elif key == 'diarize' and isinstance(value, bool):
            out[key] = value
        elif key == 'num_speakers' and isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 10:
            out[key] = value
    return out


def resolve_options(job: Job, s: dict) -> dict:
    """Job overrides on top of settings. Speakers are only ever separated for
    files, never for dictation; watch-folder transcripts are never translated
    (they feed Hiring Right in the spoken language)."""
    is_file = job.source in FILE_SOURCES
    opts = {
        'output_language': 'same' if job.source == 'watch' else s['output_language'],
        'diarize': bool(s['diarize_files']) and is_file,
        'num_speakers': s['num_speakers'],
    }
    opts.update(job.options)
    if not is_file and job.source != 'api':
        opts['diarize'] = False
    return opts
