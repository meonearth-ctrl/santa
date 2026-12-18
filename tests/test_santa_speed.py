# tests/test_santa_speed.py
# Faster hotkey dictation: raw PCM in memory, one blocking request, silent-clip
# skip, stage timings and the background clipboard restore. Uses the fake
# transcriber from test_santa.py, so no speech model is needed.

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest import mock

import numpy as np

from whisper_key.santa import audio_input
from tests.test_santa import FakeTranscriber, make_service

RATE = 16000


def tone(seconds=1.0, amplitude=0.3, freq=220.0):
    t = np.arange(int(RATE * seconds)) / RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ── PCM helpers and the silent-clip check ────────────────────────────────────
class PcmAndSilenceTests(unittest.TestCase):
    def test_pcm_round_trip_keeps_samples(self):
        samples = tone(0.5)
        back = audio_input.pcm16_to_samples(audio_input.samples_to_pcm16(samples))
        self.assertEqual(back.dtype, np.float32)
        self.assertEqual(len(back), len(samples))
        self.assertLess(float(np.max(np.abs(back - samples))), 1e-3)

    def test_odd_byte_count_is_rejected(self):
        with self.assertRaises(audio_input.UnsupportedAudio):
            audio_input.pcm16_to_samples(b'\x00\x01\x02')

    def test_digital_silence_and_room_hiss_are_silent(self):
        self.assertTrue(audio_input.is_silent_clip(np.zeros(RATE, dtype=np.float32)))
        hiss = np.random.default_rng(1).normal(0, 0.0008, RATE).astype(np.float32)
        self.assertTrue(audio_input.is_silent_clip(hiss))

    def test_quiet_speech_is_not_silent(self):
        self.assertFalse(audio_input.is_silent_clip(tone(1.0, amplitude=0.02)))

    def test_one_short_word_in_silence_is_kept(self):
        clip = np.zeros(RATE * 2, dtype=np.float32)
        clip[RATE:RATE + 3200] = tone(0.2, amplitude=0.008)   # below the peak limit, loud frames
        self.assertFalse(audio_input.is_silent_clip(clip))

    def test_long_clips_always_go_to_the_model(self):
        self.assertFalse(audio_input.is_silent_clip(np.zeros(RATE * 5, dtype=np.float32)))


# ── Service: in-memory samples, blocking wait, timings ───────────────────────
class InMemoryJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = FakeTranscriber(text='hello there')
        self.svc = make_service(self.tmp.name, self.fake)

    def test_samples_are_transcribed_without_a_file(self):
        with mock.patch.object(audio_input, 'decode_path', side_effect=AssertionError('decoder used')):
            job = self.svc.submit_samples(tone(1.0), 'en')
            self.assertTrue(self.svc.wait(job, 10))
        self.assertEqual(job.state, 'done')
        self.assertIsNone(job.audio_path)
        self.assertIsNone(job.samples)                         # released after use
        self.assertEqual(job.result['text'], 'Hello there')
        timings = job.result['timings']
        for stage in ('queued', 'decode', 'transcribe', 'total'):
            self.assertIn(stage, timings)
        self.assertGreaterEqual(timings['total'], timings['transcribe'])

    def test_silent_samples_fail_with_friendly_error(self):
        job = self.svc.submit_samples(np.zeros(RATE, dtype=np.float32), 'en')
        self.assertTrue(self.svc.wait(job, 10))
        self.assertEqual(job.state, 'error')
        self.assertEqual(job.error['code'], 'empty_audio')

    def test_wait_times_out_and_cancel_releases_it(self):
        self.fake.delay = 5.0
        job = self.svc.submit_samples(tone(1.0), 'en')
        self.assertFalse(self.svc.wait(job, 0.2))
        self.svc.cancel(job.id)
        self.assertTrue(self.svc.wait(job, 5))
        self.assertEqual(job.state, 'cancelled')

    def test_unknown_language_is_refused_before_queueing(self):
        from whisper_key.santa.languages import UnknownLanguageMode
        with self.assertRaises(UnknownLanguageMode):
            self.svc.submit_samples(tone(1.0), 'klingon')


# ── HTTP: /api/dictate answers in one request ────────────────────────────────
class DictateEndpointTests(unittest.TestCase):
    def setUp(self):
        from whisper_key.santa.server import make_server
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = FakeTranscriber(text='आज की meeting ठीक रही')
        self.svc = make_service(self.tmp.name, self.fake)
        self.svc.settings.update({'language': 'hinglish'})
        self.httpd = make_server('127.0.0.1', 0, self.svc)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f'http://127.0.0.1:{self.httpd.server_address[1]}'

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=body, method='POST',
                                     headers={'X-Santa': '1', **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def test_one_request_returns_finished_text_in_santa_language(self):
        status, job = self.post('/api/dictate', audio_input.samples_to_pcm16(tone(1.5)))
        self.assertEqual(status, 200)
        self.assertEqual(job['state'], 'done')
        self.assertEqual(job['language_mode'], 'hinglish')     # from Santa's settings
        self.assertEqual(job['result']['text'], 'आज की meeting ठीक रही')
        self.assertEqual(self.fake.calls[-1].language, 'hi')

    def test_slow_job_answers_202_after_the_wait(self):
        self.fake.delay = 3.0
        status, job = self.post('/api/dictate?wait=1', audio_input.samples_to_pcm16(tone(1.0)))
        self.assertEqual(status, 202)
        self.assertNotIn(job['state'], ('done', 'error'))
        self.svc.cancel(job['id'])

    def test_empty_and_cross_site_requests_are_refused(self):
        status, body = self.post('/api/dictate', b'')
        self.assertEqual((status, body['error']['code']), (400, 'empty_audio'))
        status, _ = self.post('/api/dictate', audio_input.samples_to_pcm16(tone(1.0)),
                              headers={'Origin': 'https://evil.example'})
        self.assertEqual(status, 403)


# ── Clipboard: restore runs in the background and never loses the original ───
def _import_clipboard_manager():
    """The keyboard layer exists only on macOS/Windows; elsewhere a stand-in
    module is enough because every keyboard call is mocked below."""
    import sys
    import types
    import whisper_key.platform as platform_pkg
    if not hasattr(platform_pkg, 'keyboard'):
        stub = types.ModuleType('whisper_key.platform.keyboard')
        stub.send_hotkey = stub.set_delay = stub.type_text = stub.send_key = lambda *a, **k: None
        stub.validate_delivery_method = lambda m: m
        sys.modules['whisper_key.platform.keyboard'] = stub
        platform_pkg.keyboard = stub
    from whisper_key import clipboard_manager
    return clipboard_manager


class BackgroundRestoreTests(unittest.TestCase):
    def setUp(self):
        cm = _import_clipboard_manager()
        self.clip = {'value': 'users own text'}
        patches = [
            mock.patch.object(cm.pyperclip, 'paste', side_effect=lambda: self.clip['value']),
            mock.patch.object(cm.pyperclip, 'copy', side_effect=lambda v: self.clip.__setitem__('value', v)),
            mock.patch.object(cm.keyboard, 'send_hotkey'),
            mock.patch.object(cm.keyboard, 'set_delay'),
            mock.patch.object(cm.keyboard, 'validate_delivery_method', side_effect=lambda m: m),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.manager = cm.ClipboardManager(
            auto_paste=True, delivery_method='paste', paste_hotkey='ctrl+v',
            paste_pre_paste_delay=0, paste_preserve_clipboard=True,
            paste_clipboard_restore_delay=0.2, type_also_copy_to_clipboard=False,
            type_auto_enter_delay=0, type_auto_enter_delay_per_100_chars=0,
            macos_key_simulation_delay=0)

    def test_paste_returns_before_the_restore(self):
        started = time.time()
        self.assertTrue(self.manager._clipboard_paste('dictated'))
        self.assertLess(time.time() - started, 0.15)
        self.assertEqual(self.clip['value'], 'dictated')
        time.sleep(0.4)
        self.assertEqual(self.clip['value'], 'users own text')

    def test_new_copy_by_the_user_is_not_overwritten(self):
        self.manager._clipboard_paste('dictated')
        self.clip['value'] = 'copied meanwhile'
        time.sleep(0.4)
        self.assertEqual(self.clip['value'], 'copied meanwhile')

    def test_second_paste_keeps_the_original_clipboard(self):
        self.manager._clipboard_paste('first')
        self.manager._clipboard_paste('second')
        time.sleep(0.4)
        self.assertEqual(self.clip['value'], 'users own text')



# ── Live dictation: where pieces are cut ─────────────────────────────────────
def speech_with_pause(total_s, pause_at_s, pause_len=0.6, rate=RATE):
    """A steady 'voice' with one silent gap, plus faint room noise."""
    audio = tone(total_s, amplitude=0.2) + np.random.default_rng(3).normal(0, 0.001, int(rate * total_s))
    start = int(pause_at_s * rate)
    audio[start:start + int(pause_len * rate)] = np.random.default_rng(4).normal(0, 0.001, int(pause_len * rate))
    return audio.astype(np.float32)


class FindCutTests(unittest.TestCase):
    def test_cuts_inside_the_pause(self):
        from whisper_key.santa.live import find_cut
        cut = find_cut(speech_with_pause(22, pause_at_s=15), RATE)
        self.assertIsNotNone(cut)
        self.assertTrue(15 * RATE <= cut <= 15.6 * RATE, cut / RATE)

    def test_no_pause_means_no_cut_until_forced(self):
        from whisper_key.santa.live import find_cut, PIECE_MAX_S
        nonstop = tone(22, amplitude=0.2)
        self.assertIsNone(find_cut(nonstop, RATE))
        forced = find_cut(tone(30, amplitude=0.2), RATE, force=True)
        self.assertIsNotNone(forced)
        self.assertLessEqual(forced, PIECE_MAX_S * RATE)

    def test_never_cuts_too_early_or_at_the_very_end(self):
        from whisper_key.santa.live import find_cut, SEARCH_FROM_S, TAIL_GUARD_S
        self.assertIsNone(find_cut(speech_with_pause(22, pause_at_s=3), RATE))     # too early
        end_pause = speech_with_pause(22, pause_at_s=21.5, pause_len=0.5)
        cut = find_cut(end_pause, RATE)
        self.assertTrue(cut is None or cut <= (22 - TAIL_GUARD_S) * RATE)
        self.assertIsNone(find_cut(tone(SEARCH_FROM_S, amplitude=0.2), RATE, force=True))

    def test_works_at_48_khz(self):
        from whisper_key.santa.live import find_cut
        cut = find_cut(np.repeat(speech_with_pause(22, pause_at_s=12), 3), 48000)
        self.assertTrue(12 * 48000 <= cut <= 12.6 * 48000)


class FakeRecorder:
    """Just the parts of Whisper Local's AudioRecorder that LiveDictation uses."""
    def __init__(self, rate=RATE):
        import collections
        self._buffer = collections.deque()
        self._buffer_lock = threading.Lock()
        self.is_recording = True
        self.rate = rate

    def _get_recording_sample_rate(self):
        return self.rate

    def feed(self, audio, chunk=1600):
        for i in range(0, len(audio), chunk):
            self._buffer.append(audio[i:i + chunk].reshape(-1, 1))

    def _build_audio_array(self, chunks):
        return np.concatenate(chunks, axis=0).reshape(-1) if chunks else None


class LiveDictationTests(unittest.TestCase):
    def test_sends_a_piece_and_the_tail_is_the_rest(self):
        from whisper_key.santa.live import LiveDictation
        rec, sent = FakeRecorder(), []
        audio = speech_with_pause(24, pause_at_s=14)
        rec.feed(audio)
        live = LiveDictation(rec, lambda sid, i, s: sent.append((sid, i, s)))
        live._maybe_send_piece()
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0][1], 0)
        piece = sent[0][2]
        tail = live.tail(list(rec._buffer)).reshape(-1)
        self.assertEqual(len(piece) + len(tail), len(audio))       # nothing lost, nothing doubled
        np.testing.assert_array_equal(np.concatenate([piece, tail]), audio)
        live._maybe_send_piece()                                   # 10 s left: too short
        self.assertEqual(len(sent), 1)

    def test_failed_send_keeps_the_audio_for_the_end(self):
        from whisper_key.santa.live import LiveDictation
        rec = FakeRecorder()
        rec.feed(speech_with_pause(24, pause_at_s=14))

        def refuse(*_):
            raise ConnectionError('server gone')
        live = LiveDictation(rec, refuse)
        with self.assertRaises(ConnectionError):
            live._maybe_send_piece()
        self.assertFalse(live.has_pieces)
        self.assertEqual(len(live.tail(list(rec._buffer))), 24 * RATE)


# ── Live dictation on the server: pieces + tail -> one result ────────────────
class SequenceTranscriber(FakeTranscriber):
    """Returns 'piece 1', 'piece 2', … and can fail the n-th call once."""
    def __init__(self, fail_call=None, **kw):
        super().__init__(**kw)
        self.fail_call = fail_call

    def __call__(self, model, samples, params, **kw):
        n = len(self.calls) + 1
        if self.fail_call == n:
            self.fail_call = None
            self.calls.append(params)
            raise RuntimeError('boom')
        self.text = f'piece {n}'
        out = super().__call__(model, samples, params, **kw)
        out['segments'][0]['end'] = len(samples) / RATE
        return out


class LiveServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def service(self, fake):
        svc = make_service(self.tmp.name, fake)
        svc.settings.update({'polish': 'clean'})
        return svc

    def test_pieces_and_tail_join_in_order_on_one_timeline(self):
        fake = SequenceTranscriber(detected='en')
        svc = self.service(fake)
        sid = 'a1b2c3d4e5f6'
        svc.add_live_piece(sid, 0, tone(20), 'auto')
        svc.add_live_piece(sid, 1, tone(15), 'auto')
        job = svc.submit_samples(tone(3), 'hi', session_id=sid)   # language of the session wins
        self.assertTrue(svc.wait(job, 10))
        self.assertEqual(job.state, 'done', job.error)
        result = job.result
        self.assertEqual(result['raw_text'].lower().split(), ['piece', '1', 'piece', '2', 'piece', '3'])
        self.assertEqual(job.language_mode, 'auto')
        self.assertAlmostEqual(result['audio_seconds'], 38.0, places=1)
        self.assertEqual([s['start'] for s in result['segments']], [0.0, 20.0, 35.0])
        self.assertIn('2 pieces done while you spoke', result['engine'])
        self.assertEqual(result['timings']['live_pieces'], 2)
        # auto-detect: the first piece's language is used for the rest
        self.assertIsNone(fake.calls[0].language)
        self.assertEqual(fake.calls[1].language, 'en')
        self.assertEqual(fake.calls[2].language, 'en')

    def test_empty_or_silent_tail_is_fine(self):
        svc = self.service(SequenceTranscriber())
        svc.add_live_piece('feedface01', 0, tone(20), 'en')
        job = svc.submit_samples(np.zeros(0, dtype=np.float32), 'en', session_id='feedface01')
        self.assertTrue(svc.wait(job, 10))
        self.assertEqual(job.state, 'done', job.error)
        self.assertEqual(job.result['raw_text'].lower(), 'piece 1')

    def test_failed_piece_is_redone_once(self):
        fake = SequenceTranscriber(fail_call=1)
        svc = self.service(fake)
        svc.add_live_piece('0123456789ab', 0, tone(20), 'en')
        job = svc.submit_samples(tone(2), 'en', session_id='0123456789ab')
        self.assertTrue(svc.wait(job, 10))
        self.assertEqual(job.state, 'done', job.error)
        self.assertEqual(len(job.result['segments']), 2)

    def test_bad_ids_out_of_order_pieces_and_cancel(self):
        from whisper_key.santa.service import LiveSessionError
        svc = self.service(SequenceTranscriber())
        with self.assertRaises(LiveSessionError):
            svc.add_live_piece('../../etc', 0, tone(1), 'en')
        with self.assertRaises(LiveSessionError):
            svc.add_live_piece('abcdef0123', 1, tone(1), 'en')        # no piece 0 first
        self.assertEqual(svc.add_live_piece('abcdef0123', 0, tone(1), 'en'), 1)
        self.assertEqual(svc.add_live_piece('abcdef0123', 0, tone(1), 'en'), 1)   # resend ignored
        with self.assertRaises(LiveSessionError):
            svc.add_live_piece('abcdef0123', 3, tone(1), 'en')        # gap
        self.assertTrue(svc.cancel_live('abcdef0123'))
        with self.assertRaises(LiveSessionError):
            svc.submit_samples(tone(1), 'en', session_id='abcdef0123')

    def test_session_limit(self):
        from whisper_key.santa.service import QueueFull, MAX_LIVE_SESSIONS
        svc = self.service(SequenceTranscriber(delay=0.5))
        for n in range(MAX_LIVE_SESSIONS):
            svc.add_live_piece(f'5e5510{n:04d}0', 0, tone(1), 'en')
        with self.assertRaises(QueueFull):
            svc.add_live_piece('5e5510ffff0', 0, tone(1), 'en')


class LiveEndpointTests(DictateEndpointTests):
    def test_piece_then_tail_over_http(self):
        status, body = self.post('/api/dictate/piece?session=c0ffee0001&index=0',
                                 audio_input.samples_to_pcm16(tone(20)))
        self.assertEqual((status, body['pieces']), (202, 1))
        status, job = self.post('/api/dictate?session=c0ffee0001', b'')
        self.assertEqual(status, 200)
        self.assertEqual(job['state'], 'done')
        self.assertEqual(job['result']['text'].count('meeting'), 1)

    def test_unknown_session_is_409(self):
        status, body = self.post('/api/dictate?session=deadbeef99', audio_input.samples_to_pcm16(tone(1)))
        self.assertEqual((status, body['error']['code']), (409, 'bad_session'))

    def test_bridge_finishes_a_live_tail(self):
        from whisper_key.santa import desktop_bridge
        old = desktop_bridge.BASE_URL
        desktop_bridge.BASE_URL = self.base
        self.addCleanup(setattr, desktop_bridge, 'BASE_URL', old)
        desktop_bridge.send_live_piece('beefcafe01', 0, tone(20))
        engine = desktop_bridge.SantaHttpEngine()
        tail = desktop_bridge.as_live_tail(np.zeros(0, dtype=np.float32), 'beefcafe01')
        self.assertEqual(engine.transcribe_audio(tail), 'आज की meeting ठीक रही')



# ── Optional Parakeet engine for English dictation ───────────────────────────
class FakeParakeet:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def ready(self):
        return True

    def available(self):
        return True

    def ensure_loading(self):
        pass

    def get_status(self):
        return {'state': 'ready'}

    def transcribe(self, samples, cancel_event=None):
        from whisper_key.santa.accel_parakeet import ParakeetError
        self.calls += 1
        if self.fail:
            raise ParakeetError('boom')
        return {'segments': [{'start': 0.0, 'end': 1.0, 'text': ' parakeet heard this'}],
                'detected_language': 'en', 'language_probability': None,
                'transcribe_seconds': 0.01, 'engine': 'Parakeet test'}


class ParakeetRoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def service(self, parakeet, english_engine='parakeet'):
        from whisper_key.santa.service import TranscriptionService
        from whisper_key.santa.history import HistoryStore
        from whisper_key.santa.settings import SettingsStore
        from tests.test_santa import FakeModelManager, FakePolisher
        self.fake = FakeTranscriber(text='whisper heard this')
        svc = TranscriptionService(settings=SettingsStore(self.tmp.name), model_manager=FakeModelManager(),
                                   history=HistoryStore(self.tmp.name), transcribe_fn=self.fake,
                                   polisher=FakePolisher(), english_engine=parakeet)
        svc.settings.update({'english_engine': english_engine, 'polish': 'off'})
        return svc

    def dictate(self, svc, language):
        job = svc.submit_samples(tone(1.0), language)
        self.assertTrue(svc.wait(job, 10))
        self.assertEqual(job.state, 'done', job.error)
        return job.result

    def test_english_dictation_uses_parakeet(self):
        parakeet = FakeParakeet()
        result = self.dictate(self.service(parakeet), 'en')
        self.assertEqual(result['text'], 'parakeet heard this')
        self.assertEqual(result['engine'], 'Parakeet test')
        self.assertEqual(len(self.fake.calls), 0)

    def test_other_languages_and_auto_stay_on_whisper(self):
        parakeet = FakeParakeet()
        svc = self.service(parakeet)
        for language in ('hi', 'hinglish', 'ar', 'bn', 'auto'):
            self.assertEqual(self.dictate(svc, language)['text'].lower(), 'whisper heard this')
        self.assertEqual(parakeet.calls, 0)

    def test_setting_off_means_whisper(self):
        parakeet = FakeParakeet()
        result = self.dictate(self.service(parakeet, english_engine='whisper'), 'en')
        self.assertEqual(result['text'].lower(), 'whisper heard this')
        self.assertEqual(parakeet.calls, 0)

    def test_failure_falls_back_to_whisper(self):
        parakeet = FakeParakeet(fail=True)
        result = self.dictate(self.service(parakeet), 'en')
        self.assertEqual(result['text'].lower(), 'whisper heard this')
        self.assertEqual(parakeet.calls, 1)

    def test_uploaded_files_stay_on_whisper(self):
        from tests.test_santa import make_wav
        parakeet = FakeParakeet()
        svc = self.service(parakeet)
        job = svc.submit(make_wav(1.0), 'talk.wav', 'en', source='upload')
        self.assertTrue(svc.wait(job, 10))
        self.assertEqual(job.result['text'].lower(), 'whisper heard this')
        self.assertEqual(parakeet.calls, 0)

    def test_setting_is_validated(self):
        from whisper_key.santa.settings import validate
        self.assertEqual(validate({'english_engine': 'parakeet'})['english_engine'], 'parakeet')
        self.assertNotEqual(validate({'english_engine': 'siri'}).get('english_engine'), 'siri')


class ParakeetSegmentTests(unittest.TestCase):
    def test_lead_silence_removed_and_offset_added(self):
        from types import SimpleNamespace as S
        from whisper_key.santa.accel_parakeet import sentences_to_segments
        sentences = [S(text='Hello there.', start=0.30, end=1.25), S(text='  ', start=1.3, end=1.4),
                     S(text='Bye.', start=1.5, end=9.0)]
        segs = sentences_to_segments(sentences, lead_s=0.25, offset_s=10.0, duration_s=12.0)
        self.assertEqual(segs, [{'start': 10.05, 'end': 11.0, 'text': ' Hello there.'},
                                {'start': 11.25, 'end': 12.0, 'text': ' Bye.'}])

    def test_unavailable_off_apple_silicon(self):
        from whisper_key.santa import accel_parakeet
        engine = accel_parakeet.ParakeetEngine()
        if not accel_parakeet.is_supported_platform():
            engine.ensure_loading()
            self.assertEqual(engine.get_status()['state'], 'unavailable')
            self.assertFalse(engine.ready())
            with self.assertRaises(accel_parakeet.ParakeetError):
                engine.transcribe(tone(1.0))


if __name__ == '__main__':
    unittest.main()
