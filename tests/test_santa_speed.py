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


if __name__ == '__main__':
    unittest.main()
