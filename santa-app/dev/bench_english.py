# santa-app/dev/bench_english.py
# Compares the two English dictation engines on this Mac: Whisper Large-v3
# Turbo on the GPU (whisper.cpp, Santa's default) and NVIDIA Parakeet TDT v2
# (MLX). Uses the English clips of the synthetic set (make-samples.command) and
# any English human recordings. Prints time and character error rate per clip,
# then totals, and appends everything to santa-app/dev/out/bench-english.jsonl.
# Switch Settings → English dictation to Parakeet only if it is clearly faster
# at the same or better accuracy.

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'src'))

from bench import load_samples, cer                                # noqa: E402
from whisper_key.santa.audio_input import decode_path               # noqa: E402
from whisper_key.santa.languages import resolve_decode_params       # noqa: E402
from whisper_key.santa import accel_cpp, accel_parakeet             # noqa: E402


def wait_ready(engine, name: str) -> None:
    engine.ensure_loading()
    while engine.get_status()['state'] in ('loading', 'downloading', 'off'):
        time.sleep(0.5)
    status = engine.get_status()
    if status['state'] != 'ready':
        sys.exit(f'{name} is not usable: {status["message"]}')
    print(f'{name}: ready (load {status.get("load_seconds")} s, warm-up {status.get("warmup_seconds")} s)')


def main() -> int:
    whisper = accel_cpp.MetalAccelerator()
    parakeet = accel_parakeet.ParakeetEngine()
    wait_ready(whisper, 'Whisper (GPU)')
    wait_ready(parakeet, 'Parakeet')
    params = resolve_decode_params('en')

    clips = [(s, p) for which in ('synthetic', 'human') for s, p in load_samples(which)
             if s.get('mode') == 'en']
    if not clips:
        sys.exit('No English clips found. Run make-samples.command first (or add human recordings).')

    out_path = os.path.join(HERE, 'out', 'bench-english.jsonl')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    totals = {'audio': 0.0, 'whisper_s': 0.0, 'parakeet_s': 0.0, 'whisper_err': 0.0, 'parakeet_err': 0.0}
    print(f'\n{"clip":28} {"audio s":>8} {"Whisper s":>10} {"CER":>6} {"Parakeet s":>11} {"CER":>6}')
    with open(out_path, 'a', encoding='utf-8') as out:
        for sample, path in clips:
            audio = decode_path(path, 3600).samples
            seconds = len(audio) / 16000
            started = time.time()
            # Same as Santa: one GPU pass, or pieces split at pauses past 28 s.
            pieces = [(0, len(audio))] if seconds <= accel_cpp.MAX_CLIP_SECONDS else accel_cpp.plan_chunks(audio)
            w_text = ' '.join(whisper.transcribe(audio[a:b], params)['segments'][0]['text'] for a, b in pieces)
            w_time = time.time() - started
            started = time.time()
            p_text = ''.join(seg['text'] for seg in parakeet.transcribe(audio)['segments'])
            p_time = time.time() - started
            ref = sample['text']
            w_err, p_err = cer(ref, w_text), cer(ref, p_text)
            print(f'{sample["id"][:28]:28} {seconds:8.1f} {w_time:10.2f} {w_err:6.3f} {p_time:11.2f} {p_err:6.3f}')
            totals['audio'] += seconds
            totals['whisper_s'] += w_time
            totals['parakeet_s'] += p_time
            totals['whisper_err'] += w_err * seconds
            totals['parakeet_err'] += p_err * seconds
            out.write(json.dumps({'clip': sample['id'], 'audio_s': round(seconds, 2),
                                  'whisper_s': round(w_time, 3), 'whisper_cer': w_err,
                                  'parakeet_s': round(p_time, 3), 'parakeet_cer': p_err,
                                  'when': time.strftime('%Y-%m-%d %H:%M:%S')}, ensure_ascii=False) + '\n')
    a = totals['audio'] or 1
    print(f'\nTotal {totals["audio"]:.1f} s of audio: Whisper {totals["whisper_s"]:.2f} s '
          f'(CER {totals["whisper_err"] / a:.3f}), Parakeet {totals["parakeet_s"]:.2f} s '
          f'(CER {totals["parakeet_err"] / a:.3f}).')
    print('Note: synthetic voices only show relative speed; judge accuracy on your own recordings.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
