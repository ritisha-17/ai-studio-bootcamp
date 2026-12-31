"""Generate the 3 local English MediVoice demo WAV clips on Windows using SAPI.

Tamil (`clip_04_ta.wav`) and code-mixed (`clip_05_ta_en.wav`) clips are NOT
generated here because standard Windows installations do not ship a Tamil SAPI
voice. Record them manually as described in `audio/README.md`.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

AUDIO_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = AUDIO_DIR / "manifest.json"

ENGLISH_VOICES = {
    "clip_01_en": "Microsoft Zira Desktop",
    "clip_02_en": "Microsoft David Desktop",
    "clip_03_en": "Microsoft Zira Desktop",
}


def generate_english_wav(out_path: Path, text: str, voice_name: str) -> None:
    """Synthesize a real local WAV file via Windows System.Speech."""
    safe_text = text.replace("'", "''")
    safe_path = str(out_path).replace("'", "''")
    safe_voice = voice_name.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"try {{ $s.SelectVoice('{safe_voice}') }} catch {{}}; "
        f"$s.SetOutputToWaveFile('{safe_path}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        check=True,
    )


def main() -> int:
    if platform.system() != "Windows":
        print("This helper uses Windows System.Speech. Record WAV clips manually on this OS.")
        return 1

    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in entries:
        clip_id = entry["clip_id"]
        if entry.get("language") != "en":
            print(f"Skipping {clip_id} ({entry.get('language')}): add real recording manually.")
            continue
        out_path = AUDIO_DIR / entry["file"]
        voice = ENGLISH_VOICES.get(clip_id, "Microsoft Zira Desktop")
        generate_english_wav(out_path, entry["expected_text"], voice)
        print(f"Generated {out_path.name} ({out_path.stat().st_size} bytes) using {voice}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
