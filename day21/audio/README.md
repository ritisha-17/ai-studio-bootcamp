# Day 21 - Test Audio Clips (`audio/`)

This folder holds the 5 MediVoice test audio clips referenced by `manifest.json`:

| Clip ID | Language | Status in Repo | Expected Spoken Prompt |
| :--- | :--- | :--- | :--- |
| `clip_01_en` | English (`en`) | Included (synthetic SAPI demo WAV) | "What are common symptoms of seasonal allergies and how can I manage them safely at home?" |
| `clip_02_en` | English (`en`) | Included (synthetic SAPI demo WAV) | "When should I see a doctor for a persistent fever lasting more than three days?" |
| `clip_03_en` | English (`en`) | Included (synthetic SAPI demo WAV) | "How can I stay hydrated and recover faster after mild dehydration?" |
| `clip_04_ta` | Tamil (`ta`) | **Add manually** | "சாதாரண காய்ச்சலுக்கு வீட்டில் என்ன பாதுகாப்பான முன்னெச்சரிக்கை நடவடிக்கைகளை எடுக்கலாம்?" |
| `clip_05_ta_en` | Tamil-English (`ta-en`) | **Add manually** | "Doctor, எனக்கு two days ah mild throat pain இருக்கு, home care tips என்ன?" |

> **Why are the Tamil clips not pre-generated?**  
> This Windows environment only includes English SAPI voices (`Microsoft David Desktop` and `Microsoft Zira Desktop`), so no local Tamil speech synthesizer was available without external paid services. Rather than committing fake/silent audio, the Tamil and code-mixed slots are clearly documented for you to record or add.

## How to Add Real Audio Clips

1. Record short (5–10 second) clips using Windows **Sound Recorder**, your phone, or Audacity.
2. Speak clearly in a quiet room at normal pace.
3. Save them in this folder using the exact filenames from `manifest.json`:
   - `day21/audio/clip_04_ta.wav` (or `.mp3` / `.m4a` — update `manifest.json` if using another extension)
   - `day21/audio/clip_05_ta_en.wav`
4. Optional: Replace the 3 synthetic English WAV clips (`clip_01_en.wav` – `clip_03_en.wav`) with real human recordings for more realistic STT accuracy testing.
5. Regenerate the 3 English demo WAV clips anytime on Windows with:
   ```powershell
   python day21/audio/generate_demo_clips.py
   ```

## Supported Formats

`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.webm`, `.aac` (16 kHz mono WAV recommended for fast, accurate STT).
