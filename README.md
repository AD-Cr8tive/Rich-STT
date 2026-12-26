<p align="center">
  <img src="assets/banner.png" alt="Rich-STT" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-18D985"></a>
  <img alt="Platform: Windows" src="https://img.shields.io/badge/platform-Windows%2010%2F11-0F4A5A">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-19D3C5">
  <a href="https://github.com/AD-Cr8tive/Rich-STT/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/AD-Cr8tive/Rich-STT?color=18D985"></a>
</p>

# Rich-STT

**Offline Persian (Farsi) speech-to-text for Windows.** Record from the microphone or drop in an audio file, get editable Persian text, and export it to TXT or a right-to-left Word document. Everything runs on your own computer; your audio never leaves it.

<p align="center">
  <img src="docs/screenshot-home.png" alt="Rich-STT home screen" width="49%">
  <img src="docs/screenshot-recording.png" alt="Recording with the live waveform" width="49%">
</p>

## Download

Open the [latest release](https://github.com/AD-Cr8tive/Rich-STT/releases/latest) and pick a build:

| Build | File | Notes |
|---|---|---|
| **GPU** (recommended) | `Rich-STT-v1.0.0-win64.zip` | For NVIDIA GPUs. Includes the CUDA runtime, so the unpacked folder is about 2 GB. |
| **Lite** | `Rich-STT-v1.0.0-win64-lite.zip` | Much smaller, runs on the CPU only (slower). |

1. Extract the zip anywhere and run `Rich-STT.exe`.
2. On first launch, click **Download model** (about 1.6 GB, once). The model is stored in `%LOCALAPPDATA%\Rich-STT\model`, so updating the app never downloads it again. After that the app works fully offline.

No Python needed. Slow connection? Use **Manual download** in the app (grab the files with any download manager), then **Select model folder**. If Windows SmartScreen or your antivirus warns about an unsigned app, see the [FAQ](#faq).

## Features

- Persian-only transcription with **Nava**, a Whisper large-v3-turbo model fine-tuned for Persian
- GPU acceleration with NVIDIA CUDA, automatic fallback to CPU
- Voice-memo style live waveform and an animated "speech core" while you record
- Transcribe audio and video files: mp3, wav, m4a, ogg, flac, mp4, mkv, webm (drag and drop)
- Long recordings are split at pauses (voice activity detection)
- Three accuracy modes (fast / balanced / accurate)
- Live stats: audio length, word count, speed, device
- History of past transcriptions, copy, and export to TXT and RTL Word (.docx)
- Right-to-left dashboard interface (petrol blue and green) with the Vazirmatn font

## Requirements

- Windows 10 or 11, 64-bit
- An NVIDIA GPU is recommended; without one the app runs on the CPU, more slowly
- About 1.6 GB of disk space for the model, plus the app (about 2 GB for the GPU build)
- Developed and tested on Windows 11 with 16 GB RAM and an RTX 3050 (6 GB)

## Run from source

Requires Python 3.12 (64-bit, added to PATH).

```bash
git clone https://github.com/AD-Cr8tive/Rich-STT.git
cd Rich-STT
setup.bat      # creates a venv, installs dependencies, downloads the model
run.bat        # starts the app
```

`run_debug.bat` starts the app with a console so you can see errors. Shortcut: `Ctrl+R` starts and stops recording.

## Build the Windows executable

```bat
setup.bat
build.bat
```

The result is `dist\Rich-STT\Rich-STT.exe` and a release archive in `release\`. Run `build.bat lite` for the small CPU-only build. The model is not bundled; the app downloads it on first launch.

## How it works

| Part | Technology |
|---|---|
| Speech recognition | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2) |
| Model | [Nimruz/Nava](https://huggingface.co/Nimruz/Nava) (CTranslate2 build `Nava-ct2`) |
| Interface | PySide6 (Qt), custom-painted widgets |
| Audio capture | sounddevice |
| Word export | python-docx |
| Packaging | PyInstaller |

## Accuracy and limitations

The model authors report a word error rate of about 11.7% on a conversational Persian benchmark and 8.7% on FLEURS (read speech), measured on their own test setup; see the [model card](https://huggingface.co/Nimruz/Nava). Real results depend on microphone quality, noise, and rare words.

- The output has **no punctuation**.
- Numbers are written as spoken words.
- **Persian only**: English words may be written in Persian script.
- Whisper-based models can produce text on silence or music.
- Silence removal (VAD) is used for long audio; the model authors have not tested that path, but it worked well in our use.
- The model's training data includes subtitles of online videos; read the model card before commercial use.

## Privacy

After the one-time model download there is no network activity. No telemetry, no accounts, no cloud. Settings and history are stored in `settings.json` and `history.json` next to the app.

## FAQ

**Windows says "Windows protected your PC" or my antivirus flags the exe.**
The build is not code-signed, and unsigned PyInstaller apps are sometimes flagged by mistake. You can inspect the source here, or run it from source or build it yourself with `build.bat`.

**The model download fails.**
The model is hosted on Hugging Face. If `huggingface.co` is unreachable on your network, use a VPN, or use **Manual download** in the app: download the files of [Nimruz/Nava-ct2](https://huggingface.co/Nimruz/Nava-ct2) with a download manager and choose their folder with **Select model folder** (it must contain `model.bin`).

**The app shows CPU instead of GPU.**
You need an NVIDIA GPU with a recent driver. The GPU build ships the CUDA runtime DLLs in the `nvidia` folder; keep it next to the exe. The Lite build never uses the GPU.

## Roadmap

- Custom word-corrections list
- Spoken numbers to digits
- SRT subtitle export
- Windows installer

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits and licenses

Rich-STT is released under the [MIT License](LICENSE). It builds on Nava, faster-whisper, CTranslate2, Qt for Python, Vazirmatn and others; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## راهنمای فارسی

**Rich-STT** یک برنامه دسکتاپ و کاملاً آفلاین برای تبدیل گفتار فارسی به متن است.

- فایل `Rich-STT-v1.0.0-win64.zip` را از بخش [Releases](https://github.com/AD-Cr8tive/Rich-STT/releases/latest) دانلود و از حالت فشرده خارج کن.
- `Rich-STT.exe` را اجرا کن و در اولین اجرا روی «دانلود مدل» بزن (حدود ۱٫۶ گیگابایت، فقط یک‌بار).
- روی «شروع ضبط» کلیک کن و حرف بزن، یا فایل صوتی را داخل پنجره بکش.
- متن را ویرایش کن و به‌صورت TXT یا Word ذخیره کن.
