# Third-party notices

Rich-STT is MIT-licensed (see `LICENSE`). It uses the following components, each under its own license.
This list is informational; check each project for its current license terms.

| Component | Use | License |
|---|---|---|
| [Nava](https://huggingface.co/Nimruz/Nava) (CTranslate2 build `Nimruz/Nava-ct2`) | Persian speech recognition model, downloaded on first run | MIT (fine-tune of OpenAI Whisper; see the model card for training-data notes) |
| [OpenAI Whisper](https://github.com/openai/whisper) | Base model architecture | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Inference | MIT |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | Inference engine | MIT |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Voice activity detection | MIT |
| [PyAV](https://github.com/PyAV-Org/PyAV) / FFmpeg | Audio and video decoding | BSD-3-Clause / LGPL |
| [Hugging Face Hub client](https://github.com/huggingface/huggingface_hub), [tokenizers](https://github.com/huggingface/tokenizers) | Model download, tokenization | Apache-2.0 |
| [PySide6 / Qt for Python](https://doc.qt.io/qtforpython-6/) | User interface | LGPL-3.0 (dynamically linked; Qt libraries are shipped as separate, replaceable files in the release build) |
| [sounddevice](https://github.com/spatialaudio/python-sounddevice) / PortAudio | Microphone capture | MIT |
| [NumPy](https://numpy.org) | Audio arrays | BSD-3-Clause |
| [python-docx](https://github.com/python-openxml/python-docx) | Word export | MIT |
| [PyInstaller](https://pyinstaller.org) | Building the Windows executable | GPL-2.0 with a bootloader exception that allows distributing the built app under any license |
| NVIDIA cuBLAS and cuDNN runtime libraries | GPU acceleration (shipped unmodified in the release build) | NVIDIA software license; see the license that comes with the `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` packages |
| [Vazirmatn](https://github.com/rastikerdar/vazirmatn) | Interface font (`assets/fonts`) | SIL Open Font License 1.1 (`assets/fonts/OFL.txt`) |
