# Speech-to-Text from Scratch (PyTorch + CTC Overfit Test)

Custom encoder-only Speech-to-Text (STT) pipeline built from scratch using **PyTorch** and **torchaudio** without any pre-trained weights or high-level STT wrappers, verified via an overfit test on 16 clips from **LibriSpeech `dev-clean`**.

## Repository Contents
* `speech_to_text_ctc.ipynb` — End-to-end runnable notebook with saved outputs, tensor shape annotations, CTC loss curve, and decoded predictions.
* `Design_Document.md` / `Design_Document.pdf` — 1-page technical writeup covering architecture choices, `4x` temporal downsampling math, and edge-deployment roadmap.
* `data/` — Self-contained 16-sample LibriSpeech `dev-clean` subset (`16 kHz` `.flac` audio + `transcripts.txt`).
* `requirements.txt` — Minimal Python dependencies.

## Architecture & Results
* **Features:** 80-bin normalized Log-Mel Spectrograms (`n_fft=400`, `hop_length=160`)
* **Encoder:** 2× strided `Conv1d` (`4x` downsampling, `100 Hz -> 25 Hz`) + 2-layer Bidirectional LSTM (`hidden=256`) + Linear (`512 -> 29`)
* **Loss & Decoding:** `nn.CTCLoss(blank=0)` + greedy argmax CTC decoder
* **Overfit Benchmark (220 epochs):** Final CTC Loss **`0.0040`** | Exact Matches **`16/16`** | CER **`0.00%`**

## Quick Start
```bash
pip install -r requirements.txt
jupyter notebook speech_to_text_ctc.ipynb
```
