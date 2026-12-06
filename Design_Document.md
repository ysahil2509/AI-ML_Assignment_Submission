# Design Document: Lightweight On-Device Speech-to-Text (CTC Overfit Test)

## 1. Architecture Choice
To satisfy edge/on-device memory and latency constraints without relying on heavy pre-trained backbones (e.g., Whisper or Wav2Vec2), I built a compact encoder-only CTC architecture (`TinySpeechToTextNet`) in PyTorch:

* **Front-End Feature Extraction:** 16 kHz mono audio is converted into 80-bin Log-Mel Spectrograms (`n_fft=400`, `hop_length=160` -> 10 ms frame step, 100 frames/sec) and normalized per utterance to zero mean and unit variance.
* **Temporal Subsampling (`2 x Conv1d`):** Two 1D convolutional blocks (`80 -> 128 -> 256` channels, `kernel_size=5`, `stride=2`, `padding=2`), each followed by `BatchNorm1d` and `GELU`. This extracts local acoustic-phonetic context while shrinking the sequence length before recurrence.
* **Sequence Modeling (`2-Layer Bi-LSTM`):** A bidirectional LSTM (`hidden_size=256`, output `512`) captures longer-range co-articulation and word-level context across the downsampled sequence.
* **Classification Head:** A linear projection (`512 -> 29`) outputs per-timestep logits over the 29-token vocabulary (`[BLANK]` at index `0`, `a-z`, space, and apostrophe).

**Why CNN + Bi-LSTM instead of a Transformer?** For edge deployment on short utterances, 1D convolutions + LSTM avoid $O(T^2)$ self-attention memory growth, require no positional encoding tuning to converge on small data, and map cleanly to INT8 quantization on mobile/embedded runtimes.

---

## 2. Convolutional Downsampling & CTC Length Alignment
Raw 16 kHz audio at a `10 ms` hop yields `100` spectrogram frames per second. Feeding `600+` frames directly into a recurrent layer increases memory usage and slows BPTT gradient propagation, while consecutive `10 ms` frames carry redundant acoustic information.

Using two `Conv1d` layers with `kernel_size=5`, `stride=2`, `padding=2`, and `dilation=1` gives a **total temporal downsampling factor of $2 \times 2 = 4\times$** (from 100 Hz to 25 Hz, or one output step every `40 ms`). After each `Conv1d` layer, valid sequence lengths are updated deterministically via:

$$L_{\text{out}} = \left\lfloor \frac{L_{\text{in}} + 2p - k}{s} \right\rfloor + 1 = \left\lfloor \frac{L_{\text{in}} + 4 - 5}{2} \right\rfloor + 1 = \left\lfloor \frac{L_{\text{in}} - 1}{2} \right\rfloor + 1$$

Applying this twice guarantees that `input_lengths` passed to `nn.CTCLoss` exactly matches the non-padded frame count in `[T_out, batch, 29]`, preventing gradients from flowing through zero-padded audio tails.

**CTC Feasibility Constraint:** CTC requires at least one input timestep per target character (plus extra steps for `[BLANK]` separators between repeated characters like `oo` or `ll`). At `25` output frames/sec and typical English speech (~`12–16` characters/sec), `L_out` safely exceeds `target_length` across all utterances (for our 16 clips: `min L_out = 55`, `max target_length = 115` on the longest 6.3 s clip where `L_out = 158`).

---

## 3. Next Steps Beyond the Overfit Test
1. **Regularization & Data Scale:** Train on full LibriSpeech (`train-clean-100/360`) with **SpecAugment** (time/frequency masking) and dropout to generalize across speakers and background noise.
2. **Decoding Quality:** Replace greedy `argmax` decoding with **CTC Prefix Beam Search** coupled with a lightweight 3-gram/4-gram KenLM language model to fix homophones and minor spelling errors.
3. **Edge Optimization:** Swap Bi-LSTM for **causal/chunked GRU or Depthwise-Separable Conformer blocks** for streaming inference, then apply PyTorch dynamic `INT8` quantization and export to ONNX / ExecuTorch.
