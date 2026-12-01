# Inference validation data

This directory stores the active test image and reference text fixtures used by
`//example:*_inference_test` and `image_preprocessor_test`:

- `demo.jpeg`: shared multimodal test image input.
- `qwen3_vl_8b_fp16_long.txt`: semantic Word-F1 reference text for `Qwen3-VL-8B-FP16`.
- `qwen3_8_27b_llama.txt`: semantic Word-F1 reference text for `Qwen3.8-27B-NVFP4`.
- `qwen3_8_27b_fp8.txt`: semantic Word-F1 reference text for `Qwen3.8-27B-FP8`.

All obsolete exact-token-ID fixtures, JSON metadata dumps, unused images
(`bus.jpg`), and unreferenced evaluation manifests have been removed.
Current inference tests evaluate UTF-8 validity, repetition-loop absence,
keyword recall, semantic Word-F1, state recovery, and speculative decoding
throughput/equivalence.
