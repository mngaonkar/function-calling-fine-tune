#!/bin/sh
# (A) Convert HF → GGUF
python3 ./llama.cpp/convert-hf-to-gguf.py \
  out-fc-tinyllama-merged \
  --outfile ./models/tinyllama-fc-f16.gguf

# (B) Quantize (Q2_K or IQ3 to fit 1 GB RAM)
./llama.cpp/quantize ./models/tinyllama-fc-f16.gguf \
                     ./models/tinyllama-fc.Q2_K.gguf Q2_K
