#!/bin/sh
# Run inference with the quantized GGUF model

llama-cli -m ./models/tinyllama-fc.gguf \
  -p "<|system|>\nYou are a tool-use assistant...\n<|tools|>\n[{...}]\n<|user|>\nWeather in Paris?\n<|assistant|>\n" \
  --temp 0.1 --grammar-file /home/mahadev/code/function-calling-fine-tune/grammar.gbnf  -t 1 --n-predict 128 
