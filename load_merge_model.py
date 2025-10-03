from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
from peft import PeftModel

# Load base model and tokenizer
base_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Adjust to your base model
model = AutoModelForCausalLM.from_pretrained(base_model_name)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
config = AutoConfig.from_pretrained(base_model_name)

# Load LoRA weights
peft_model = PeftModel.from_pretrained(model, "out-fc-tinyllama/checkpoint-3")  # Path to LoRA weights

# Merge LoRA weights into base model
merged_model = peft_model.merge_and_unload()

# Save merged model and config
merged_model.save_pretrained("out-fc-tinyllama-merged")
config.save_pretrained("out-fc-tinyllama-merged")
tokenizer.save_pretrained("out-fc-tinyllama-merged")
