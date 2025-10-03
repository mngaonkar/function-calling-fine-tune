from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, json
m = AutoModelForCausalLM.from_pretrained("out-fc-tinyllama-merged").to("cuda")
t = AutoTokenizer.from_pretrained("out-fc-tinyllama-merged")

prompt = """<|system|>
You are a tool-use assistant...
<|tools|>
[{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}]
<|user|>
Weather in Tokyo?
<|assistant|>
"""

out = m.generate(**t(prompt, return_tensors="pt").to(m.device),
                 max_new_tokens=128, do_sample=False)
print(t.decode(out[0], skip_special_tokens=True))
