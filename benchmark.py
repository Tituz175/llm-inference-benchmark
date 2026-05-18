import time
# from urllib import response
import psutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

start_load = time.time()

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

load_time = time.time() - start_load

prompt = "Explain what artificial intelligence is."

message = [{"role": "user", "content": prompt}]

text = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(text, return_tensors="pt")

start_inference = time.time()

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95
    )

inference_time = time.time() - start_inference 

response = tokenizer.decode(outputs[0], skip_special_tokens=True)

memory_usage = psutil.Process().memory_info().rss / (1024 * 1024)  # in MB

print(f"Model Load Time: {load_time:.2f} seconds")
print(f"Inference Time: {inference_time:.2f} seconds")
print(f"Memory Usage: {memory_usage:.2f} MB")
print(f"Response: {response}")
