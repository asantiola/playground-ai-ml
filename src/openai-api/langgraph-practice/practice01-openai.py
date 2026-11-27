import openai 
import os

# practice code using openai.OpenAi.chat.completions

openai_base_url = os.environ.get(
    "OPENAI_BASE_URL", 
    "http://host.docker.internal:12434/engines/v1"
)

api_key = os.environ.get(
    "OPENAI_API_KEY",
    "your-default-key"
)

client = openai.OpenAI(
    base_url=openai_base_url,
    api_key=api_key
)

completion = client.chat.completions.create(
    # model="ai/llama3.1:latest", 
    # model="mlx-community/gemma-4-12B-it-qat-6bit",
    model="hf.co/unsloth/gemma-4-12B-it-qat-GGUF:UD-Q4_K_XL",
    messages=[
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Create a short story about a chicken and a cat. Just create the story. No need to provide the analysis or explanation."}
    ],
)

print(completion.choices[0].message.content)
