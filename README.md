## Portia  

a genus of jumping spiders widely considered the smartest arachnids alive. They plan routes, solve puzzles, and stalk prey strategically. An "intelligent spider" name for an intelligence server is almost too on-the-nose in a good way.

  uv run portia models list      # shows a "MISSING" column now
  uv run portia models prune     # drops any entry whose gguf_path doesn't exist

    {
    "model": "hermes-3-llama-3.1-8b-q6_k",
    "messages": [
      { "role": "system", "content": "You are a terse assistant." },
      { "role": "user", "content": "hello" }
    ],
    "temperature": 0.2,
    "max_tokens": 64,
    "stream": false
  }

  uv run portia pull bartowski/Qwen2.5-Coder-32B-Instruct-GGUF --pattern "*Q4_K_M*"
  uv run portia pull bartowski/Hermes-3-Llama-3.1-8B-GGUF --pattern "*Q6_K*"

  uv run portia serve 