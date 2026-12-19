"""Download only public tokenizer, configuration and safetensors files."""
from huggingface_hub import snapshot_download

for repo in ("sentence-transformers/all-MiniLM-L6-v2",
             "cross-encoder/ms-marco-MiniLM-L-6-v2", "Qwen/Qwen2.5-0.5B-Instruct"):
    print(repo, flush=True)
    snapshot_download(repo, local_dir=".local_models/" + repo.split("/")[-1],
                      token=False, allow_patterns=["config.json", "tokenizer*.json",
                      "vocab.*", "merges.txt", "special_tokens_map.json",
                      "model.safetensors", "generation_config.json"])
