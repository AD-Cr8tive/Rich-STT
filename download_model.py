from huggingface_hub import snapshot_download

snapshot_download("Nimruz/Nava-ct2", local_dir="model")
print("Model downloaded to ./model")
