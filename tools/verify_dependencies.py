"""Verify exact algorithm dependency files without importing torch or loading weights."""
import hashlib
import importlib.metadata as metadata

EXPECTED = {
    "diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py": "e75e4ce38d38e194edaac818bba99b2115b4bb2bfdbd15ce03a2813b0fe8856c",
    "diffusers/models/transformers/transformer_qwenimage21.py": "3a583a8d70f54d1926b7ce4a9109a098c8d9054d944197820aca29db4e1183e1",
    "diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py": "247672b153f32d48e42d7c28d3fc99e702bc568ac247b9c85d16cf8d2fda1a99",
}

def main():
    dist = metadata.distribution("diffusers")
    if dist.version != "0.43.0":
        raise SystemExit("Expected diffusers==0.43.0")
    for name, expected in EXPECTED.items():
        actual = hashlib.sha256(dist.locate_file(name).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit("Dependency source mismatch: " + name)
        print("verified:", name)

if __name__ == "__main__":
    main()