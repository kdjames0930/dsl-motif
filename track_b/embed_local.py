"""Local sentence-transformers embeddings for Track B dedup, the same model as atom generation (motif-cli-toolkit
config.json: BAAI/bge-base-en-v1.5, normalized). Run with a Python that has sentence-transformers:

echo '{"model": "BAAI/bge-base-en-v1.5", "texts": ["..."]}' | <python> -I track_b/embed_local.py
-> {"model": ..., "revision": "<snapshot hash>", "vectors": [[...], ...]}
"""
import json
import re
import sys


def revision(name):
    """Hugging Face snapshot hash of a cached model, so runs record exactly which weights were used."""
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(name, local_files_only=True)
    except Exception:
        return None
    m = re.search(r'snapshots/([0-9a-f]{40})', path)
    return m.group(1) if m else None


def main():
    req = json.load(sys.stdin)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(req['model'])
    rev = revision(req['model'])
    vectors = model.encode(req['texts'], normalize_embeddings=True).tolist() if req['texts'] else []
    json.dump({'model': req['model'], 'revision': rev, 'vectors': vectors}, sys.stdout)


if __name__ == '__main__':
    main()
