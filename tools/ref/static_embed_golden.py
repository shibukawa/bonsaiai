"""Reference token ids and sentence embeddings of a static embedding model (Sentence
Transformers' StaticEmbedding: hotchpotch/bekko-static-embedding-v1), for checking bonsaiai's
WordPiece tokenizer and internal/staticembed.

    python static_embed_golden.py MODEL_DIR \
        internal/tokenizer/testdata/bekko-static-embedding-v1.json internal/staticembed/testdata/golden.json

MODEL_DIR holds the model's tokenizer.json, model.safetensors and modules.json (the repository).
TOKENS.json is [[text, ids], ...]: the tokenizer's ids without special tokens (as StaticEmbedding
reads them), for texts of many languages and for random strings. EMBED.json is [{"text",
"dim", "ids", "embedding"}, ...]: SentenceTransformer.encode with normalize_embeddings, at the
full width and cut to 512 and 128 (truncate_dim). The tests compare with them:

    BONSAIAI_TEST_BEKKO_DIR=MODEL_DIR go test -run WordPieceBekko ./internal/tokenizer/
    BONSAIAI_TEST_BEKKO_DIR=MODEL_DIR go test ./internal/staticembed/

Needs tokenizers, torch and sentence-transformers (5.x).
"""
import argparse
import json
import random

TEXTS = [
    "Sushi is delicious.",
    "Les sushis sont délicieux.",
    "El sushi es delicioso.",
    "寿司很好吃。",
    "寿司はとても美味しいです。東京の築地で食べました！",
    "ガギグゲゴ、パピプペポ、ヴァイオリン",
    "Ｆｕｌｌ－ｗｉｄｔｈ　ＡＢＣ　１２３",
    "Straße, ÆØÅ, İstanbul, ΣΊΣΥΦΟΣ, Ελληνικά",
    "Привет, как дела? Москва — столица России.",
    "مرحبا بالعالم، كيف حالك؟",
    "नमस्ते दुनिया, आप कैसे हैं?",
    "안녕하세요, 세계! 한국어 문장입니다.",
    "สวัสดีครับ ยินดีที่ได้รู้จัก",
    "Tiếng Việt có dấu: Hà Nội, Đà Nẵng.",
    "naïve café résumé coöperate",
    "emoji 🍣🍜😀👍🏽 and symbols ©®™ ½ ∑∫√",
    "e-mail: someone@example.com, URL: https://example.com/a?b=c&d=e#f",
    "  leading and   multiple\tspaces\nnew lines\r\n",
    "control\u0000chars​zero‍width﻿bom­soft",
    "[CLS] [SEP] [UNK] [MASK] are text here",
    "supercalifragilisticexpialidocious antidisestablishmentarianism",
    "a" * 120 + " word longer than a hundred characters",
    "1234567890 3.14159 -42 1,000,000",
    "日本語と English が mixed された文章、そして中文也混在。",
    "",
    "   ",
]

EMBED_TEXTS = [
    "Sushi is delicious.",
    "寿司はとても美味しいです。東京の築地で食べました！",
    "Les sushis sont délicieux.",
    "A short query",
    "Привет, как дела? Москва — столица России.",
    "emoji 🍣🍜😀👍🏽 and symbols ©®™ ½ ∑∫√",
]


def random_texts(n, seed=1):
    rng = random.Random(seed)
    pools = [
        (0x20, 0x7E), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF),
        (0x590, 0x6FF), (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF), (0x2000, 0x206F),
        (0x3000, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0xFF00, 0xFFEF),
        (0x1F300, 0x1FAFF), (0x20000, 0x2A6DF), (0x0, 0x1F),
    ]
    out = []
    for _ in range(n):
        s = []
        for _ in range(rng.randint(1, 40)):
            lo, hi = rng.choice(pools)
            c = rng.randint(lo, hi)
            if 0xD800 <= c <= 0xDFFF:
                continue
            s.append(chr(c))
            if rng.random() < 0.2:
                s.append(" ")
        out.append("".join(s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tokens")
    ap.add_argument("embed")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.model + "/tokenizer.json")
    texts = TEXTS + random_texts(300)
    with open(a.tokens, "w") as f:
        json.dump([[t, tok.encode(t, add_special_tokens=False).ids] for t in texts], f, ensure_ascii=False)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(a.model, device="cpu")
    out = []
    for dim in (None, 512, 128):
        vecs = model.encode(EMBED_TEXTS, normalize_embeddings=True, truncate_dim=dim, convert_to_numpy=True)
        for t, v in zip(EMBED_TEXTS, vecs):
            out.append({"text": t, "dim": len(v), "ids": tok.encode(t, add_special_tokens=False).ids,
                        "embedding": [round(float(x), 7) for x in v]})
    with open(a.embed, "w") as f:
        json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
