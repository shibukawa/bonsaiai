"""Golden log mel frames, for checking internal/llm/cohereasr's Features.

    python cohere_mel_golden.py OUT.json

Computes the features of transformers' CohereAsrFeatureExtractor (128 mel bins, as Cohere
Transcribe 2.0 and its nano) with its dither off for a 0.4 second chirp, and writes the clip, its
frames (time major) and the number of the clip's frames (attention_mask). Needs transformers
(with cohere_asr), torch and numpy.
"""
import argparse
import json

import numpy as np
from transformers import CohereAsrFeatureExtractor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    a = ap.parse_args()
    rng = np.random.default_rng(5)
    t = np.arange(6403) / 16000
    clip = (0.4 * np.sin(2 * np.pi * (300 + 2000 * t) * t) + 0.05 * rng.standard_normal(len(t))).astype(np.float32)
    fe = CohereAsrFeatureExtractor(feature_size=128, dither=0.0)
    out = fe(clip, sampling_rate=16000, return_tensors="np")
    f = out.input_features[0]  # frames x mels
    json.dump({"samples": clip.tolist(), "frames": f.tolist(), "valid": int(out.attention_mask[0].sum())}, open(a.out, "w"))


if __name__ == "__main__":
    main()
