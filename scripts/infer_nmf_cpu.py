"""Generate drums from a rhythm WAV using a trained NMF TRIA checkpoint on CPU.

Run from any directory with a Python environment containing requirements.txt:
    python scripts/infer_nmf_cpu.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from audiotools import AudioSignal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tria.dsp import resample
from tria.features import rhythm_features
from tria.model.tria import TRIA
from tria.pipelines.tokenizer import Tokenizer, TokenSequence


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "tria_nmf_k3/best/model.pt")
    parser.add_argument(
        "--input", type=Path,
        default=ROOT / "test1_NMF/AVP_Dataset/Fixed/Participant_1/P1_Improvisation_Personal.wav",
    )
    parser.add_argument("--timbre", type=Path, default=ROOT / "tria_nmf_test/assets/drums/drums_1.wav")
    parser.add_argument("--output", type=Path, default=ROOT / "tria_nmf_k3/P1_Improvisation_Personal_generated.wav")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-seconds", type=float, default=4.5,
                        help="Rhythm duration per window; at most 4.5 with the 1.5 s timbre prefix")
    args = parser.parse_args()
    if not 0 < args.chunk_seconds <= 4.5:
        parser.error("--chunk-seconds must be in (0, 4.5]")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    model = TRIA(
        codebook_size=1024, n_codebooks=9, n_channels=512, n_feats=3,
        n_heads=8, n_layers=12, mult=4, p_dropout=0.2,
        p_token_dropout=0.0, bias=True, max_len=1000, pos_enc="rope",
        qk_norm=True, use_sdpa=True, interp="nearest", share_emb=True,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.eval()
    tokenizer = Tokenizer(name="dac").to(device).eval()

    rhythm = resample(AudioSignal(str(args.input)).to_mono(), 44_100)
    timbre = resample(AudioSignal(str(args.timbre)).to_mono(), 44_100)
    timbre.audio_data = timbre.audio_data[..., :int(1.5 * 44_100)]
    prefix = tokenizer.encode(timbre).tokens
    prefix_frames = prefix.shape[-1]
    length = rhythm.audio_data.shape[-1]
    chunk_samples = int(args.chunk_seconds * 44_100)
    outputs = []

    for start in range(0, length, chunk_samples):
        stop = min(start + chunk_samples, length)
        clip = AudioSignal(rhythm.audio_data[..., start:stop].clone(), sample_rate=44_100)
        # The NMF fit must be per window, matching training on 6 s samples.
        feats = rhythm_features(
            clip, sample_rate=44_100, representation="nmf", nmf_components=3,
            nmf_max_iter=500, n_mels=80, window_length=1024, hop_length=512,
            slow_ma_ms=None, post_smooth_ms=None, legacy_normalize=True,
            normalize_quantile=0.98, clamp_max=50.0,
        )
        rhythm_seq = tokenizer.encode(clip)
        rhythm_frames = rhythm_seq.tokens.shape[-1]
        tokens = torch.cat((prefix, rhythm_seq.tokens), dim=-1)
        n_frames = tokens.shape[-1]
        feats = torch.nn.functional.interpolate(feats, size=rhythm_frames, mode="nearest")
        full_feats = torch.nn.functional.pad(feats, (prefix_frames, 0))
        tokens_mask = torch.arange(n_frames)[None, None, :] < prefix_frames
        tokens_mask = tokens_mask.expand(1, tokenizer.n_codebooks, -1)
        feats_mask = torch.arange(n_frames)[None, :] >= prefix_frames
        print(f"Generating {start / 44100:.2f}–{stop / 44100:.2f} s on CPU", flush=True)
        generated = model.inference(
            tokens, full_feats, tokens_mask, feats_mask,
            top_p=0.85, top_k=None, temp=1.0, mask_temp=10.5,
            iterations=8, guidance_scale=2.0, causal_bias=1.0,
            seed=args.seed + len(outputs),
        )[..., prefix_frames:]
        sequence = TokenSequence(tokens=generated, extras=rhythm_seq.extras)
        outputs.append(tokenizer.decode(sequence).audio_data[0, 0].cpu())

    audio = torch.cat(outputs).numpy()[:length]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, audio, 44_100)
    print(f"Saved {args.output} ({len(audio) / 44100:.2f} s)")


if __name__ == "__main__":
    main()
