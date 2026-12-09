"""Generate and evaluate NMF-conditioned TRIA on AVP and MoisesDB.

The evaluation follows TRIA (ISMIR 2025) sections 4.2, 4.4 and 4.6. The
hi-hat F1 is an additional diagnostic; the paper reports kick and snare F1.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))

AVP_RECORD = "https://zenodo.org/api/records/5036529"
AVP_MD5 = "a40f3f3bc9d5bc0f52ab9aa4c13a907e"
ADTOF_REPO = "thebluescreen/adtof-drums-onnx"
ADTOF_FILE = "adtof_frame_rnn.onnx"
SR = 44100


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=PROJECT / "tria_nmf_k3/best/model.pt")
    p.add_argument("--config", type=Path, default=ROOT / "conf/paper_exp/small_musdb_nmf8.yml",
                   help="Training config; NMF K is read from the checkpoint's adapter weight")
    p.add_argument("--avp-root", type=Path, default=PROJECT / "test1_NMF/AVP_Dataset")
    p.add_argument("--download-avp", action="store_true", help="Download/check AVP from Zenodo")
    p.add_argument("--download-transcriber", action="store_true",
                   help="Download ADTOF Frame-RNN ONNX from Hugging Face")
    p.add_argument("--transcriber", type=Path, help="Use a local ADTOF ONNX file")
    p.add_argument("--moises-drums", type=Path,
                   help="Directory of consolidated MoisesDB drums.wav files, or a drum WAV")
    p.add_argument("--timbre", type=Path, help="One drum timbre WAV (useful for --skip-kad)")
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs/eval_nmf")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-generations", type=int, default=500)
    p.add_argument("--num-f1", type=int, default=250)
    p.add_argument("--num-reference", type=int, default=500)
    p.add_argument("--condition", choices=("Personal", "Fixed", "both"), default="Personal")
    p.add_argument("--skip-f1", action="store_true")
    p.add_argument("--skip-kad", action="store_true")
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--score-only", action="store_true", help="Score an existing output-dir/samples.json without regenerating")
    p.add_argument("--pann-weights", type=Path, help="Pretrained Wavegram-Logmel PANN checkpoint")
    p.add_argument("--clap-weights", type=Path, help="Pretrained LAION-CLAP music checkpoint")
    p.add_argument("--download-kad-weights", action="store_true",
                   help="Download official PANN and LAION-CLAP music checkpoints")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.score_only and args.generate_only:
        p.error("--score-only and --generate-only are mutually exclusive")
    if min(args.num_generations, args.num_reference) < 1 or args.num_f1 < 0:
        p.error("require num-generations >= 1, num-reference >= 1, num-f1 >= 0")
    if not (args.skip_kad or args.generate_only) and min(args.num_generations, args.num_reference) < 2:
        p.error("unbiased KAD requires at least two generations and two references")
    args.num_f1 = min(args.num_f1, args.num_generations)
    if not (args.skip_kad or args.generate_only) and args.moises_drums is None:
        p.error("--moises-drums is required to compute KAD (MoisesDB needs manual download)")
    if not args.score_only and args.moises_drums is None and args.timbre is None:
        p.error("supply --moises-drums or --timbre for timbre conditioning")
    return args


def avp_download(root):
    """Use the Zenodo record's file URL, verify the archive, and extract safely."""
    if list(root.rglob("P*_Improvisation_*.wav")):
        print(f"AVP already present at {root}", flush=True)
        return
    metadata = json.load(urllib.request.urlopen(AVP_RECORD, timeout=30))
    entry = next(f for f in metadata["files"] if f["key"] == "AVP_Dataset.zip")
    root.parent.mkdir(parents=True, exist_ok=True)
    archive = root.parent / "AVP_Dataset.zip"
    if not archive.exists() or _md5(archive) != AVP_MD5:
        with urllib.request.urlopen(entry["links"]["self"], timeout=120) as src, archive.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if _md5(archive) != AVP_MD5:
        raise ValueError("AVP archive MD5 mismatch; remove the damaged download and retry")
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            rel = Path(item.filename)
            if rel.is_absolute() or ".." in rel.parts or item.is_dir() and not rel.parts:
                raise ValueError(f"Unsafe archive member: {item.filename}")
            # Zenodo ZIP may have an AVP_Dataset/ prefix.
            if rel.parts[0] == "AVP_Dataset":
                rel = Path(*rel.parts[1:])
            if not rel.parts:
                continue
            target = root / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    if not list(root.rglob("P*_Improvisation_*.wav")):
        raise ValueError(f"No AVP improvisation WAVs found in extracted {root}")


def _md5(path):
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def avp_pairs(root, condition):
    conditions = ("Personal", "Fixed") if condition == "both" else (condition,)
    pairs = []
    for cond in conditions:
        for wav in sorted((root / cond).glob("Participant_*/P*_Improvisation_*.wav")):
            annotation = wav.with_suffix(".csv")
            if annotation.exists():
                pairs.append((wav, annotation))
    if not pairs:
        raise FileNotFoundError(f"No annotated AVP improvisations in {root}; use --download-avp")
    return pairs


def onset_labels(path, offset=0, duration=4):
    out = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                t = float(row[0]) - offset
            except ValueError:
                continue
            if 0 <= t < duration:
                code = row[1].strip().lower()
                label = {"kd": "kick", "sd": "snare", "hhc": "hihat", "hho": "hihat"}.get(code)
                if label:
                    out[label].append(t)
    return {key: sorted(out[key]) for key in ("kick", "snare", "hihat")}


def drum_files(root):
    if root is None:
        return []
    if root.is_file() and root.suffix.lower() == ".wav":
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob("*.wav") if p.name.lower() == "drums.wav")
    if not files:
        raise FileNotFoundError(f"No consolidated drums.wav in {root}; run scripts/setup/consolidate_moises.py")
    return files


def read_mono_segment(path, offset, seconds):
    import numpy as np
    import soundfile as sf
    import librosa

    with sf.SoundFile(path) as f:
        start = min(int(offset * f.samplerate), f.frames)
        f.seek(start)
        y = f.read(frames=int(seconds * f.samplerate), dtype="float32", always_2d=True).mean(axis=1)
        sr = f.samplerate
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    count = int(seconds * SR)
    return np.pad(y[:count], (0, max(0, count - len(y))))


def random_segment(path, seconds, rng):
    import soundfile as sf
    info = sf.info(path)
    start = rng.uniform(0, max(0, info.duration - seconds))
    return read_mono_segment(path, start, seconds)


def load_model(checkpoint, device):
    import torch
    from tria.model.tria import TRIA
    from tria.pipelines.tokenizer import Tokenizer

    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    k = sd["adapter.weight"].shape[1]
    channels = sd["adapter.weight"].shape[0]
    layers = len([key for key in sd if key.startswith("backbone.layers.") and key.endswith("norm_1.weight")])
    model = TRIA(codebook_size=1024, n_codebooks=9, n_feats=k,
                 n_channels=channels, n_heads=8, n_layers=layers, mult=4,
                 p_dropout=0.2, bias=True, max_len=1000, pos_enc="rope",
                 qk_norm=True, use_sdpa=True, interp="nearest", share_emb=True)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), Tokenizer(name="dac").to(device).eval(), k


def feature_kwargs(config, k):
    import yaml
    cfg = yaml.safe_load(config.read_text())
    keys = ("sample_rate", "n_mels", "window_length", "hop_length", "nmf_max_iter",
            "slow_ma_ms", "post_smooth_ms", "legacy_normalize", "normalize_quantile", "clamp_max")
    kwargs = {key: cfg[f"rhythm_features.{key}"] for key in keys if f"rhythm_features.{key}" in cfg}
    if cfg.get("rhythm_features.representation") != "nmf":
        raise ValueError(f"Expected NMF feature configuration in {config}")
    kwargs.update(representation="nmf", nmf_components=k)
    return kwargs


def generate(model, tokenizer, k, feat_kwargs, rhythm, timbre, device, seed):
    import numpy as np
    import torch
    from audiotools import AudioSignal
    from tria.features import rhythm_features
    from tria.pipelines.tokenizer import TokenSequence

    with torch.inference_mode():
        prompt = AudioSignal(torch.from_numpy(timbre)[None, None, :].to(device), sample_rate=SR)
        gesture = AudioSignal(torch.from_numpy(rhythm)[None, None, :].to(device), sample_rate=SR)
        prefix = tokenizer.encode(prompt).tokens
        seq = tokenizer.encode(gesture)
        frames = seq.tokens.shape[-1]
        feats = rhythm_features(gesture, **feat_kwargs)
        assert feats.shape[1] == k
        feats = torch.nn.functional.interpolate(feats, size=frames, mode=model.interp)
        feats = torch.nn.functional.pad(feats, (prefix.shape[-1], 0))
        tokens = torch.cat([prefix, seq.tokens], -1)
        prefix_frames = prefix.shape[-1]
        mask = torch.arange(tokens.shape[-1], device=device) < prefix_frames
        tokens_mask = mask[None, None, :].expand(1, 9, -1)
        feats_mask = (~mask)[None, :]
        generated = model.inference(
            tokens, feats, tokens_mask, feats_mask, top_p=.85, temp=1.0,
            mask_temp=10.5, iterations=8, guidance_scale=2.0,
            causal_bias=1.0, seed=seed,
        )[..., prefix_frames:]
        audio = tokenizer.decode(TokenSequence(extras=dict(seq.extras), tokens=generated)).audio_data[0, 0]
        return audio.detach().cpu().numpy().astype(np.float32)[:len(rhythm)]


def transcriber_path(args, token):
    if args.transcriber:
        if not args.transcriber.is_file():
            raise FileNotFoundError(args.transcriber)
        return args.transcriber
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=ADTOF_REPO, filename=ADTOF_FILE,
                                token=token, local_files_only=not args.download_transcriber))


def transcriber(model_path, device):
    import onnxruntime as ort
    providers = ort.get_available_providers()
    selected = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" and "CUDAExecutionProvider" in providers else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), providers=selected)


def transcribe(session, audio):
    """Peak pick ADTOF frame activations; 10 ms grid, original class thresholds."""
    import numpy as np
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    scores = session.run(["activations"], {"waveform": np.asarray(audio, dtype=np.float32)[None, :]})[0][0]
    out = {}
    for label, col, threshold in (("kick", 0, .22), ("snare", 1, .24), ("hihat", 3, .22)):
        v = scores[:, col]
        # Approximation of NotePeakPickingProcessor's 100 Hz time windows.
        local = maximum_filter1d(v, size=3)
        baseline = uniform_filter1d(v, size=11)
        peaks = np.flatnonzero((v >= threshold) & (v >= local) & (v >= baseline))
        events = []
        for idx in peaks:
            t = idx * .01
            if not events or t - events[-1] >= .02:
                events.append(t)
            elif v[idx] > v[round(events[-1] / .01)]:
                events[-1] = t
        out[label] = events
    return out


def counts(gt, pred, tolerance):
    """Maximum one-to-one onset matching for sorted time sequences."""
    gt, pred = sorted(gt), sorted(pred)
    i = j = tp = 0
    while i < len(gt) and j < len(pred):
        if pred[j] < gt[i] - tolerance:
            j += 1
        elif pred[j] > gt[i] + tolerance:
            i += 1
        else:
            tp += 1
            i += 1
            j += 1
    return tp, len(pred) - tp, len(gt) - tp


def calculate_f1(rows, session):
    import soundfile as sf
    total = defaultdict(lambda: [0, 0, 0])
    per_clip = defaultdict(list)
    per_file = []
    for row in rows:
        audio, sr = sf.read(row["generated"], dtype="float32")
        if sr != SR:
            raise ValueError(f"Unexpected sample rate: {row['generated']}")
        gt = onset_labels(Path(row["annotation"]), row["offset"], row["duration"])
        pred = transcribe(session, audio)
        sample = {"file": row["generated"], "counts": {}}
        for label in ("kick", "snare", "hihat"):
            for ms in (30, 100):
                key = f"{label}_{ms}ms"
                c = counts(gt[label], pred[label], ms / 1000)
                total[key] = [a+b for a, b in zip(total[key], c)]
                sample["counts"][key] = dict(zip(("tp", "fp", "fn"), c))
                denom = 2*c[0] + c[1] + c[2]
                if denom:
                    per_clip[key].append(2*c[0] / denom)
        per_file.append(sample)
    result = {}
    for key, (tp, fp, fn) in total.items():
        result[key] = {"micro_f1": 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) else None,
                       "mean_clip_f1": sum(per_clip[key])/len(per_clip[key]) if per_clip[key] else None,
                       "tp": tp, "fp": fp, "fn": fn}
    return result, per_file


def main():
    args = cli()
    import numpy as np
    import soundfile as sf
    import torch
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(PROJECT / ".env", override=False)
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if args.download_avp:
        avp_download(args.avp_root)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install a CUDA-enabled PyTorch build on the NVIDIA host.")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    pairs = avp_pairs(args.avp_root, args.condition) if not args.score_only else []
    drums = drum_files(args.moises_drums) if args.moises_drums else ([args.timbre] if args.timbre else [])
    if not (args.skip_kad or args.generate_only):
        if len(drums) < 2:
            raise ValueError("KAD reference requires a MoisesDB drum corpus, not a single timbre WAV")
        from kad_avbench import resolve_weights
        pann_weight, clap_weight = resolve_weights(args, token)
    session = None
    if not (args.skip_f1 or args.generate_only) and args.num_f1:
        try:
            session = transcriber(transcriber_path(args, token), device)
        except Exception as exc:
            raise RuntimeError("ADTOF ONNX unavailable; install onnxruntime and run --download-transcriber") from exc
    output = args.output_dir.resolve()
    generated_dir = output / "generated"
    reference_dir = output / "reference"
    if not args.score_only:
        generated_dir.mkdir(parents=True, exist_ok=True)
    if not (args.skip_kad or args.generate_only):
        reference_dir.mkdir(parents=True, exist_ok=True)
    if args.score_only:
        rows = json.loads((output / "samples.json").read_text())
        for row in rows:
            if not Path(row["generated"]).is_file():
                raise FileNotFoundError(row["generated"])
        k = json.loads((output / "metrics.json").read_text())["nmf_components"]
        print(f"Scoring {len(rows)} existing generations", flush=True)
    else:
        model, tokenizer, k = load_model(args.checkpoint, device)
        feats = feature_kwargs(args.config, k)
        print(f"Loaded NMF K={k} checkpoint on {device}; {len(pairs)} AVP prompts, {len(drums)} drum sources", flush=True)
        rows = []
        for n in range(args.num_generations):
            wav, annotation = pairs[rng.randrange(len(pairs))]
            duration = sf.info(wav).duration
            offset = rng.uniform(0, max(0, duration - 4))
            rhythm = read_mono_segment(wav, offset, min(4.0, duration))
            drum = drums[rng.randrange(len(drums))]
            timbre = random_segment(drum, 2, rng)
            path = generated_dir / f"{n:04d}.wav"
            audio = generate(model, tokenizer, k, feats, rhythm, timbre, device, args.seed+n)
            sf.write(path, audio, SR)
            rows.append({"generated": str(path), "rhythm": str(wav), "annotation": str(annotation),
                         "offset": offset, "duration": len(rhythm)/SR, "timbre": str(drum)})
            if (n + 1) % 10 == 0 or n + 1 == args.num_generations:
                print(f"Generated {n+1}/{args.num_generations}", flush=True)
        (output / "samples.json").write_text(json.dumps(rows, indent=2))

    result = {"checkpoint": str(args.checkpoint), "config": str(args.config), "nmf_components": k,
              "condition": args.condition, "seed": args.seed, "num_generations": len(rows),
              "num_f1": min(args.num_f1, len(rows)), "num_reference": 0,
              "f1": None, "kad": None,
              "notes": "hi-hat F1 extends paper; ADTOF ONNX peak-picking approximates madmom; reproducible but not exact published numbers"}
    if not (args.skip_f1 or args.generate_only) and args.num_f1:
        result["f1"], file_rows = calculate_f1(rows[:args.num_f1], session)
        (output / "f1_per_file.json").write_text(json.dumps(file_rows, indent=2))
        (output / "metrics.json").write_text(json.dumps(result, indent=2))
    if not (args.skip_kad or args.generate_only):
        existing = sorted(reference_dir.glob("*.wav"))
        if args.score_only and len(existing) == args.num_reference:
            print(f"Reusing {len(existing)} MoisesDB references", flush=True)
        else:
            for path in existing:
                path.unlink()
            for n in range(args.num_reference):
                drum = drums[rng.randrange(len(drums))]
                sf.write(reference_dir / f"{n:04d}.wav", random_segment(drum, 4, rng), SR)
        result["num_reference"] = args.num_reference
        from kad_avbench import run_kad
        result["kad"] = run_kad(reference_dir, generated_dir, output, device,
                                pann_weight, clap_weight)
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"Saved outputs and metrics to {output}")


if __name__ == "__main__":
    main()
