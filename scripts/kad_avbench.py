"""TRIA's PANN/CLAP KAD using models from the vendored AV-Benchmark.

The upstream AV-Benchmark's FD-PANN and text/audio CLAP score are different
metrics. KAD here is the unbiased, Gaussian-kernel MMD squared * 100, with
the median reference-set pairwise distance as bandwidth (KADtk convention).
"""

from pathlib import Path
import sys

AV_BENCH = Path(__file__).resolve().parents[1] / "third_party" / "av-benchmark"
PANN_URL = "https://zenodo.org/records/3987831/files/Wavegram_Logmel_Cnn14_mAP%3D0.439.pth"
CLAP_REPO = "lukewys/laion_clap"
CLAP_FILE = "music_audioset_epoch_15_esc_90.14.pt"


def kad_score(reference, generated):
    """Unbiased MMD squared, scaled by 100; negative finite estimates are valid."""
    import torch

    x = torch.as_tensor(reference, dtype=torch.float64)
    y = torch.as_tensor(generated, dtype=torch.float64, device=x.device)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("KAD expects two (samples, same_embedding_dim) matrices")
    if min(len(x), len(y)) < 2:
        raise ValueError("Unbiased KAD requires at least two samples per set")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("KAD embeddings must be finite")
    bandwidth = torch.median(torch.pdist(x))
    if bandwidth <= 0:
        raise ValueError("Reference embeddings have zero median pairwise distance")
    gamma = 1.0 / (2 * bandwidth.square() + 1e-8)

    def kernel(a, b):
        return torch.exp(-gamma * torch.cdist(a, b).square())

    xx = kernel(x, x)
    yy = kernel(y, y)
    xy = kernel(x, y)
    xx_mean = (xx.sum() - xx.diagonal().sum()) / (len(x) * (len(x) - 1))
    yy_mean = (yy.sum() - yy.diagonal().sum()) / (len(y) * (len(y) - 1))
    return float((100 * (xx_mean + yy_mean - 2 * xy.mean())).item())


def resolve_weights(args, hf_token):
    """Never silently evaluate with random model weights."""
    import shutil
    import urllib.request

    weights_dir = args.output_dir.resolve() / "weights"
    pann = args.pann_weights or weights_dir / "Wavegram_Logmel_Cnn14_mAP=0.439.pth"
    clap = args.clap_weights or weights_dir / CLAP_FILE
    if args.download_kad_weights:
        weights_dir.mkdir(parents=True, exist_ok=True)
        if not pann.is_file():
            if args.pann_weights:
                raise FileNotFoundError(pann)
            with urllib.request.urlopen(PANN_URL, timeout=120) as src, pann.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if not clap.is_file():
            if args.clap_weights:
                raise FileNotFoundError(clap)
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(repo_id=CLAP_REPO, filename=CLAP_FILE, token=hf_token)
            shutil.copyfile(cached, clap)
    for weight in (pann, clap):
        if not weight.is_file() or weight.stat().st_size < 1024:
            raise FileNotFoundError(f"Missing pretrained KAD weights: {weight}; pass --download-kad-weights")
    if not AV_BENCH.is_dir():
        raise FileNotFoundError(f"Clone https://github.com/hkchengrex/av-benchmark into {AV_BENCH}")
    return pann, clap


def _load_wavegram(weight, device):
    import torch

    sys.path.insert(0, str(AV_BENCH))
    from av_bench.panns.models import Wavegram_Logmel_Cnn14

    model = Wavegram_Logmel_Cnn14(sample_rate=32000, window_size=1024, hop_size=320,
                                  mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def _load_clap(weight, device):
    import laion_clap

    model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
    model.load_ckpt(str(weight))
    return model.to(device).eval()


def _audio_batch(paths, sr, device):
    import torch
    import torchaudio

    for path in paths:
        audio, source_sr = torchaudio.load(str(path))
        audio = audio.mean(dim=0)
        if source_sr != sr:
            audio = torchaudio.functional.resample(audio, source_sr, sr)
        yield audio.to(device, dtype=torch.float32)


def _embeddings(paths, model, kind, device):
    """Run one audio at a time; CLAP pads the 4-second excerpt internally."""
    import torch

    sr = 32000 if kind == "pann" else 48000
    vectors = []
    with torch.inference_mode():
        for wav in _audio_batch(paths, sr, device):
            if kind == "pann":
                value = model(wav[None, :])["embedding"]
            else:
                # Match KADtk's 16-bit conversion before CLAP encoding.
                wav = (wav.clamp(-1, 1) * 32767).to(torch.int16).float() / 32767
                value = model.get_audio_embedding_from_data(wav[None, :], use_tensor=True)
            vectors.append(value.reshape(1, -1).detach().cpu())
    return torch.cat(vectors)


def _cached_embeddings(paths, model, kind, device, cache_path, weight):
    import torch

    signature = {"kind": kind, "weight": str(weight.resolve()),
                 "weight_size": weight.stat().st_size,
                 "files": [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]}
    if cache_path.is_file():
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cache.get("signature") == signature:
            return cache["embeddings"]
    vectors = _embeddings(paths, model, kind, device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"signature": signature, "embeddings": vectors}, cache_path)
    return vectors


def run_kad(reference_dir, generated_dir, output, device, pann_weight, clap_weight):
    references = sorted(reference_dir.glob("*.wav"))
    generations = sorted(generated_dir.glob("*.wav"))
    if min(len(references), len(generations)) < 2:
        raise ValueError("KAD requires at least two reference and two generated WAVs")
    results = {}
    for kind, loader, weight in (("pann_wavegram_logmel", _load_wavegram, pann_weight),
                                 ("clap_laion_music", _load_clap, clap_weight)):
        model = loader(weight, device)
        cache = output / "kad_cache"
        ref = _cached_embeddings(references, model, kind, device, cache / f"reference_{kind}.pt", weight)
        pred = _cached_embeddings(generations, model, kind, device, cache / f"generated_{kind}.pt", weight)
        results[kind] = {"score": kad_score(ref, pred), "reference_count": len(ref),
                         "generated_count": len(pred), "weights": str(weight)}
        del model
        if device.type == "cuda":
            import torch
            torch.cuda.empty_cache()
    return results
