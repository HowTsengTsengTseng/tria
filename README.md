<div style="text-align: center;">
  <img src="assets/img/tria_logo.svg" alt="TRIA logo" style="width: 50%;">
</div>

# The Rhythm In Anything: Audio-Prompted Drums Generation with Masked Language Modeling

This repository contains training and inference code for the TRIA "anything-to-drums" system proposed in the paper **The Rhythm In Anything: Audio-Prompted Drums Generation with Masked Language Modeling**.

![](https://static.arxiv.org/static/browse/0.3.4/images/icons/favicon-16x16.png) [arXiv Paper: The Rhythm In Anything: Audio-Prompted Drums Generation with Masked Language Modeling
](https://arxiv.org/abs/2509.15625) <br>
📈 [Demo Site](https://therhythminanything.github.io)<br>
⚙ [Model Weights](pretrained/tria/)

## Installation

Clone the repo:

```
git clone https://github.com/interactiveaudiolab/tria
cd tria
pip install -r requirements.txt
```


Grant permissions:
```
chmod -R u+x scripts
```

## Inference

Launch the [Gradio](https://www.gradio.app/) interface:

```
python app.py
```

For the trained NMF K=3 checkpoint, run CPU inference on the AVP example from
the `NMF_tests` directory with the project dependencies installed:

```
cd tria_nmf_test
python scripts/infer_nmf_cpu.py
```

The script uses `../tria_nmf_k3/best/model.pt`, the AVP Participant 1
improvisation as its rhythm input, and `assets/drums/drums_1.wav` as its drum
timbre prompt. It writes `../tria_nmf_k3/P1_Improvisation_Personal_generated.wav`.
Use `--input`, `--timbre`, `--checkpoint`, and `--output` to change the paths.
The 8-second input is generated in windows to fit the model's 6-second context.

### NMF evaluation (AVP F1 and MoisesDB KAD)

Use a Python 3.10 or 3.11 environment on the NVIDIA host with a CUDA-enabled
PyTorch installation. Install `requirements-eval.txt`, and for ADTOF on GPU
install `onnxruntime-gpu` in place of `onnxruntime`. The evaluation code uses
the vendored [AV-Benchmark](https://github.com/hkchengrex/av-benchmark) PANN
Wavegram-Logmel model and LAION-CLAP, with its own KAD implementation. Its
PANN Cnn14 default, FD-PANN and text/audio CLAP score are **not** the TRIA
paper's KAD metrics. No KADtk or TensorFlow installation is needed.

Download [MoisesDB](https://github.com/moises-ai/moises-db) separately and run
`python scripts/setup/consolidate_moises.py` (or provide an existing directory
of `drums.wav` stems). AVP can be downloaded automatically from Zenodo:

```bash
python scripts/eval_nmf.py --checkpoint=../tria_nmf_k3/best/model.pt \
    --avp-root=data/avp/AVP_Dataset --download-avp \
    --download-transcriber --moises-drums=data/moisesdb/moisesdb_v0.1 \
    --download-kad-weights --device=cuda
```

`--avp-root=../test1_NMF/AVP_Dataset` uses the dataset already in this
workspace. Put `HF_TOKEN=...` in `tria_nmf_test/.env` (or export the variable)
for Hugging Face model downloads. The token is never written to the output.
The pretrained PANN weight comes from Zenodo, and the LAION-CLAP music weight
comes from Hugging Face. Offline execution can pass `--pann-weights` and
`--clap-weights` instead of `--download-kad-weights`; random weights are
rejected. The fetched AV-Benchmark snapshot is
`f351b9a6fc6abde746d5f8e1d4c47c883319cb41` (MIT license).
By default the script generates 500 clips with 2 s MoisesDB timbre prompts
and at most 4 s AVP rhythm prompts; it measures F1 on the first 250 and KAD
against 500 independent MoisesDB excerpts. Output WAVs and `metrics.json`
are under `runs/eval_nmf`. For a quick smoke run use:

```bash
python scripts/eval_nmf.py --checkpoint=../tria_nmf_k3/best/model.pt \
    --timbre=assets/drums/drums_1.wav --skip-kad --generate-only \
    --num-generations=1 --device=cpu
```

If scoring fails after generation, rerun with `--score-only --output-dir=...`
and the same dataset/model paths to reuse the saved WAVs and `samples.json`.

F1 includes kick, snare and hi-hat at 30 ms and 100 ms. The paper reports
only kick and snare; hi-hat is a diagnostic extension. The ONNX conversion of
ADTOF Frame-RNN uses an approximate local peak picker here, so these F1 values
and the random sampling scheme are not guaranteed to reproduce the paper's
exact table values. KAD uses pretrained PANN Wavegram-Logmel and CLAP LAION
music embeddings; the Gaussian MMD estimator follows KADtk's reference-only
median bandwidth and 100× scaling. Audio conversion, 4-second excerpts,
model versions, and sampling can still differ from the published experiment.
Unbiased KAD can be slightly negative. Embeddings are cached under
`runs/eval_nmf/kad_cache` and invalidated when input file metadata changes.

## Training

### Download Datasets

__Base Configuration (`26G`)__: the TRIA models discussed in our [paper](https://arxiv.org/abs/2509.15625) were trained on a subset of the [MusDB-HQ](https://sigsep.github.io/datasets/musdb.html) dataset, totalling roughly 8 hours of drum data. To download this data, run:

```
./scripts/download/download_data.sh <DATA_DIR>
python scripts/setup/create_manifests.py
```

where `<DATA_DIR>` is the directory in which you want to store data. At this point, you should be ready to [train](#single-gpu-training) TRIA from scratch!

__Additional Augmentations (`88G`)__: to enable additional noise and reverb augmentations on source audio for robust rhythm feature extraction, you can download room impulse response and background noise data:

```
./scripts/download/download_extra_augs.sh
python scripts/setup/create_extra_aug_manifests.py
```

__Additional High-Quality Drum Data (`190G`)__: to obtain additional high-quality isolated drum data, you can download the [MoisesDB](https://music.ai/research/#datasets) dataset via the Moises.ai website; you will be prompted to fill out a form to access the dataset. Once you have downloaded the dataset and extracted it to your `<DATA_DIR>`, run:

```
python scripts/setup/consolidate_moises.py
python scripts/setup/create_moises_manifests.py
```

__Additional Drum Loops (`11G`)__: to obtain additional drum loops and improve the timbral diversity of training data, you can download the [FreeSound Loop Dataset](https://arxiv.org/abs/2008.11507). Filtering to remove short (<4s) and non-drum recordings results in a dataset of roughly 1800 loops spanning 7 hours. To download and prepare the dataset, run:

```
./scripts/download/download_loops.py.sh
python scripts/setup/create_loops_manifests.py
```

__Large-Scale Low-Quality Drum Data__: another way to scale drum data is to run a pre-trained source separation model on a large corpus of musical mixtures such as the [MTG-Jamendo](https://mtg.github.io/mtg-jamendo-dataset/) dataset (`152G`). In our experiments, training on [HDEMUCS](https://docs.pytorch.org/audio/stable/tutorials/hybrid_demucs_tutorial.html)-separated drum stems resulted in low-quality generations due to the prevalence of separation artifacts. However, it may still be possible to leverage such noisy data data by using it to train only "early" generation steps (e.g. coarse RVQ codebooks for masked language modeling).


### Configuration


We provide configuration files for the five TRIA variants evaluated in our paper in the `conf/paper_exp/` directory, with `small_musdb_2b.yml` corresponding to the "main" TRIA system evaluated in the paper.

We use [`argbind`](https://github.com/pseeth/argbind) for training configuration. Once you've downloaded data and created manifests, training/validation datasets can be modified by providing paths in the relevant portions of the config file:

```
train/StemDataset.sources:
  - manifests/moisesdb/train.csv

val/StemDataset.sources:
  - manifests/moisesdb/val.csv
```

as can noise and impulse response sources for data augmentation:

```
train/build_transform.names: [
  ...
  "RoomImpulseResponse",
  "BackgroundNoise",
]

...

RoomImpulseResponse.drr: [uniform, 0.0, 30.0]
RoomImpulseResponse.sources:
  - manifests/rir_real/train.csv

BackgroundNoise.snr: [uniform, 10.0, 30.0]
BackgroundNoise.sources:
  - manifests/noise_room/train.csv
```



### Single-GPU Training

One you have downloaded your chosen datasets, you can train on a single GPU with:

```
export CUDA_VISIBLE_DEVICES=0
python scripts/train.py --args.load conf/paper_exp/small_musdb_2b.yml
```

### NMF Training

To train with NMF activation features (K=8) in place of the frequency bands, use:

```
python scripts/train.py --args.load conf/paper_exp/small_musdb_nmf8.yml
```

NMF features remain continuous after normalization; the 33-level quantization
is used only for frequency-band features.

For a different K, set `rhythm_features.nmf_components` and `TRIA.n_feats` to the
same value in that config. The config sets scikit-learn NMF `max_iter` to 500.
Each audio example is factorized independently on the CPU at training and
inference time, so this adds feature-extraction cost; the NMF components are
ordered by their spectral centroid to make channel order more consistent.
Use the same NMF settings when extracting prompts for the trained model.

NMF activations are cached in each training process for identical mel inputs.
`rhythm_features.nmf_cache_max_items` limits the entries in each of the train,
validation, and sample caches (set it to 0 to disable caching). The validation
excerpts repeat across evaluations and can reuse their NMF results. Training
uses randomized rhythm augmentations, so most augmented inputs are distinct and
must still be factorized; the cache does not remove that training cost.

To train K=3, 5, and 7 sequentially (one full 120,000-iteration run per K), run:

```
bash scripts/train_nmf_k_sweep.sh
```

Each run saves its config and checkpoints under `runs/nmf_k3/`, `runs/nmf_k5/`,
or `runs/nmf_k7/`. The latest model is at `runs/nmf_kK/latest/model.pt`.
The script uses the active `python` environment and respects `CUDA_VISIBLE_DEVICES`.

### Multi-GPU Training

You can train on multiple GPUs (e.g. 2) with:

```
export CUDA_VISIBLE_DEVICES=0,1
torchrun --nproc_per_node gpu scripts/train.py --args.load conf/paper_exp/small_musdb_2b.yml
```

### Distillation

We provide a [script](scripts/distill.py) (and corresponding [example configuration file](conf/distill/distill_tiny_musdb_moises_fsl_2b.yml)) to distill TRIA into a smaller model:
```
torchrun --nproc_per_node gpu scripts/distill.py --args.load conf/distill_tiny_musdb_moises_fsl_2b.yml
```

## Licenses

The training and inference code in this repository are licensed under the [MIT License](LICENSE) with the exception of the transforms in `tria/transforms/dasp/` adapted from [DASP-PyTorch](https://github.com/csteinmetz1/dasp-pytorch); this module is licensed under the original [Apache 2.0 license](tria/transforms/dasp/LICENSE), was not used for experiments presented in the paper, and can be easily removed. The pretrained model weights are obtained from data licensed under [Creative Commons Attribution-NonCommercial-ShareAlike (CC BY-NC-SA)](https://creativecommons.org/licenses/by-nc-sa/4.0/) and are therefore released under the same license.


## Model Versions

This repository is an open-source reimplementation of the TRIA system described in [our paper](https://arxiv.org/abs/2509.15625), and as a result models trained using this repository may differ from those presented in the paper and supplementary materials. During the re-implementation process, we found that minor differences in random seeding, data augmentation, and dataset split can affect model performance in the small-data regime explored in the paper. Anecdotally, we find that __scaling training data reliably improves performance, with models exhibiting much stronger timbre adherence and reduced sensitivity to inference parameter configurations__.

Therefore:
* If you want a TRIA model trained on licensed, publicly available data (i.e. MusDB, MoisesDB, and FreeSound Loops), we recommend using the [default configuration](conf/small_musdb_moises_fsl_2b.yml).
* If you want to explore the settings discussed in the TRIA paper, we provide [matching configurations](conf/paper_exp/).
* If you have access to large-scale high-quality licensed drum data, we recommend re-training TRIA on that data.


## 📝 To-Do:
* Add remaining configs/weights for ablations and offload weights from repo
* Add support for additional discrete and continuous tokenizers; currently, only [DAC](https://github.com/descriptinc/descript-audio-codec) is supported, as the code and weights are MIT-licensed
* Switch rhythm features from perceptual loudness to energy normalization to match original TRIA
* Allow training on variable feature sparsity / quantization, akin to [Sketch2Sound](https://arxiv.org/abs/2412.08550), to allow for inference-time control over conditioning granularity
* Additional learning rate schedules (currently using DAC exponential decay schedule)

## Citation

```
@inproceedings{tria2025,
    author = {Patrick O'Reilly and Julia Barnett and Hugo Flores Garcia and Annie Chu and Nathan Pruyne and Prem Seetharaman and Bryan Pardo},
    title = {The Rhythm In Anything: Audio-Prompted Drums Generation with Masked Language Modeling},
    booktitle = {International Society for Music Information Retrieval Conference (ISMIR)},
    year = {2025},
}
```
