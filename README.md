# Securing EMG Prosthetic Control Against Adversarial Attacks

Prosthetic hands can read muscle signals (surface EMG) and use a neural network to work out which gesture the user wants. This project shows how easily that network can be fooled by tiny changes to the signal, and tests a defense that stops the hand from moving when the network is not confident.

![Accuracy of the undefended model under six attacks](results/figures/base_vulnerability.png)

The undefended model recognises 52 gestures with **96.48%** test accuracy. Under a PGD attack that changes the normalised signal by at most 0.02, accuracy drops to **0.38%**.

## My contribution

This was an M.Tech research project at NIT Patna (2026), led by Pankaj Jangid and supervised by Dr. Suddhasil De. I was a contributor. My work covered:

| Area | What I worked on | Where to find it |
| --- | --- | --- |
| Architecture | Co-designed the Hybrid ECA-Transformer | [`models.py`](emg_defense/models.py) |
| Phase 1 | Base model training and clean evaluation | [`evaluate_base.py`](scripts/evaluate_base.py), [notebook 01, part 1](notebooks/01_base_and_robust_evaluation.ipynb) |
| Phase 2 | Vulnerability assessment: six attacks on the undefended model | [`attacks.py`](emg_defense/attacks.py), [`evaluate_base.py`](scripts/evaluate_base.py) |
| Baselines | 1D-CNN and TCN baseline models | [`models.py`](emg_defense/models.py), [notebook 03](notebooks/03_cnn_tcn_baselines.ipynb) |

The adversarial training and the confidence gate (CCRM) are part of the wider project and are included here so the repository is complete.

## How it works

1. **Preprocess.** Rectify the 16-channel signal, extract its envelope with a 1 Hz low-pass filter, scale each channel to 0-1, and cut it into 200 ms windows with 50% overlap.
2. **Classify.** The Hybrid ECA-Transformer (about 1.04M parameters) predicts one of 52 gestures:
   - six parallel branches, five with different kernel sizes (3 to 11) and one with pooling, to capture patterns at several time scales
   - Efficient Channel Attention (ECA) to weight the most useful channels
   - a Transformer encoder to model the order of events within the window
3. **Attack.** Six attacks try to make the model predict the wrong gesture.
4. **Defend.** The model is retrained on a mix of clean and attacked data. A confidence gate then blocks any movement the model is unsure about.

## Results

All results are for subject 1 of NinaPro DB5 (2,617 test windows), with a maximum perturbation of 0.02.

### Undefended model

| Attack | Accuracy | What it does |
| --- | --- | --- |
| None (clean) | 96.48% | |
| FGSM | 11.39% | One large step along the gradient |
| PGD | 0.38% | Ten small steps along the gradient |
| MIM | 0.88% | PGD with momentum |
| UAP | 32.75% | One noise pattern reused for every window |
| Bandlimited PGD | 38.86% | PGD noise smoothed to look like real interference |
| Replay | 85.67% | Shifts the window in time by 20% |

### Robust model with the confidence gate

| Attack | Movements blocked | Accuracy of allowed movements |
| --- | --- | --- |
| None (clean) | 5.58% | 98.75% |
| FGSM | 95.19% | 99.21% |
| PGD | 93.77% | 90.80% |
| MIM | 95.49% | 89.83% |
| UAP | 94.15% | 100.00% |
| Bandlimited PGD | 17.81% | 89.68% |
| Replay | 20.63% | 95.67% |

![What the gate does with each movement](results/figures/robust_gate_summary.png)

### Baselines

All three models had the same kind of adversarial training and use the same gate.

| Model | Clean: blocked | Clean: accuracy of allowed | PGD: blocked | PGD: accuracy of allowed |
| --- | --- | --- | --- | --- |
| ECA-Transformer | 5.58% | 98.75% | 93.77% | 90.80% |
| 1D-CNN | 7.45% | 95.33% | 55.87% | 60.52% |
| TCN | 6.30% | 93.47% | 26.44% | 42.29% |

## Limitations

- **The gate does most of the defending.** Without it, the robust model scores 7.45% under PGD, and for small perturbations (0.01 or less) it is often weaker than the base model.
- **Blocking is not the same as working.** Under the strongest attacks the hand mostly stops moving. That is safer than a wrong movement, but the user loses control.
- **Stronger attacks get through.** With 50 PGD steps and a perturbation of 0.07, the gate blocks 78.53% of movements and only 9.79% of the allowed ones are correct.
- **The attacks do not target the gate.** They use the model's gradients but do not try to keep its confidence high, so a purpose-built attack could do better.
- **One subject, random split.** Neighbouring windows overlap and can land in both the training and test sets, which can make accuracy look higher than it would be on a new session or person.

## Repository layout

```
emg_defense/     Reusable code: data, models, loss, attacks, training, gate, plots
scripts/         Command-line programs for training and evaluation
notebooks/       The original Kaggle notebooks with their recorded results
results/figures/ Key figures from the notebooks
tests/           Quick checks that run without the dataset
```

## Run it

```bash
pip install -r requirements.txt
pytest -q
```

Download [NinaPro DB5](https://ninapro.hevs.ch/) so that subject 1's `.mat` files are in `data/s1/`. Then:

```bash
# Evaluate the trained models (weights download from Hugging Face)
python scripts/evaluate_base.py --data-dir data
python scripts/evaluate_robust.py --data-dir data
python scripts/attack_sweeps.py --data-dir data

# Train from scratch (up to 500 epochs, a GPU is recommended)
python scripts/train_robust.py --data-dir data
python scripts/train_baselines.py --data-dir data
```

Figures and models are saved in `outputs/`.

### Notes on reproducing the results

- The numbers above come from the recorded notebook runs. The code in `emg_defense/` was reorganised from those notebooks.
- The notebook that trained the undefended base model is not in this repository. Its trained weights are on [Hugging Face](https://huggingface.co/Brad4321/mtech-emg-robust-model).
- The notebooks read the recording files in whatever order the system returned them, while this code sorts them. If the order differs, the train/test split changes, and some test windows may have been seen by the downloaded models during training.
