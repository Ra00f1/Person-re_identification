# Person Re-Identification

Given a photo of a person from one camera, find the same person in another camera.

I first built this by hand in Keras for a school project. It overfit badly, so I later went back, worked out why, and rebuilt it in PyTorch. This page covers both versions.

## Results

Given up to 16 frames of someone from camera 1, the fine-tuned model picks the right person out of 150 in camera 2 on the first try **49.9%** of the time, and has them in its top 10 **87.8%** of the time.

![Cumulative match curves](assets/cmc.png)

Tested on iLIDS-VID, averaged over its 10 official splits. Each split has 150 test people who are never seen in training. Rank-k is how often (%) the right person is among the top k matches.

**Up to 16 frames per sequence**

| Method | Rank-1 | Rank-5 | Rank-10 | Rank-20 |
|---|---|---|---|---|
| Random guess | 0.7 | 3.3 | 6.7 | 13.3 |
| Colour histogram | 5.5 | 13.9 | 21.5 | 32.3 |
| ImageNet ResNet-50, untrained | 4.1 | 11.9 | 20.1 | 31.3 |
| Trained, ResNet frozen | 32.4 | 62.0 | 74.6 | 85.6 |
| **Trained, last block fine-tuned** | **49.9** | **80.2** | **87.8** | **93.7** |

**One image per camera**

| Method | Rank-1 | Rank-5 | Rank-10 | Rank-20 |
|---|---|---|---|---|
| Random guess | 0.7 | 3.3 | 6.7 | 13.3 |
| Colour histogram | 2.3 | 10.1 | 17.5 | 27.9 |
| ImageNet ResNet-50, untrained | 2.0 | 9.5 | 14.8 | 23.8 |
| Trained, ResNet frozen | 8.4 | 24.0 | 37.0 | 53.6 |
| **Trained, last block fine-tuned** | **16.8** | **44.5** | **58.7** | **71.5** |

Fine-tuned Rank-1 varies by about 3 points (standard deviation) between splits.

**What the numbers show**

- Averaging frames helps a lot, because a single frame can be blurred or blocked by someone else.
- ImageNet features alone are no better than comparing colours.
- It still overfits. With one image, the fine-tuned model gets 59.9% Rank-1 on the people it trained on and 16.8% on new people. 150 training identities is not many.
- This is a simple image model with averaged frames, not a state-of-the-art video method.

All runs took about an hour and a half on a laptop GTX 1650 Ti.

## How it works

```mermaid
flowchart LR
    A[Person crop] --> B[ResNet-50<br/>ImageNet weights]
    B --> C[Average pooling]
    C --> D[512-d embedding<br/>+ batch norm]
    D --> E[Cosine similarity<br/>against the other camera]
    E --> F[Ranked matches]
```

- **Loss:** batch-hard triplet loss plus identity classification. The positive must come from the other camera, so the model can't match on background.
- **Batches:** 8 people, 2 frames from each camera.
- **Two training modes:** `frozen` trains only the embedding layer, `finetune` also trains the last ResNet block.
- **Scoring:** always the last epoch. No model is picked by its test score.

## Run it

Install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/Ra00f1/Person-re_identification.git
cd Person-re_identification
pip install -r requirements.txt
```

Get [iLIDS-VID](https://xiatian-zhu.github.io/downloads_qmul_iLIDS-VID_ReID_dataset.html) from its authors and put `i-LIDS-VID` and `train-test people splits` in this folder. It has 300 people seen by two cameras. It is for research use only and is not included here.

```bash
python evaluate.py --method hist        # baselines, no training
python evaluate.py --method resnet50
python train.py --mode frozen           # 10 splits, resumes if interrupted
python train.py --mode finetune
python report.py                        # results table and assets/cmc.png
```

Live demo on a webcam or IP camera:

```bash
python live.py --checkpoint checkpoints/finetune_split0.pt
```

## What went wrong the first time

The original version is in [`legacy/`](legacy). It compared pairs of feature maps with a small similarity network, trained for 500 epochs:

| Adam | SGD |
|---|---|
| ![Adam accuracy curve](assets/similarity_adam.png) | ![SGD accuracy curve](assets/similarity_sgd.png) |

Training accuracy reached 100% while validation peaked around 75% and fell to 70%, where guessing gives 50%. These are pair accuracies, so they can't be compared with the Rank-k scores above.

| Problem | Fix |
|---|---|
| Training pairs were generated once and reused every epoch | New random batches and augmentation every step |
| Validation used the same people as training | Official splits with separate people |
| Triplet loss was taken over image height, not the embedding | Average pooling, then distance over the embedding |
| Positives could come from the same camera | Positives always come from the other camera |
| Images were passed as BGR to a model expecting RGB | Converted when loading |
| A later training loop compared every prediction with every label, so it couldn't learn | Similarity network removed, cosine similarity used instead |

## Files

| File | What it does |
|---|---|
| `data.py` | Dataset, official splits, batch sampler |
| `model.py` | Model, augmentation, triplet loss |
| `train.py` | Training and scoring per split |
| `evaluate.py` | Rank-k scoring and baselines |
| `report.py` | Results table and plot |
| `live.py` | Live camera demo |
| `legacy/` | Original Keras version, kept for reference |

## Responsible use

Re-identification can be used to track people without their consent. This code is for learning and is not suitable for real surveillance.
