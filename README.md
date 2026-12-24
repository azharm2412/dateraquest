# DateraQuest 2.0: Identifying 30 Plant Species from Damaged Photos

Third-place solution for DateraQuest 2.0 (Sumatra Flora Vision Challenge), a machine learning competition held by HMSD Adyatama, Institut Teknologi Sumatera (ITERA) in 2026.

The task was to identify 30 plant species from the ITERA botanical garden. The training photos were mostly clean, but the test photos had been damaged with heavy compression, colour shifts, dark frames, black boxes, rain and fog. Pretrained models and outside data were not allowed, so everything had to be learned from about 3,000 photos.

| | |
|---|---|
| Final result | 3rd place |
| Public leaderboard | 0.88457 macro F1 |
| Our cross-validation score | 0.8689 macro F1 |
| Data | 3,014 training photos, 2,010 test photos, 30 species |

This repository holds our competition notebook. The text inside the notebook is in Indonesian.

![Original training photos, the same photos after our simulator, and real test photos](damage-examples.png)

## What we found in the data

**The test photos were much worse than the training photos.**

| | Training | Test |
|---|---:|---:|
| Median JPEG quality | 91.9 | 21.1 |
| Photos with a dark frame | 4.5% | 53.1% |
| Photos with black boxes | 0.3% | 28.8% |
| Black and white photos | 0% | 10.5% |

About 70% of the test photos were heavily damaged and 30% lightly damaged. We used the same 70/30 mix to score our models during validation.

**The photos came in two groups.** In group A the longest side is over 1,024 pixels. In group B, about 43% of the photos, it is 1,024 pixels or less. Group B turned out to be far harder to classify, and its share varies a lot between species.

## How it works

1. **Copy the damage.** We wrote a simulator that applies 11 kinds of change to the training photos, with JPEG compression last. We tuned it until the results looked statistically close to the test set. For example, 56.5% of heavily damaged copies have a dark frame, compared with 59.5% of the heavily damaged test photos.
2. **Train from scratch.** We trained ResNet-style networks from random weights, first at 224 pixels for 800 epochs, then at 384 pixels for 80 epochs. Groups A and B get their own normalisation layers and output layer, and group B photos are sampled twice as often.
3. **Combine seven models.** Five come from 5-fold cross-validation and two are trained on all the training photos.
4. **Use the photo size.** Some species appear more often at certain photo sizes, so we adjust the predictions slightly. This raised the validation score by about 0.01.

Near-identical photos were kept in the same fold so they could not inflate the validation score. We did not label the test photos or train on them. We did use their overall statistics, and looked at a sample of them, to tune the simulator.

## Results

Macro F1 from 5-fold cross-validation, measured on simulated damage:

| Photos | Macro F1 |
|---|---:|
| Heavy damage | 0.8603 |
| Light damage | 0.8890 |
| **Weighted 70/30 (main score)** | **0.8689** |
| Original, undamaged | 0.9039 |

Accuracy on heavily damaged photos was 97.4% for group A and 69.1% for group B, so most of the remaining errors are in group B.

We tested three other ideas and left them out:

- Self-supervised pretraining (SimCLR) scored lower in an earlier run, 0.7844 against 0.8165 without it.
- Predicting at three image sizes added only 0.0007.
- Matching the expected number of photos per species added at most 0.0017.

## Limitations

- The simulator is close to the real damage but not identical, so the validation score is an estimate.
- We did not measure how much each part of the method contributes on its own.
- The photo size adjustment depends on how this dataset was collected and may not help on other photos.

## Running the notebook

You need the competition data, which is not included here: `train.csv`, `sample_submission.csv`, `class_mapping.csv`, and the `train/` and `test/` folders.

On Kaggle:

1. Upload `notebook.ipynb` and add the competition data as the only input.
2. Set the accelerator to **GPU T4 x2**.
3. For a quick check, set `MODE = "FAST_MODE"`, which takes about 10 minutes. For the full result, keep `MODE = "FULL_MODE"`, which took 9.2 hours.

On your own computer, install the packages with `pip install -r requirements.txt` and set `DATA_DIR` to the data folder. The full run needs an NVIDIA GPU.

The predictions are saved to `submission.csv`. Two full runs on Kaggle gave identical predictions. Getting exactly the same output requires the same GPU type and package versions, which are printed near the end of the notebook.

## Files

| File | Contents |
|---|---|
| `notebook.ipynb` | Data analysis, damage simulator, training, evaluation and submission |
| `requirements.txt` | Python packages used by the notebook |
| `damage-examples.png` | The example photos shown above |

The photos belong to the competition organisers and are shown here only as examples.

## Team

- Azhar Maulana ([GitHub](https://github.com/azharm2412), [portfolio](https://azharm.my.id/))
- Kukuh Agus Hermawan
