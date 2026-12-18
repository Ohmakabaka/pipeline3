# Pipeline Assignment 3

Can a classifier trained on ImageNet recognize human-made stone structures in my field photographs? In [Assignment 2](https://github.com/Ohmakabaka/cs156-portfolio/tree/main/Pipeline2), only 11 of my photos were in the test set. Here I trained and selected both classifiers on ImageNet alone and tested them on all 107 field photographs.

[Open the executed notebook](CS156_Pipeline_Assignment_3.ipynb) · [View the split manifest](split_manifest.csv) · [Browse the results](artifacts/)

![Training on ImageNet, testing on both collections and investigating errors with LIME, occlusion and a center crop](figures/pipeline.png)

## What I found

I fitted logistic regression on frozen DINOv2 and CLIP features. Both models saw the same framing and used a threshold of 0.5.

| Balanced accuracy | ImageNet test (534) | Field photos (107) | Field photos after center crop |
|---|---:|---:|---:|
| DINOv2 ViT-S/14 | 96.83% | 67.94% | 73.98% |
| CLIP ViT-B/32 | 96.83% | 62.35% | 66.08% |

DINOv2 missed 37 of the 62 structures. CLIP missed 15 but called 23 of the 45 negatives positive. On one photograph of a stupa, both models gave positive weight to the structure in their LIME maps. Only CLIP classified the photograph as positive. I checked how the scores changed when I covered the structure and when I covered a similar area of background.

Keeping the central 60% of each axis raised balanced accuracy on the field photos by 6.04 percentage points for DINOv2 and 3.73 for CLIP. Both paired 95% bootstrap intervals include zero. The crop lowered accuracy on ImageNet.

## Check the results

The notebook includes the saved numerical outputs and seven plots. The six panels containing field photographs are omitted from this public copy. Their plotting code remains in the notebook.

| Question | Files |
|---|---|
| How large was the transfer gap? | [Test predictions](artifacts/predictions_test.csv), [metrics](artifacts/evaluation_summary.csv), [bootstrap intervals](artifacts/bootstrap_intervals.csv) |
| Which photos did each model miss? | [Joint outcomes](artifacts/stage3_outcome_counts.csv), [scores](artifacts/stage3_score_profile.csv) |
| How closely did LIME approximate each model? | [Local fits](artifacts/stage5_lime_fit.csv), [superpixel coefficients](artifacts/stage5_lime_coefficients.csv) |
| What happened when I covered the target? | [Hand-drawn boxes](artifacts/stage6_target_boxes.csv), [paired occlusions](artifacts/stage6_occlusion_paired.csv), [summary](artifacts/stage6_occlusion_primary.csv) |
| Which predictions changed after cropping? | [Paired predictions](artifacts/stage7_center_predictions.csv), [crop comparison](artifacts/stage7_primary_comparison.csv) |

To check the full-image balanced accuracies without downloading images or model weights, run this from the repository root with Python and pandas.

~~~python
import pandas as pd

p = pd.read_csv("artifacts/predictions_test.csv")
correct = p.y_pred.eq(p.y_true)
recall = correct.groupby([p.model, p.domain, p.y_true]).mean()
print((100 * recall.unstack("y_true").mean(axis=1)).round(2))
~~~

## Full rerun

I used Python 3.12.4 and Apple MPS. The saved outputs can be read without the original files. A full rerun requires the local data and caches from the earlier assignments.

Clone this repository as `Pipeline3` alongside `Pipeline1` and `assignment2`. On a case-sensitive filesystem, use these exact folder names. From the directory containing all three folders, run:

~~~sh
python -m pip install -r Pipeline3/requirements.txt
python -m jupyter lab Pipeline3/CS156_Pipeline_Assignment_3.ipynb
~~~

Run the cells in order using the same Python environment. The notebook reads these inputs:

- `assignment2/dataset_merged/split_manifest.csv` and the images at its paths relative to `assignment2/`. The [public manifest](split_manifest.csv) contains the 5,442 originals used here. Copy it to that location if rebuilding the dataset. The personal split labels record the earlier assignment. All personal originals enter the external test here.
- `Pipeline1/src/dinov2_features.py` from [Assignment 1](https://github.com/Ohmakabaka/cs156-portfolio/blob/main/Pipeline1/src/dinov2_features.py), the original DINOv2 weights and the cache under `Pipeline1/.cache/dinov2/embeddings/481bf136*/`.
- The local CLIP ViT-B/32 snapshot under `assignment2/.cache/huggingface/hub/` and `assignment2/.cache/personal_clip_emb.npy` for the preprocessing audit. The matched CLIP features are computed on first use.
- `Pipeline3/artifacts/stage6_target_boxes.csv`, included here. Its coordinates are fractions of the image width and height.

The repository excludes raw images, local environments, model weights and feature caches.
