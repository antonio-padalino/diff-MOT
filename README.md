# diff-MOT: Diffusion for Multi-Object Tracking

> 📦 **Archived.** My master's thesis project (MSc in Data Science, University of Trento, 2023), kept as a snapshot. It's an experiment that didn't fully work, and this README says honestly where and why. Not maintained.

## The idea

Graph-based multi-object tracking treats every detection in a short clip as a node and every plausible "same person, later frame" pair as an edge. A network then decides which edges are real, and the surviving edges become trajectories. This project asked whether that edge decision could be made by a **diffusion model**: start from noisy edge labels and denoise them step by step, conditioned on the graph.

- The **graph network** follows the time-aware message passing of *Learning a Neural Solver for Multiple Object Tracking* (Brasó & Leal-Taixé, CVPR 2020), with options for GATv2 and Transformer convolutions. Node features come from a pretrained visual backbone (EfficientNetV2-L by default); edge features from relative box position, size, time gap and distance.
- The **diffusion** part was adapted from the code of *Positional Diffusion* (Giuliari et al.), which is why the history starts with their release commit.
- Clips are cut into sliding sub-tracks (15 frames, linkage window 5, stride 10), and the edges kept in each window are stitched into tracks greedily.

Built together with my university colleague DMMP0.

## What's here

| File | What it does |
|---|---|
| `motclass.py` | MOT17/MOT20 loader: builds a graph per sub-track, edge features and ground-truth labels |
| `preprocess_data.py` | Pre-computes and caches the visual features for every detection |
| `model.py` | Graph network (message-passing layers, edge predictor, time and label embeddings) |
| `diffusion.py` | Diffusion wrapper: noise schedule, training loss, DDPM/DDIM sampling |
| `train.py` | Training loop with periodic validation on held-out sequences |
| `produce_tracker.py` | Runs a saved model over a dataset and writes MOTChallenge-format tracks |
| `eval.py` | Scores those tracks with [TrackEval](https://github.com/JonathonLuiten/TrackEval) (vendored in `TrackEval/`) |
| `tracker_viz.py`, `training_viz.py` | Draw tracks on video; plot training curves |

## Running it

```bash
git clone https://github.com/antonio-padalino/diff-MOT.git
cd diff-MOT
conda env create -f environment.yml && conda activate diffmot
```

Put MOT17 (or MOT20) under `data/` in the standard MOTChallenge layout (`data/MOT17/train/MOT17-02-DPM/{det,gt,img1,seqinfo.ini}`, plus `seqmaps/`). Then:

```bash
python preprocess_data.py --backbone efficientnet_v2_l --split train --detections gt
python train.py                                   # see --help for every option
python produce_tracker.py --model saves/models/<model>.pkl --experiment my-run -v
python eval.py --experiment my-run --seqmap <seqmap>
```

`--apple-silicon` enables CPU fallbacks for operations that MPS doesn't support.

## Results

The tracker output committed in the repo (`TrackEval/data/trackers/mot_challenge/trackers/output/`) scores roughly **HOTA 69, AssA 48.5, IDF1 64.7, about 7.6k ID switches** on MOT17 training data. Two caveats make these look better than they are:

- It used **ground-truth boxes** as detections, so the detection scores (DetA ≈ 98, MOTA ≈ 93) are close to trivial. Only the association numbers (AssA, IDF1, ID switches) say anything about the method.
- They aren't comparable to published MOT17 results, which use public or private detectors and the test split.

## Known issues

I reviewed the code in 2026. These bugs explain most of why the diffusion never really worked:

1. **Training and sampling disagree.** The model is trained to predict the clean labels (`START_X`), but the DDPM sampler treats the output as predicted noise. The focal loss also treats outputs as logits, while sampling treats them as label values.
2. **DDIM sampling crashes**: it calls `_predict_eps_from_xstart`, which doesn't exist.
3. **Sampling never starts from noise.** `noise_weight` defaults to `0`, so every reverse process starts from zeros.
4. **Most of the graph network is never trained.** The extra message-passing layers live in a plain Python list instead of an `nn.ModuleList`, so the optimizer never sees them and they stay at random initial weights.
5. **Edges that skip frames are labelled as negatives.** Labels are `1/gap`, and `one_hot(y.long())` rounds every fraction down to 0, so only consecutive-frame links count as positives. That works against the 5-frame linkage window.
6. **Inference mostly ignores the model.** The tracker reads the "no link" probability with a 0.05 threshold, then applies a sigmoid to that 0/1 result, so no edge is ever dropped and the greedy stitching does most of the work.
7. **Box geometry uses the wrong format.** Boxes are stored as corners (x1, y1, x2, y2), but the edge features read positions 2–3 as width and height.

Smaller ones:
- Gradient clipping runs after the optimizer step, so it has no effect.
- The validation loss has its arguments swapped.
- `epochs < n_vals` divides by zero.
- `produce_tracker.py` hard-codes the window sizes and ignores `--diff-steps`.
- Without `-v` it also scores training sequences.
