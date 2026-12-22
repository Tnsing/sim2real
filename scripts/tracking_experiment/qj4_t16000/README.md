# QJ4-T on G1 MotionDecode

[中文说明](README_zh.md)

The submitted policy is the 16,000-update QJ4-T checkpoint. One ONNX policy handles all 228 motions.

| Split | Body Pos (mm) | Mean progress | Completed |
| --- | ---: | ---: | ---: |
| Locomotion | 22.137311 | 98.91% | 78/80 |
| Manipulation | 19.230846 | 98.53% | 46/48 |
| Ground | 83.213662 | 84.87% | 33/60 |
| Dance | 31.516978 | 83.94% | 28/40 |

The primary Body Pos score is **20.684078 mm**. The evaluator weights motions equally within a split, then averages locomotion and manipulation equally. It stops scoring each failed motion at the upstream termination boundary. Four primary motions ended early. The locomotion root endpoint error is 0.957910 m. Mean Body Pos across all four splits is 39.024699 mm.

## Check the published numbers

From this checkout's root, use Python 3.10 or newer. The audit only needs the standard library and the files in this repository.

```bash
python scripts/tracking_experiment/qj4_t16000/verify.py
```

[The score table](per_motion.csv) identifies each motion by split, zero-based index and file SHA-256. Positions use metres, orientations use radians and progress is a fraction. [The manifest](submission.json) pins dataset revisions, file hashes and split means. The script checks counts, order, termination, progress and means against that manifest. This checks the arithmetic. Independent simulation requires the matching private ONNX and YAML. We publish metrics and verification code only.

## Replay with the matching bundle

Use this checkout, which adds this directory to [the evaluated revision](https://github.com/EGalahad/sim2real/tree/0ea97bb67b5135a1c671bf3ed3ad80fcd32554b7). Activate the upstream simulation environment. We used Python 3.12.3, MuJoCo 3.10.0 and ONNX Runtime CPU 1.23.2 on Linux. Set `DATA` to the directory containing the four frozen splits, `BUNDLE` to the directory with `policy.yaml` and `policy.onnx`, and `RESULTS` to a new output path.

```bash
bash scripts/tracking_experiment/qj4_t16000/replay.sh "$DATA" "$BUNDLE" "$RESULTS"
```

The wrapper checks motion and policy hashes, runs the unmodified G1 CPU evaluator at seed 0 with no initial pause, then compares every score and termination at zero tolerance. For an existing run, use the following command. Report differences across platforms explicitly.

```bash
python scripts/tracking_experiment/qj4_t16000/verify.py \
    --datasets-root "$DATA" --bundle "$BUNDLE" --results "$RESULTS" --atol 0
```

## Method and selection

We trained the actor and dynamics from random initialization using [NDM Gym's SuperMimic framework](https://github.com/Frank-ZY-Dou/ndm-gym/tree/989435e5af6fe465d56224331f0dedaa9306398f). The 50 Hz controller combines ten observation frames, a 64-dimensional reference code and 160 explicit tracking features. A bounded correction for all 29 joints uses bilateral support geometry. We trained it through a frozen dynamics model anchored to measured simulation transitions. At inference, the controller averages direct and mirrored predictions, then blends the result with the base action according to the current and predicted 40 ms gravity-direction errors. The scale comes from the 95th percentile of 32,000 training frames. The correction uses a one-frame reference advance inside the supplied reference window with extrapolation at its boundary.

The training library contains 2,661 segments and 1,225,571 frames from LAFAN1, Xtreme, AMASS, dance, fitness and kung fu. We used training trajectories for fitting and calibration. The public benchmark informed repeated comparisons, failure analysis and checkpoint selection. Related motion content across collections remains possible. These results describe the selected policy on the public splits.

## Compute

One RTX 4090 (24 GB) ran the initial training, resumed training and correction fit. The three job logs span 1,830.215, 853.508 and 32.268 seconds from file creation to last write. The sum is 2,715.991 seconds or **0.754442 GPU hours**. This includes startup, buffer refill and work repeated after resuming from update 12,000. CPU data collection, CPU calibration, evaluation and separate development runs are excluded.
