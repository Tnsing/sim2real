# PartyMimic with learned feedback for G1

[中文说明](README_zh.md)

This experiment uses the public [PartyMimic G1 checkpoint](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9/checkpoints). The parent policy, learned dynamics and physical PD settings stay fixed. The ONNX graph uses the existing SuperMimic observation terms. Ten history frames and a reference window from −1 through +11 produce one 29-joint command. The parent window ends at +10.

1. Simulate 40 excerpts of the G1 LAFAN1 retargets. Fit the reference timing and curvature coefficients on 36. A four-clip calibration check favored smoothing to reduce temporal variation in commands.
2. Collect a second, disjoint time window per clip under the smoothed controller. Fit 64 feedback parameters shared between sides on 32 clips. The remaining eight were used for calibration. The learned correction depends on the tracking error, velocity mismatch, reference velocity and second difference of the reference.
3. At each training step add the measured parent transition minus its prediction to the frozen world model's prediction of an updated action. Backpropagate through nine steps, including the policy's response to the predicted state. Optimize local body distance, posture, continuity and proximity to the parent. Apply fixed attenuation to reduce high-frequency changes. The deployed graph requires no trajectory-specific corrections or simulator state.

Only the LAFAN1 data enters adaptation. The public MotionDecode benchmark was evaluated for the smoothed controller and then for the feedback controller. All trajectories and derived files stay in the experiment directory. Use the respective upstream terms for the [motion data](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset), [parent model](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/THIRD_PARTY_NOTICES.md) and robot assets. LAFAN1 motion data © 2018 Ubisoft Entertainment, CC BY-NC-ND 4.0.

## Reproduce

Use this sim2real checkout on Linux. The tested environment used Python 3.12, PyTorch 2.14.1, NumPy 2.4.4, SciPy 1.17.1, MuJoCo 3.10.0, mjlab 1.6.2, ONNX 1.21.0 and onnxruntime 1.23.2. Use mjhub at `742fb4562803e7e124fcd1ceb73f58c66e382a51` and any4hdmi at `5d0ae1915c904c64f2480a055aa1693523b9e4b4` on PYTHONPATH. The G1 XML repository resolved to `dfa690ab283816a180f66ce892541ad99bf81d7d`. Use a CUDA device for feedback fitting. Rollouts use CPU ONNX inference.

From the repository root, set `PARTYMIMIC` to an absolute checkout of Roboparty/PartyMimic at `b8836053acb2f096477b896dd5231e498f073aa9` and `FEEDBACK_DIR` to a fresh absolute output directory. Place the 40 CSVs from the `g1` folder of lvhaidong/LAFAN1_Retargeting_Dataset at revision `ce1572906efe6157840e8474d5a0d7aa87481e74` in `$FEEDBACK_DIR/lafan1_g1`. Set both variables using `export`. The recipe verifies the parent checkpoint hash. The optional argument `replay` reuses the two sets of local rollouts after a completed collection.

```bash
mkdir -p "$FEEDBACK_DIR/weights"
cp "$PARTYMIMIC/checkpoints/g1_mlp.pt" "$FEEDBACK_DIR/weights/"
bash scripts/tracking_experiment/partymimic_feedback/reproduce.sh
CUDA_VISIBLE_DEVICES="" SIM2REAL_ORT_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python scripts/tracking_experiment/run_motiondecode_eval.py --download \
    --splits locomotion manipulation ground dance \
    --policy "partymimic_feedback=$FEEDBACK_DIR/md_damped/policy.yaml" \
    --output-dir "$FEEDBACK_DIR/evaluation"
```

The final GPU fit used one RTX 4090, batch 256 and 400 updates. The timer for fitting includes loading and the graph warm-up. CPU trajectory generation, CPU temporal calibration, development trials and evaluation are separate. Different numerical environments can produce different hashes or scores. The evaluated artifacts' SHA-256 values are recorded in the leaderboard submission.
