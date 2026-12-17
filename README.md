# Explainable Speech Deepfake Detection (CQCC-LCNN + Prosodic Hybrid)

Two-branch speech deepfake (spoof vs. bonafide) countermeasure evaluated on the **ASVspoof 2019 Logical Access (LA)** evaluation split, combining an MFM-LCNN spectral branch on CQCC-style features with an MLP over 22 utterance-level prosodic/voice-quality statistics, plus SHAP and saliency explainability.

## Repository Contents

* **Notebook:** `cqcc_lcnn_experiment_hybrid_reviewed (1).ipynb` — End-to-end environment setup, training, evaluation, and explainability pipeline.
* **Documentation:**
  * `Explainable_Speech_Deepfake_Detection_IEEE_Paper.docx` — IEEE-format project paper.
  * `Explainable_Speech_Deepfake_Detection.pptx` — Project presentation slides.
* **Model & Scaler Artifacts:**
  * `cqcc_lcnn_prosodic_hybrid_best.pt` — Best PyTorch model checkpoint.
  * `prosodic_scaler.npz` — Fitted prosodic feature scaler parameters.
* **Metrics & Logs:**
  * `metrics_2019_eval.json` — ASVspoof 2019 LA evaluation metrics.
  * `eval_eer_by_attack.csv` — Equal Error Rate (EER) breakdown by attack type.
  * `training_history.csv` — Training and validation history across epochs.
* **Explainability & Evaluation Plots/Tables:**
  * `eval_det_curve.png`, `eval_eer_by_attack.png`, `eval_score_distributions.png`, `training_eval_summary.png`
  * `prosodic_feature_distributions.png`, `prosodic_permutation_importance.csv`, `prosodic_permutation_importance.png`
  * `shap_cqcc_coefficient_importance.csv`, `shap_prosodic_global_importance.csv`, `shap_prosodic_global_importance.png`, `shap_prosodic_beeswarm.png`, `shap_prosodic_local_waterfall.png`, `shap_prosodic_per_utterance.csv`, `shap_spectral_summary.png`, `spectral_input_saliency.png`
