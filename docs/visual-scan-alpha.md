# V0.1.1-alpha.1 — Experimental visual candidate discovery

Historical notes for commit `5575e09`. For the current release see [Adaptive Gameplay Vision](adaptive-gameplay-vision.md).

Enable **Experimental gaming visual scan** in Settings. Default off for compatibility with V0.1.0.4 baseline. This uses a tiny 160×90 grayscale analysis proxy, at 0.5/1/2 frames per second (Eco/Balanced/Maximum). Original footage remains the render source. Unusual frame differences relative to the recording baseline propose up to one (Eco) or two (other profiles) non-overlapping review candidates, only in unused moment slots. Speech-sparse recordings no longer have to be skipped when this option is enabled. The scanner cannot understand jokes, game HUD, or static comedic timing, and may flag ordinary action. No external AI API, new model or paid dependency.

Use the same sealed dev dataset and model/profile in two new output folders. Run the existing joke benchmark once without the flag and once with `--visual-scan`. Compare by_kind, recall_at_5, unmatched_ai, wall_s and human review quality. Do not open holdout during tuning. Actual RTX/Windows performance and joke accuracy are unmeasured. This change is experimental; no claim of end-to-end validation.

Limitations: CPU still decodes original video; proxy is transient and not cached. Cancellation is checked between five-minute batches; true silence may still fail existing audio QC. Audio track is required by existing ASR. Visual scores are conservative placeholders, not calibrated comedy scores; existing spoken candidates take priority. Qwen-VL and adaptive deep analysis are subsequent work.
