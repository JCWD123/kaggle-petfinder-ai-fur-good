# Independent Red-Team Review Checklist (`petfinder-ai-fur-good` Hackathon + ML)

Return a clear verdict: `SHIP` or `BLOCK` (with concrete `file:line` P0/P1 findings).

## P0 — Must Block Merge Immediately
1. **Competition Rule & Compliance Safety**
   - Zero live scraping or unauthorized requests to `petfinder.my`?
   - No hardcoded API keys, Kaggle tokens, or secrets committed anywhere in the repo or notebook?
   - All third-party libraries, assets, and pretrained weights open-source license compatible?
2. **ML Integrity & Leakage Guard (Anti-Thin-Wrapper Check)**
   - Are ML models genuinely trained/evaluated on the provided `petfinder-adoption-prediction` dataset using a **rescuer-grouped CV split (`RescuerID`)** with zero train/val leakage?
   - Does `eval/eval_gate.py` pass `SwapGuard` (permuting inputs collapses predictive metric to chance)?
   - Are reported metrics in the Writeup / Web App / Notebook 100% consistent with `experiments/*.json`?
3. **Live Demo Stability & Cost Efficiency**
   - Does the live web app run end-to-end without crashes, broken links, or exposed secrets, with real ML inference (not mocked/hardcoded outputs)?
   - Is there a concrete, realistic hosting + inference cost breakdown proving positive fundraising ROI for resource-constrained shelters?

## P1 — Must Fix Before Merge
4. **Deliverables Completeness**
   - Public Kaggle Notebook reproduces EDA + ML training cleanly end-to-end.
   - Kaggle Writeup stays within the `<= 1,500`-word cap and links live demo, notebook, screenshots, and `<= 3`-min demo video.
5. **Tests & Clean Worktree**
   - Unit/smoke tests in `tests/` pass and `python tools/record.py check` passes cleanly.
