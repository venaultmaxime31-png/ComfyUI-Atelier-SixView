# Contributing to Atelier SixView

Issues and pull requests in English or French are welcome.

## Report a problem

- Describe the problem and the first preview where it appears. Include the failing node ID for a runtime error.
- List the ComfyUI, frontend, Python and PyTorch versions, OS, GPU and VRAM.
- Include the sheet dimensions, profile direction, affected settings and whether the gray mesh looks correct.
- Remove names, folder paths, keys and personal information from logs. Share only artwork you have permission to publish. ComfyUI previews can embed the entire workflow and prompt as metadata.

## Compare a change

1. Keep the same input, model files and seeds for both runs. Change one variable at a time.
2. Run `python check.py` from the repository folder in your ComfyUI environment.
3. For geometry changes, compare front, profile and rear silhouettes. For texture changes, compare both shoulders, side seams, hands and face under the same lighting.
4. Include elapsed time, peak GPU memory if available and any visible regression. Say which tests you could not run.
5. Keep changes focused. Submit a pull request with a short explanation and reproducible settings. Please leave weights, local paths, private references, caches and generated meshes out of commits.

## Useful first projects

- Add a synthetic regression case for a profile with a shield or large shoulder pad.
- Improve seam repair where clothing overlaps skin.
- Compare a reduced-memory preset against the original high-detail settings.
- Translate the workflow notes without changing socket names or existing node IDs.

Contribute only material you can share under the repository's MIT license.
