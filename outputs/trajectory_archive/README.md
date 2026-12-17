# Etude output trajectories

This archive contains the 67 PyTorch trajectory and replay files from `outputs/` for the review snapshot at source commit `e28f494`. The repository also contains the remaining output files and the ProgressHead checkpoint.

Run these commands at the root of a checkout of `review-artifacts`. The first command checks all 17 archive parts. Extract into a fresh checkout to avoid overwriting existing local trajectory files.

```bash
sha256sum -c outputs/trajectory_archive/archive-parts.sha256
cat outputs/trajectory_archive/outputs-trajectories.tar.zst.part-* | tar --zstd -xf -
sha256sum -c outputs/trajectory_archive/trajectory-files.sha256
```

The archive preserves the original relative paths. The Qwen batch log in the repository has its API-key fingerprint redacted. The Step 3 validation was paused during the hanging-mug run.
