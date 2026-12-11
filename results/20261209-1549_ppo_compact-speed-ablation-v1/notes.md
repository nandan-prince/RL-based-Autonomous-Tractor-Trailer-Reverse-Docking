# Interrupted run (not a result)

The paired 12-policy speed ablation (`ppo_compact_speed_ablation_v1.yaml`,
commit 6fa917e) was launched on 2026-12-09 at 15:49 and stopped by the
operator during the first policy (`straight_fixed_reverse_seed0`, about
1.21 of 2 million steps) because the handoff was replaced by the
single mixed-route policy protocol (commit 5542791). No policy finished and
no held-out evaluation ran. The process was killed, so the runner could not
write its own incomplete status; `status: interrupted` in the manifest was
set by hand afterwards (the nested per-run status still reads `running`).
Checkpoints up to step 1,200,000 are kept under `artifacts/` on the training
machine. Do not cite any number from this directory.
