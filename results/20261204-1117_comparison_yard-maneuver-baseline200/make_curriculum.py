"""Write the yard-maneuver PPO curriculum for one reward variant and seed."""
import sys
from dataclasses import replace
from pathlib import Path
import yaml
from trailer_docking.evaluation.scenarios import Scenario, StartDistribution
variant, seed, target = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
full = Scenario.load(f"configs/scenarios/yard_maneuver_train_{variant}_v1.yaml")
stages = [
    ("straight-in", int(sys.argv[4]) if len(sys.argv) > 4 else 300_000, 0.5, replace(full, name=f"yard-curriculum-{variant}-straight",
        start=StartDistribution((3.0, 8.0), (-0.3, 0.3), (-0.03, 0.03), (0.0, 0.0)), obstacle_layouts=((),))),
    ("offset-approach", 500_000, 0.3, replace(full, name=f"yard-curriculum-{variant}-offset",
        start=StartDistribution((8.0, 18.0), (-2.0, 2.0), (-0.15, 0.15), (-0.03, 0.03)))),
    ("full-yard", 1_200_000, 0.2, replace(full, name=f"yard-curriculum-{variant}-full")),
]
for _, _, _, scenario in stages:
    scenario.build()
config = {
    "specification_id": f"ppo-yard-maneuver-curriculum-{variant}-v1",
    "schema_version": 1,
    "training": dict(total_timesteps=300_000, seed=seed, learning_rate=0.0003, n_steps=2048, batch_size=256, n_epochs=10,
                     gamma=0.995, gae_lambda=0.95, clip_range=0.2, clip_range_vf=None, normalize_advantage=True,
                     entropy_coefficient=0.0, value_coefficient=0.5, max_grad_norm=0.5, target_kl=None, device="cpu",
                     max_episode_steps=1500, checkpoint_interval=50_000, purpose=f"yard-curriculum-{variant}-s{seed}", runs=1,
                     backend="2d", evaluation_episodes=0, evaluation_backends=["2d"], evaluation_seed=100_000, method="ppo"),
    "suite": dict(specification_id="yard-maneuver-suite-v1", schema_version=1, training_seeds=[0, 1, 2],
                  validation=dict(seed=100_000, episodes=30), test=dict(seed=200_000, episodes=100)),
    "stages": [dict(name=n, timesteps=t, minimum_validation_success=g, scenario=s.to_dict()) for n, t, g, s in stages],
}
target.parent.mkdir(parents=True, exist_ok=True)
header = ("# PPO curriculum for the full-size yard maneuver task, reward variant %s.\n"
          "# Stage 1 backs straight in from close range without obstacles, stage 2 adds\n"
          "# moderate offsets and the training obstacle layouts, stage 3 is the full\n"
          "# training distribution. Each stage warm-starts from the previous policy and\n"
          "# advances only through its validation gate. Engineering starting values.\n" % variant.upper())
target.write_text(header + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
print(target)
