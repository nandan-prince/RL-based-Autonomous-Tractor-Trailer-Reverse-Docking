# Notes

Zero-shot tests: 100 episodes per case (seed 700000) on scenarios that no
policy trained on. Methods share the resolved episodes of each case.

- The PPO policies were selected for this test by their results on the
  200-episode baseline; they are not typical seeds.
- NMPC and LQR are rebuilt from the changed vehicle geometry in the trailer
  cases; PPO policies receive no such information.
- NMPC used speed weight 600.
- A first attempt of this evaluation did not start (launch error) and a
  second was interrupted by a session restart before writing output; this
  package is from the complete third run plus one appended run for four
  further policies.
- Used in choosing the shipped preset, so development evidence only.
- 2D kinematic plant only.
