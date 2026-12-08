# Open questions

Each run takes 1-8 s on one CPU thread. Base command: `python3 testbed/wm.py --task push --traj 300 --width 128 --depth 3 --steps 1500 --replan 5 --K 1024 --tag NAME --out runs/ideas.jsonl`.

1. **Does a multi-step loss close the gap?** Add `--roll_k 5` to train on 5-block rollouts: if the cost of committing falls, it was compounding error that one-step training leaves.
2. **More data.** `--traj 1500` with `--steps 4500`: does the 0.22 cost of committing shrink at all, or stay flat as from 30 to 300 trajectories?
3. **Stochastic tasks.** Add noise to the `wind` drift in `testbed/world.py`: the trigger then fires for the true model too, and the right threshold may depend on the noise.
4. **A refining planner.** `--planner cem --iters 4` with `--replan 2`: does a search that keeps its own best plan make warm starts useless and commitment cheaper?
5. **Adaptive threshold.** Set tau from the running mean of the observed one-block error (as AdaReP does) and compare with fixed 0.1 at equal plans per episode.
6. **Ensemble disagreement as the trigger.** `--ens 5` and replan when the models disagree on the next block, before the error is observed.
