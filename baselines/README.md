# Baselines: 5 published ways to decide when to replan

Every row uses `testbed/wm.py` with a 3 x 128 MLP world model (1,500 Adam steps) or the true dynamics (`--planner true_rs`), random shooting over plans of 5 blocks, 14-block episodes and 96 test episodes. Only the replanning rule changes. Success is the mean over 6 learned models (push and wind x 30/100/300 trajectories) and over the 2 tasks with the true dynamics, averaging two disjoint test-episode sets; K is plans per search.

| # | Rule | Source | Flags | learned, K 256 | learned, K 1,024 | true, K 256 | true, K 1,024 |
|---|---|---|---|---|---|---|---|
| 1 | Replan every block | Nagabandi et al. 2017, arXiv:1708.02596 (also PETS, Chua et al. 2018, arXiv:1805.12114) | `--replan 1` | 0.712 | 0.753 | 0.841 | 0.893 |
| 2 | Replan less often, every 2 blocks | Lutter et al. 2021, arXiv:2109.14311 | `--replan 2` | 0.654 | 0.691 | 0.888 | 0.924 |
| 3 | Execute 5-block action chunks | Zhao et al. 2023, arXiv:2304.13705 (ACT) | `--replan 5` | 0.477 | 0.535 | 0.833 | 0.909 |
| 4 | Replan when the state leaves the predicted rollout | Cheng et al. 2026, arXiv:2606.23079 (AdaReP); Remonda et al. 2021, arXiv:2105.05716 | `--replan 5 --tau 0.1` | 0.716 | 0.760 | 0.833 | 0.909 |
| 5 | Warm start with the previous plan | Hansen et al. 2022, arXiv:2203.04955 (TD-MPC) | `--replan 1 --keep_prev 1` | 0.723 | - | 0.919 | - |

Row 4 is a simplified trigger: a fixed threshold on the one-block prediction error, without AdaReP's sensitivity estimate. It uses 8.6 plans per episode instead of 14 at K 1,024 and never fires with the true model, since both tasks are deterministic. The setting this starter recommends for a learned model: replan every block or with the error trigger at 0.1, plus a warm start when K is small; for an accurate model, replan every 2 blocks with a larger K.
