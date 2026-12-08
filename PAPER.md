# Committing to a Plan Costs Only When the World Model Is Learned

## Abstract

Model-predictive agents usually replan after every action. Lutter et al. (2021) found that replanning less often lowers reward with learned models, and Cheng et al. (2026) replan adaptively when the state drifts from the cached rollout. We ask what sets the cost of committing to a plan. MLP world models trained on 30, 100 or 300 logged trajectories of two 2D pushing tasks, and the true dynamics, drive a random-shooting planner that replans every 1, 2, 3 or 5 blocks with 64-1,024 sampled plans (320 runs of at most 7.8 s). With learned models, committing to 5 blocks costs 0.22-0.23 success at every data size, although validation loss falls fourfold. With the true model it costs nothing, and at an equal sampling budget fewer, larger searches win (0.91 against 0.84), the reverse of learned models (0.54 against 0.71). Replanning when the observed state misses the model's one-block prediction matches replanning every block (0.76 against 0.75) with 61% of the plans. Reusing the previous plan as a candidate helps the true model by 0.08 and learned models by 0.01.

![](figs/fig1_main.png)

**Figure 1.** (a, b) Planning success against sampled plans per episode (plans per episode times plans per search, 64-1,024) for replanning every 1, 2, 3 and 5 blocks; (a) mean of 6 learned models (2 tasks x 30/100/300 trajectories) with the error trigger as squares, (b) mean of the 2 tasks with the true dynamics. (c) Success lost by replanning every 5 blocks instead of every block, mean of 256 and 1,024 plans per search.

## 1 Introduction

A model-predictive agent plans a sequence of actions, executes the first part and plans again. Replanning after every action, as in Nagabandi et al. (2017) and PETS (Chua et al. 2018), corrects model errors as soon as they show but pays a full search at every step. Lutter et al. (2021) report that lowering the replanning frequency lowers reward with learned dynamics models; action chunking (Zhao et al. 2023) executes several actions open loop on purpose; Remonda et al. (2021) and AdaReP (Cheng et al. 2026) skip replanning while the observed state stays close to the predicted one; and TD-MPC (Hansen et al. 2022) warm-starts each search with the previous plan. These works use one model per task, so it is open whether the cost of committing comes from the model's error, which more data should shrink, or from the planner itself.

We cross the replanning interval with the search size, three data sizes and the true dynamics, in a testbed where a run takes under 8 s. Contributions. (1) Committing to 5 blocks costs a learned model 0.22-0.23 success at 30, 100 and 300 trajectories alike, while validation loss falls fourfold; with the true model it costs nothing. (2) At an equal sampling budget the ranking reverses: learned models want frequent small searches, the true model fewer large ones. (3) A one-block prediction-error trigger with a fixed threshold matches replanning every block with 61% of the plans and lies above the fixed-interval curve in 6 of 6 settings, and a warm start mostly helps the true model.

## 2 Setup

Tasks (`testbed/world.py`): push, where a dot pushes a disk to a goal on a unit table, and wind, where the disk also drifts around the table's centre. The state has 4 numbers; an action is 2 numbers held for 5 simulator steps (one block); an episode has 14 blocks; success means the disk ends within 0.06 of the goal. Both tasks are deterministic. Model (`testbed/wm.py`): an MLP with 3 hidden layers of 128 SiLU units predicting the state change per block, trained with Adam (learning rate 3e-3, cosine decay, batch 256, 1,500 steps) on 30, 100 or 300 logged trajectories of 24 blocks, half smooth random actions and half a noisy scripted expert. The true-dynamics planner scores plans with the simulator. Planner: random shooting over plans of 5 blocks, K = 64, 128, 256, 512 or 1,024 plans per search. Replanning (`--replan r`): execute r blocks of each plan, then search again (r = 1, 2, 3, 5). Error trigger (`--replan 5 --tau x`): as r = 5, but also search again as soon as the observed state differs from the model's one-block prediction by more than x, measured as mean absolute error in units of the data's per-block change; x = 0.1, 0.2, 0.4. Warm start (`--keep_prev 1`, r = 1): the rest of the previous plan, padded with zero actions, joins the K random candidates. Test: 96 episodes per run (standard error about 0.05); 12 arms at K 256 and 1,024 also run on a second disjoint set of 96 episodes, and their reported successes average both sets. In total 320 runs of 0.05-7.8 s, none over 10 s.

## 3 Results

| Method | Source | learned, K 256 | learned, K 1,024 | plans per episode | true, K 256 | true, K 1,024 |
|---|---|---|---|---|---|---|
| 1. Replan every block | Nagabandi et al. 2017 | 0.712 | 0.753 | 14 | 0.841 | 0.893 |
| 2. Replan every 2 blocks | Lutter et al. 2021 | 0.654 | 0.691 | 7 | 0.888 | **0.924** |
| 3. Execute 5-block chunks | Zhao et al. 2023 | 0.477 | 0.535 | 3 | 0.833 | 0.909 |
| 4. Error trigger 0.1 | Cheng et al. 2026 | 0.716 | **0.760** | 8.6 | 0.833 | 0.909 |
| 5. Warm start, replan every block | Hansen et al. 2022 | **0.723** | | 14 | **0.919** | |
| error trigger 0.2 | | 0.678 | 0.735 | 5.6 | 0.833 | 0.909 |

**Table 1.** Planning success, mean of 6 learned models (2 tasks x 30/100/300 trajectories) and of the 2 tasks with the true dynamics; K is the number of plans per search. Plans per episode is for learned models at K 1,024 (warm start at K 256). With the true model the error trigger never fires, so it equals row 3. Bold marks the best in each column.

### 3.1 Committing costs only with a learned model, and more data does not remove the cost

Replanning every 5 blocks instead of every block lowers success by 0.219, 0.234 and 0.227 with 30, 100 and 300 trajectories (mean of 2 tasks and K 256 and 1,024; Figure 1c), although one-block validation loss falls from 0.20 to 0.05 and 5-block rollout error from 1.2-2.5 to 0.5-0.9 over the same range. With the true dynamics the change is -0.004 (+0.04 and 0.00 on push, -0.03 on wind). The planner can therefore commit for 5 blocks without loss; what a learned model needs from frequent replanning is the correction of its own error, and a lower one-block loss does not reduce that need here. At an equal number of sampled plans per episode the two cases rank strategies in opposite order: with learned models, every block at K 256 (3,584 plans) beats every 5 blocks at K 1,024 (3,072 plans), 0.712 against 0.535, while with the true model the order flips, 0.841 against 0.909 (Figure 1a, b). Every 2 blocks at K 1,024 and every block at K 512 (7,168 plans each) reach 0.691 and 0.724 with learned models and 0.924 and 0.875 with the true one.

### 3.2 A prediction-error trigger keeps the benefit of replanning at a fraction of the plans

The trigger replans when the observed state misses the model's one-block prediction. At threshold 0.1 it uses 8.5-8.6 plans per episode instead of 14 and changes success against replanning every block by +0.004 at K 256 and +0.007 at K 1,024 (range -0.036 to +0.073 at K 1,024); it beats replanning every 2 blocks by 0.06-0.07. At threshold 0.2 it uses 5.5-5.6 plans and loses 0.018-0.034. Worse models trigger more: at threshold 0.1 and K 1,024, 9.8 and 11.2 plans per episode with 30 trajectories against 6.8 and 8.1 with 300. Against the fixed-interval curve at the same number of plans (K 1,024, first episode set, linear interpolation), the trigger is higher in 6 of 6 settings at each threshold, by 0.074, 0.079 and 0.103 on average for 0.1, 0.2 and 0.4 (Figure 2). Since both tasks are deterministic, the trigger never fires with the true model.

### 3.3 A warm start mostly helps the true model

Adding the rest of the previous plan to the candidates changes success by +0.011 for learned models at K 256 (range -0.042 to +0.094) and +0.059 at K 64. With the true dynamics it adds +0.021 on push and +0.135 on wind at K 256 (+0.07 and +0.21 at K 64). On wind with the true model, a fresh random search every block also does worse than replanning every 2 blocks (0.703 against 0.781 at K 256, 0.786 against 0.849 at K 1,024): a new random sample can discard a good plan, which commitment and warm starts both prevent.

## 4 Related work

Nagabandi et al. (2017) and PETS (Chua et al. 2018) plan with learned dynamics and replan at every step. Lutter et al. (2021) study design choices of model-predictive agents and report that a lower replanning frequency lowers reward; Lambert et al. (2020) model whole trajectories to reduce compounding error. Action chunking (Zhao et al. 2023) executes predicted action sequences open loop. Remonda et al. (2021) skip replanning while the observed error stays within the expected error, and AdaReP (Cheng et al. 2026) adapts a reuse tolerance from the deviation to the cached rollout and a local sensitivity estimate, and reports large savings in planner queries. TD-MPC (Hansen et al. 2022) warm-starts each search with the previous solution. This starter separates model error from the planner by adding the true dynamics and three data sizes, and finds that the cost of committing does not shrink as validation loss falls.

## 5 Limits and open questions

Two deterministic 2D tasks, one model shape, a random-shooting planner with one iteration, 14-block episodes and one run per setting. Differences below 0.05 in a single setting are within one standard error; the cost of committing (0.22 on average over 12 comparisons) and the equal-budget reversal are larger. With a stochastic task the trigger would also fire for the true model. `direction/IDEAS.md` lists next runs: models trained on multi-block rollouts (`--roll_k`), more training data, a planner that refines its search (`--planner cem`), and a trigger threshold that adapts to the observed error.

## References

- Lutter, M., Hasenclever, L., Byravan, A., Dulac-Arnold, G., Trochim, P., Heess, N., Merel, J., and Tassa, Y. Learning dynamics models for model predictive agents. arXiv:2109.14311, 2021.
- Cheng, Y., Ma, X., Wang, X., Yang, M., Su, R., Liu, H., Chen, X., and Li, S. AdaReP: adaptive re-planning under model mismatch for neural world-model predictive control. arXiv:2606.23079, 2026.
- Nagabandi, A., Kahn, G., Fearing, R. S., and Levine, S. Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning. arXiv:1708.02596, 2017.
- Chua, K., Calandra, R., McAllister, R., and Levine, S. Deep reinforcement learning in a handful of trials using probabilistic dynamics models. arXiv:1805.12114, 2018.
- Zhao, T. Z., Kumar, V., Levine, S., and Finn, C. Learning fine-grained bimanual manipulation with low-cost hardware. arXiv:2304.13705, 2023.
- Hansen, N., Wang, X., and Su, H. Temporal difference learning for model predictive control. arXiv:2203.04955, 2022.
- Remonda, A., Veas, E., and Luzhnica, G. Acting upon imagination: when to trust imagined trajectories in model based reinforcement learning. arXiv:2105.05716, 2021.
- Lambert, N. O., Wilcox, A., Zhang, H., Pister, K. S. J., and Calandra, R. Learning accurate long-term dynamics for model-based reinforcement learning. arXiv:2012.09156, 2020.

## Appendix A: The error trigger in each setting

![](figs/fig2_trigger.png)

**Figure 2.** Success against plans per episode at K 1,024 for each learned model: replanning every 5, 3, 2 and 1 blocks (black line, left to right) and the error trigger at thresholds 0.4, 0.2 and 0.1 (squares).
