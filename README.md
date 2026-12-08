<!-- starter-top:start -->
# Committing to a Plan Costs Only When the World Model Is Learned

**Paper starter** · World models for planning · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** How often should a planner with a learned world model replan, and does the answer change with model quality, search size and an error trigger?

**Result:** Committing to 5-block chunks costs learned models 0.22-0.23 success at 30, 100 and 300 trajectories alike and costs the true model nothing, so at an equal sampling budget learned models want frequent small searches and the true model fewer large ones, while a one-block prediction-error trigger matches replanning every block with 61% of the plans.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/wm-replan-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/wm-replan-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/wm-replan-conf-starter
cd wm-replan-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

## Your first experiment

Each run takes 1-8 s on one CPU thread. Base command: `python3 testbed/wm.py --task push --traj 300 --width 128 --depth 3 --steps 1500 --replan 5 --K 1024 --tag NAME --out runs/ideas.jsonl`.

**Does a multi-step loss close the gap?** Add `--roll_k 5` to train on 5-block rollouts: if the cost of committing falls, it was compounding error that one-step training leaves.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Committing to a Plan Costs Only When the World Model Is Learned".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
A random-shooting planner uses MLP world models trained on 30, 100 or 300 logged trajectories of two 2D pushing tasks, or the true dynamics, and replans every 1, 2, 3 or 5 blocks with 64-1,024 sampled plans per search. Committing to 5-block chunks costs learned models 0.22-0.23 success at every data size, while it costs the true model nothing. At an equal sampling budget, learned models want frequent small searches and the true model fewer large ones. Replanning only when the observed state misses the model's one-block prediction matches replanning every block with 61% of the plans. Paper: `PAPER.pdf` (source `PAPER.md`).

Simple one sentence explanation: a planner with a learned world model must replan often because of the model's own errors, which more data did not fix here, but it can skip replanning whenever the last prediction came true.

| Path | What it is |
|---|---|
| `testbed/world.py` | Small 2D control tasks in numpy (push and wind are used here), scripted experts, test episodes. |
| `testbed/wm.py` | MLP world model predicting the state change per 5-step action block; random-shooting MPC with `--replan` (blocks executed per plan), `--tau` (replan early when the one-block prediction misses by more than tau), `--keep_prev` (warm start with the previous plan), `--K` plans per search; `--planner true_rs` plans with the simulator. One JSON row per run with success, plans per episode and model errors. |
| `runs/new.jsonl` | All 320 runs (0.05-7.8 s). `runs/jobs1.jsonl` is the main grid (224 runs), `runs/jobs2.jsonl` the second test-episode set for 12 arms (96 runs). |
| `runs/summary.json` | Every number in the paper, written by `analysis/summary.py`. |
| `analysis/` | `run_many.py` (runs a job list two at a time), `summary.py`, `figs.py` (Figures 1-2), `make_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published replanning schemes and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (next runs with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns the 12 runs of `grid.jsonl` and checks each success rate. |

```bash
pip install -r requirements.txt
./reproduce.sh                                    # 12 runs, about 20 s
for i in 1 2; do python3 analysis/run_many.py runs/jobs$i.jsonl runs/new.jsonl; done   # all 320 runs, about 10 min
python3 analysis/summary.py && python3 analysis/figs.py
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: 3 x 128 MLP world models (34k parameters) on 4-number states, up to 7,200 logged transitions, 96 test episodes per setting, one CPU thread per run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
