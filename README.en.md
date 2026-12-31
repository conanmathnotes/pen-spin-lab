# Pen Spin Lab · Conan's Math Notes, EP07

[中文说明](README.md) · [Watch the channel](https://www.youtube.com/@conanmathnotes) · [Shot-by-shot index in Chinese](EPISODE.md) · [Seeds and tables](SEEDS.json)

How can a robotic hand keep spinning a pen after the controller stops observing it? We tested Jiayi Weng's 365-byte Python policy in a CPU MuJoCo simulation of the Unitree Dex5-S. The byte count covers the compact policy and its pose targets. The simulator, robot model, joint controllers and search process sit outside that count.

The policy uses an observation at release to pick where to start in a loop of eight poses. Each pose lasts six 20 ms ticks. Once the loop starts, the policy stops reading the pen's state. The joints still respond to their own position and velocity, and contact forces depend on where the fingers and pen meet.

## Start with one drop

With Git and Python 3.12 installed, run the following commands. They read the saved data using only the Python standard library.

```sh
git clone https://github.com/conanmathnotes/pen-spin-lab.git
cd pen-spin-lab
python -B -X utf8 replay_sample.py start
```

For seed `845239`, both trials begin in pose 7. Starting at tick 36 leaves 120 ms before the first switch. At tick 37, just 100 ms remain. The first run hits the floor at 0.970 s. The second passes the 60 s test with 30.73 effective net turns. Compare [all 48 starts](evidence/phase48.csv) or inspect the [contact times](evidence/phase_pair.json).

## Check the evidence

```sh
python -B -X utf8 episode.py --suite
python -B -X utf8 episode.py --chapter 6
python -B -X utf8 replay_sample.py flight
python -B -X utf8 seed_index.py timing.csv
```

The suite verifies the file manifest, seven detailed audits, the selected examples and the seed index for 115 tables. A successful run ends in `PASS`. Keep assertions enabled. Use `replay_sample.py` without arguments to inspect all 16 examples. These checks reuse stored results. To rerun the physics, follow the setup below.

| Chapter | Question | Data or command |
| --- | --- | --- |
| 1 | How does a starting tick select the first pose? | [Example readings](evidence/example_readings.json) |
| 2 | Can a different start or pen diameter rescue a drop? | [6,144 trials](evidence/phase48.csv) · [Diameters](evidence/diameter.csv) |
| 3 | Does reversing the sequence reverse the spin? | [Reversed from release](evidence/reverse_drop.csv) |
| 4 | What if the poses change faster? | [Timing](evidence/timing.csv) |
| 5 | How many runs reach an hour? | [Survival](evidence/survival.csv) |
| 6 | What keeps the pen spinning after a nudge? | [Feedback](evidence/stability/feedback.csv) · [Free flight and contacts](evidence/stability/flight.csv) |
| 7 | What does the eighth pose do? | [Paired hour trials](evidence/hour78.csv) |
| 8 | Can we use six or five distinct poses? | [Six poses](evidence/six_audit.json) · [Reduced policies](evidence/reduced_summary.json) |
| 9 | What would indefinite stability require? | `python episode.py --chapter 9` |

**Reading the numbers.** The starting rule passed 111 of the first 128 drops at one minute. If we try all 48 starts for each drop and pick a winner afterwards, every drop has at least one successful start. That hindsight result cannot predict which start will work on a new drop. When rerun from release, 84 of the 111 successful drops reached one hour.

The five-pose experiments used eight poses to catch and stabilize the pen before switching to five distinct targets across six time slots. In two separate tests, one of 447 and one of 143 eligible starts reached an hour after the switch. These examples establish feasibility in simulation. They leave the minimum pose count and indefinite stability open. We did not test a physical hand.

## Run the simulation

**Platform check.** All four trials in `measure_examples.py --simulate unitree` matched the archive in the reference Linux environment. Our Windows test passed `start`, `flight` and `reverse`. The separate four-trial check stopped on the first example. For seed `845230` at tick 36, the Windows run produced 30.736340373 effective net turns in 60 s versus 30.740478752 in the archive. Both runs passed the spinning task, but the difference of about 0.00414 turns exceeds the numerical tolerance. Use the reference Linux environment for strict comparisons. The offline suite also works on Windows.

The reference environment uses Linux x86-64, Python 3.12.13, NumPy 2.2.6, MuJoCo 3.15.0, Bash and Git LFS. Some batch scripts require Linux process forking. Use a clean working directory. The upstream policy, evaluator and scene are separate dependencies. Read the [upstream instructions and notices](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree) before proceeding.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout -c core.autocrlf=false https://github.com/Trinkle23897/beating-neural-nets.git upstream
GIT_LFS_SKIP_SMUDGE=1 git -C upstream checkout --detach bbf62bc062c414a93d293769867ca0a9adfae2ae
git -C upstream lfs pull -I unitree/scene.npz
python3.12 -B prepare_unitree.py upstream/unitree
python3.12 -B measure_examples.py --check-inputs unitree
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-lock.txt -r requirements.txt
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python phase48.py --smoke
python replay_sample.py start --simulate
python replay_sample.py flight --simulate
```

The setup script verifies the upstream files and prepares a local, untracked `unitree/` directory with both license notices. The Git version of `eval.py` uses LF. The archived experiment used CRLF. Only those 160 line endings change, and only in the local copy. The two 365-byte policies and the scene stay byte-for-byte identical. Use a fresh checkout if an existing `unitree/` directory or symlink differs.

The input check validates the pinned files before running the upstream code. A Git LFS pointer is too small to serve as the scene. The expected scene size is 4,351,182 bytes. Contact dynamics can amplify small numerical differences across platforms. If results diverge, record the seed, software versions, parameters and first measured discrepancy. The [full experiment guide](README.md) includes the command sequences for the searches, hour runs and optional rendering.

## Credits and license

We thank [Jiayi Weng](https://trinkle23897.github.io/beating-neural-nets/#en-appendix-unitree) for the policy and CPU evaluation environment, and the [Unitree Dex5-S team](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/c94e1e8496f743f469d14475475166b14923747c) for the underlying project. The imitation task and this free-spinning experiment have different objectives.

The [MIT License](LICENSE) covers the original code and accompanying documentation by Conan's Math Notes. The data and figures are provided for checking the results. Upstream code, model assets, the original angle table, videos and channel artwork are outside this license. See the upstream [pen-spinning](https://github.com/Trinkle23897/beating-neural-nets/blob/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree/licenses/pen-spin.txt) and [robot](https://github.com/Trinkle23897/beating-neural-nets/blob/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree/licenses/robot.txt) notices.
