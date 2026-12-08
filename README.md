# Microduck

**From idea to real robot:** my personal reinforcement-learning lab for
[Pollen Robotics' Microduck](https://github.com/pollen-robotics/microduck), a
~25 cm, ~800 g walking biped.

I use this repo to take new behaviours through the whole chain: describe the
idea, build it in simulation, train a policy, and test it on the real duck.
Development happens on a MacBook; training runs on Hugging Face Jobs.

<p align="center">
  <img src="docs/images/playdead/run1.gif" width="420" alt="Simulated Microduck tipping backward, landing on its back and lying still with its feet in the air">
</p>

> **Status:** my Microduck is ordered but has not arrived yet. Everything here
> is simulation-only until an experiment is explicitly marked as tested on
> hardware.

This is an independent continuation of
[`pollen-robotics/microduck_rl`](https://github.com/pollen-robotics/microduck_rl),
not an official Pollen Robotics release.

## Goals

- Learn the full sim-to-real workflow on a small, affordable robot.
- Give my duck behaviours of its own instead of only running stock policies.
- Document every experiment so that others can reproduce it, including what
  did not work.

## Workflow

| Step | What happens | Where |
|---|---|---|
| 1. Idea | Define the goal, a measurable success criterion, and what the duck needs to sense | Notes |
| 2. Simulation | Build the task: scene, observations, rewards, domain randomization | MacBook |
| 3. Training | PPO with thousands of parallel ducks in MuJoCo Warp | Hugging Face Jobs |
| 4. Sim check | Watch the policy, export to ONNX, drive it with the keyboard | MacBook |
| 5. Real test | Load the policy on the duck, record, compare with simulation | Real robot |

Most of the time goes into the loop between steps 2 and 4.

## Experiments

| Experiment | Idea | Simulation | Real robot |
|---|---|---|---|
| Baseline walking | Reproduce the upstream walking policy end to end | Done: walks and follows keyboard commands after 3,000 iterations | waiting for robot |
| [Play dead](#play-dead) | On a "BANG" the duck falls over, lies on its back and stays still | Run 1 done: reliable rest pose, the fall is still too fast | waiting for robot |

## Play dead

My first own behaviour. On a trigger the duck falls backward, lies on its back
with its feet in the air, tilts its head to the side, opens its beak a little
and stops moving. Getting up again is left to the upstream StandUp policy.

![Five frames of the fall: standing, tipping backward, landing, resting](docs/images/playdead/run1-fall.png)

### How it is built

The task `Mjlab-PlayDead-Flat-MicroDuck` is a variant of the upstream SitStand
task. It reuses the posture command and the gentle-descent machinery, replaces
the sitting pose with a lying pose, and swaps the "stay upright" rewards for
"lie on the back".

| File | Purpose |
|---|---|
| [`src/mjlab_microduck/tasks/microduck_playdead_env_cfg.py`](src/mjlab_microduck/tasks/microduck_playdead_env_cfg.py) | Task variant: targets, rewards, one-way command, resets, head and beak |
| [`src/mjlab_microduck/tasks/playdead_mdp.py`](src/mjlab_microduck/tasks/playdead_mdp.py) | Own reward functions, kept apart from upstream `mdp.py` |
| [`scripts/find_pose.py`](scripts/find_pose.py) | Drops the duck into a pose and measures height, orientation and joint angles |
| [`tests/test_playdead_cfg.py`](tests/test_playdead_cfg.py) | Config checks that run on CPU |

### Target pose

The pose was set and measured in simulation with `scripts/find_pose.py`, not
estimated.

![Target pose from three angles: on its back, feet up, head tilted, beak slightly open](docs/images/playdead/target-pose.png)

| Quantity | Value |
|---|---|
| Trunk height | 0.045 m |
| Gravity direction in the trunk frame | (-1, 0, 0) |
| Hip pitch (left / right) | -1.5 / +1.5 rad |
| Knees and ankles | 0 rad |
| Head yaw / head roll (offset from home) | 0.5 / 0.3 rad |
| Beak | 0.2 rad open |

### Run 1

1,000 iterations with 4,096 parallel ducks on one RTX PRO 6000 (Hugging Face
Jobs): about 22 minutes of training, roughly 1.20 USD. Measured afterwards
over 16 rollouts from standing:

| Measure | Result | Target |
|---|---|---|
| Ends on its back | 16 of 16 | all |
| Trunk height at rest | 0.045 m | 0.045 m |
| Motionless | from about 2 s after the trigger | yes |
| Hip pitch at rest | 1.41 rad | 1.5 rad |
| Head roll | 0.33 rad | 0.3 rad |
| Head yaw | 0.28 rad | 0.5 rad |
| Beak | 0.15 rad on average, varies between rollouts | 0.2 rad |
| Peak downward trunk speed | 0.57 m/s | reward cap at 0.05 m/s |

The rest pose is reliable. The fall is not gentle yet: the duck tips over in
about 0.4 s instead of lowering itself, and accepts the speed penalty for it.

### Open points

- Soften the landing, or teach a crouch-then-roll descent.
- Bring head yaw and beak closer to their targets.
- Add a trigger key to the simulation script and chain the StandUp policy.
- The policy is trained with constant commands and expects exactly those
  commands at run time.
- Test on the real duck.

## Baseline walking

The upstream task `Mjlab-Velocity-Flat-MicroDuck`, trained unchanged for 3,000
iterations with 4,096 ducks on one RTX PRO 6000: about one hour, roughly
3 USD. The exported policy walks and follows keyboard commands in
`scripts/infer_policy.py`.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.12), a
Hugging Face account with credits for Jobs, and a Weights & Biases account.
Training needs an NVIDIA GPU, so on a Mac it runs remotely.

```bash
git clone https://github.com/Dome86/Microduck
cd Microduck
uv sync

# config tests and a two-iteration smoke test on CPU (no GPU, no logging)
uv run --with pytest pytest tests/test_playdead_cfg.py -q
CUDA_VISIBLE_DEVICES="" WANDB_MODE=disabled uv run train Mjlab-PlayDead-Flat-MicroDuck \
    --env.scene.num-envs 16 --agent.max-iterations 2

# one-time logins
uv run hf auth login
uv run wandb login

# train on Hugging Face Jobs
uv run train Mjlab-PlayDead-Flat-MicroDuck --env.scene.num-envs 4096 \
    --agent.max-iterations 1000 --hf-jobs --timeout 60m --flavor rtx-pro-6000

# watch the latest checkpoint in the browser (http://localhost:8080)
uv run play Mjlab-PlayDead-Flat-MicroDuck \
    --wandb-run-path <entity>/<project>/<run_id> --viewer viser --num-envs 1

# set and measure a pose
uv run mjpython scripts/find_pose.py
```

For the walking baseline, download `exported/policy.onnx` from the run's
checkpoint repo on the Hub and drive it with the keyboard:

```bash
uv run mjpython scripts/infer_policy.py --walking <path>/policy.onnx --new-cmd-obs
```

## Lessons learned

- **Always set `--agent.max-iterations` and `--timeout`.** The walking task
  defaults to 50,000 iterations and the job timeout to 12 hours.
- **Pick the GPU explicitly.** On my first day, jobs on `l4x1` and `a10g-large`
  stayed in the queue for over 40 minutes; `rtx-pro-6000` started within a
  minute and is what the upstream docs use.
- **`--hf-jobs` trains the local working copy,** including uncommitted changes.
- **`infer_policy.py` needs `--new-cmd-obs`** for current walking policies
  (65-D observation).
- **`list-envs` only shows that a task id exists,** not which factory it points
  to. My first registration silently pointed at the SitStand factory.
- **Removing a reward that a curriculum term still references** crashes at
  start-up. `tests/test_playdead_cfg.py` checks for this.
- **Measure targets in simulation.** Heights and joint angles come from
  `scripts/find_pose.py`, as the upstream notes recommend.

## Repository layout

```text
src/mjlab_microduck/     tasks, robot models, actuator model, rewards
scripts/                 export, inference, pose finder, Hugging Face helpers
tests/                   CPU configuration and invariant tests
docs/                    upstream documentation, training notes, images
```

The upstream README with all task and actuator details is kept in
[`docs/UPSTREAM_README.md`](docs/UPSTREAM_README.md). The reward-design
playbook is in [`AGENTS.md`](AGENTS.md), the Hugging Face Jobs guide in
[`scripts/hf/README.md`](scripts/hf/README.md).

## Staying in sync with upstream

Upstream development happens on the `develop` branch.

```bash
git remote add upstream https://github.com/pollen-robotics/microduck_rl.git
git fetch upstream
git merge upstream/develop
```

## Safety

Policies in this repo are simulation results, not hardware safety
certifications. A policy that looks fine in simulation can still damage the
robot. This applies in particular to the play-dead trick, which makes the duck
fall on purpose. First real tests are done with the duck secured, on a soft
surface, in short runs.

## License and credits

Software is licensed under Apache-2.0, see [`LICENSE`](LICENSE). The robot
models are licensed under CC BY-NC-SA 4.0, see
[`LICENSE-MODELS.md`](LICENSE-MODELS.md).

Built on the work of [Pollen Robotics](https://github.com/pollen-robotics),
[mjlab](https://github.com/mujocolab/mjlab) and
[BAM](https://github.com/Rhoban/bam).
