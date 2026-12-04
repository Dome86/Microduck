# Microduck

**From idea to real robot:** my personal reinforcement-learning lab for
[Pollen Robotics' Microduck](https://github.com/pollen-robotics/microduck), a
~25 cm, ~800 g walking biped.

I use this repo to take new behaviours through the whole chain: describe the
idea, build it in simulation, train a policy, and test it on the real duck.
Development happens on a MacBook; training runs on Hugging Face Jobs.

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
| Baseline walking | Reproduce the upstream walking policy end to end | planned | waiting for robot |
| First own behaviour | to be decided | – | – |


## Safety

Policies in this repo are simulation results, not hardware safety
certifications. A policy that looks fine in simulation can still damage the
robot. First real tests are done with the duck secured, on a soft surface, in
short runs.

## License and credits

Software is licensed under Apache-2.0, see [`LICENSE`](LICENSE).

Built on the work of [Pollen Robotics](https://github.com/pollen-robotics),
[mjlab](https://github.com/mujocolab/mjlab) and
[BAM](https://github.com/Rhoban/bam).
