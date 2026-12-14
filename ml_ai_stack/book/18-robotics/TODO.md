# Part 18: Robotics (planned, not written yet)

> Status: **TODO**. This part is deliberately postponed. It will be written when the owner asks for it.

## Reminder for whoever picks this up (person or AI)

When the owner says "build the robotics part", do this:

1. Ask the owner for these books first (the first two matter most), so the chapters rest on solid sources:
   - *Modern Robotics: Mechanics, Planning, and Control*, Kevin M. Lynch and Frank C. Park (Cambridge University Press, 2017)
   - *Probabilistic Robotics*, Sebastian Thrun, Wolfram Burgard, Dieter Fox (MIT Press, 2005)
   - *Planning Algorithms*, Steven M. LaValle (Cambridge University Press, 2006)
   - *Robotics, Vision and Control*, Peter Corke (Springer, 3rd ed., 2023)
   - *Underactuated Robotics*, Russ Tedrake (MIT course notes, online)
2. Add the chapters below to `tools/roadmap.yaml` under `18-robotics` and remove `planned: true`.
3. Write them to the standard in [CONTRIBUTING.md](../../CONTRIBUTING.md), with simulations that run offline on a laptop CPU.
4. Delete this TODO file when the part is complete.

## Draft outline

| # | Chapter | Track |
| --- | --- | --- |
| 18.1 | What a robot is: sensors, actuators, the sense-plan-act loop | Core |
| 18.2 | Rigid-body motion: rotations, homogeneous transforms, quaternions | Core |
| 18.3 | Forward and inverse kinematics of arms | Core |
| 18.4 | Dynamics and control: PID, LQR | Core |
| 18.5 | State estimation: Kalman and particle filters | Core |
| 18.6 | Localization and SLAM | Deep |
| 18.7 | Motion planning: grids, RRT, PRM, trajectory optimization | Core |
| 18.8 | Robot perception: cameras, depth, point clouds | Deep |
| 18.9 | Robot learning: imitation learning and RL for control | Core |
| 18.10 | Sim-to-real transfer | Deep |
| 18.11 | Embodied foundation models and vision-language-action models | Deep |
| 18.12 | Capstone: a simulated mobile robot that maps and navigates | Core |

Prerequisites: Parts 2 (linear algebra, calculus), 3 (probability), 8 (deep learning), 11 (reinforcement learning).
