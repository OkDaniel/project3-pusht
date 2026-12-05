# References and attribution

The project adapts the Berkeley CS 185/285 Spring 2026 **Assignment 1: Imitation Learning**, part of *Deep Reinforcement Learning, Decision Making, and Control*.

- Repository: https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/main/hw1
- Organization: berkeleydeeprlcourse (2026).
- Reference commit: `59e40fc035374fd9b29195a4c3bef02690b515b5`.
- License: MIT; original notice in `LICENSE.berkeley`.

The dataset loader and normalizer in `data.py` are unchanged. Policy interfaces and simulator setup follow the starter. The project implements direct MSE and conditional flow policies, a complete-episode split, training-only shared normalization, local logging, checkpoint selection, and separate validation/final evaluation.

References:

1. Berkeley CS 185/285. *Assignment 1: Imitation Learning.* Deep Reinforcement Learning, Decision Making, and Control, Spring 2026, pp. 1-4.
2. berkeleydeeprlcourse. *homework_spring2026, hw1 starter repository.* 2026. Repository and commit above.
3. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. *Flow Matching for Generative Modeling.* International Conference on Learning Representations (ICLR), 2023.
