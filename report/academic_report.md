# Action Chunking with MSE Regression and Conditional Flow Matching

Daniel Jimenez

## 1. Introduction

In this project, I trained two imitation-learning policies to control a pusher in PushT. The goal is to move a T-shaped object into a target pose. Imitation learning uses demonstrations as examples of what to do. I wanted to compare a policy that predicts actions directly with one that generates actions through conditional flow matching.

Both policies use action chunking. Each time the policy is called, it produces eight target positions, and the simulator executes those actions in order before asking for another chunk. I used five state values and small neural networks, so this is a state-based experiment rather than a large vision-language-action model. The dataset loader, normalizer, and simulator setup come from the Berkeley starter [1, 2].

## 2. Dataset and preprocessing

An observation contains the pusher's x and y position, the T object's x and y position, and the object's angle. An action has two coordinates: the pusher's next target position in the workspace. It is a position command, not a force or a robot joint command. An action chunk therefore has shape (8, 2), or 16 numbers.

| Split | Episodes | Frames | Valid chunks |
| --- | --- | --- | --- |
| Training | 164 | 20,719 | 19,571 |
| Validation | 42 | 4,931 | 4,637 |
| Total | 206 | 25,650 | 24,208 |

![Figure 1. An expert demonstration, including the pusher trajectory and the starting and target T configurations. Blue is the pusher, gray is the movable T, and green is the target.](../artifacts/final_evaluation/figures/expert_demonstration.png)

## 2. Dataset and preprocessing (continued)

I split the demonstrations by complete episode with seed 42, using approximately 80% for training and 20% for validation. Splitting overlapping windows randomly would let nearby examples from the same demonstration appear in both sets. I only kept windows with eight actions remaining inside one episode. Crossing a boundary would join actions from unrelated simulator resets.

I fitted the observation and action mean and standard deviation on the 20,719 training frames, counting each frame once. Both policies share these statistics. Validation frames do not affect them. A typical minibatch contains observations with shape (128, 5) and action chunks with shape (128, 8, 2). Before a rollout, I normalize each observation. I then denormalize the predicted actions and clip each coordinate to the simulator's [0, 512] action range.

## 3. Part 1 - Direct MSE Regression

The MSE policy is an MLP with three hidden layers of width 128 and ReLU activations. It maps five observation values to 16 normalized action coordinates, which are reshaped into eight actions. The model has 35,856 parameters. It uses a single network forward pass per chunk.

L<sub>MSE</sub> = E<sub>(o,A)</sub> [ (1 / 2K) ‖f<sub>θ</sub>(o) − A‖<super>2</super><sub>F</sub> ],  K = 8

The squared differences are averaged over all 16 action coordinates and then over the minibatch. If similar observations have several valid action chunks, squared-error regression tends toward their conditional mean. This could average different ways of pushing, but it does not mean the MSE policy has to fail. Whether the average is useful depends on the task and the learned behavior.

I trained both policies for 20,000 Adam updates with learning rate 0.0003, batch size 128, and training seed 42. Both processed 2,558,310 examples, including partial minibatches. Training used one CPU thread. Figure 2 shows their own training targets; the two loss scales should not be compared as policy-quality scores.

![Figure 2. Training and held-out demonstration losses over 20,000 updates. MSE predicts action coordinates; flow matching predicts velocities. Both panels use the same demonstration split.](../artifacts/final_evaluation/figures/training_losses.png)

MSE had the higher final simulator score in this experiment, although none of its final episodes succeeded. Its strongest example moved the T close to the target, while its weakest example never received positive reward. Section 5 reports all 30 test conditions instead of judging the policy from one video.

## 4. Part 2 - Conditional Flow Matching

The flow policy learns how to turn random noise into an action chunk, conditioned on the current observation. This follows the flow-matching idea of learning a velocity field [3]. During training, I independently draw Gaussian noise ε with shape (8, 2) and a flow time τ uniformly between zero and one for each example.

ε ∼ N(0, I),   τ ∼ U[0, 1]

A<sub>τ</sub> = (1 − τ)ε + τA,    u = A − ε

The interpolation is a weighted mix of the noise and the expert chunk. At time zero it is exactly noise, and at time one it is exactly the expert chunk. The target u is the change from noise to the expert actions. A numerical check confirms both endpoints and a velocity-target shape of (4, 8, 2) for a four-example batch.

The velocity network concatenates five observation values, 16 noisy action coordinates, and one time value, giving 22 inputs. Three width-128 ReLU layers produce 16 velocity coordinates. This model has 38,032 parameters. It receives the noisy chunk and the observation, but the clean expert chunk is not an extra input at sampling time.

L<sub>FM</sub> = E<sub>o,A,ε,τ</sub> [ (1 / 2K) ‖v<sub>θ</sub>(o, A<sub>τ</sub>, τ) − (A − ε)‖<super>2</super><sub>F</sub> ]

This loss averages squared velocity errors. I used the same optimizer, learning rate, batch size, and update budget as MSE. The right panel of Figure 2 shows the flow losses. A lower raw flow loss cannot be interpreted as a lower action-coordinate error because the targets are different.

Z<sub>0</sub> ∼ N(0, I),   Z<sub>n+1</sub> = Z<sub>n</sub> + (1 / N)v<sub>θ</sub>(o, Z<sub>n</sub>, n/N),   N = 10

At each policy query, I start from fresh noise and take ten forward Euler steps. Each step adds one tenth of the predicted velocity, and the observation stays fixed during this calculation. The final Z is denormalized and clipped before execution. The ten integration steps are network sampling steps; the eight chunk actions are physical simulator commands. They are different quantities.

![Figure 3. Three flow-generated chunks from one common held-out demonstration observation, with expert and MSE references. Different noise produces different outputs; this alone does not show that every chunk is useful.](../artifacts/final_evaluation/figures/flow_sampled_chunks.png)

## 5. Experimental comparison

I kept the demonstration split, normalization, chunk size, hidden layers, optimizer, update count, and training seed matched. The policies differ in their targets and sampling method. Held-out imitation loss was checked every 500 updates, and simulator validation was performed every 2,000 updates on reset seeds 0-49. Flow validation loss used a fixed noise seed of 1729.

Checkpoint selection used the highest validation mean episodic maximum reward. Ties were resolved by lower corresponding imitation loss and then the earlier update. MSE selected update 14,000; flow selected update 16,000. A predetermined extension rule was not triggered, so both training budgets stayed at 20,000 updates. The selected weights and shared normalizer were frozen before final testing.

![Figure 4. Simulator validation score and success rate on reset seeds 0-49. Stars identify the selected checkpoints. These curves were used for selection and are not final-test measurements.](../artifacts/final_evaluation/figures/validation_curves.png)

The final test used the same 30 reset conditions, seeds 1000-1029, for both frozen policies. The policy RNG seed was 42 plus the reset seed. Each episode kept the native 300-action limit, and all 30 paired conditions were retained. Rendering and video encoding were disabled during timed evaluation. After each chunk, the policy receives a new observation; either termination or truncation stops action execution immediately.

R<sub>e</sub> = max<sub>0 ≤ t &lt; T<sub>e</sub></sub> r<sub>e,t</sub>,    Score = (1 / 30) Σ<sub>e=1</sub><super>30</super> R<sub>e</sub>

The score averages the maximum reward reached in each episode. It is not cumulative reward or final-step reward. I report simulator success separately using its success flag. The standard deviation below is the population standard deviation across the 30 reset conditions; it is not a confidence interval.

| Policy | Final mean score | Population SD | Successes | Mean actions |
| --- | --- | --- | --- | --- |
| MSE | 0.379454 | 0.319211 | 0/30 (0%) | 300 |
| Flow matching | 0.277301 | 0.175553 | 0/30 (0%) | 300 |

MSE's mean score was higher by 0.102153. On the paired resets, MSE scored higher in 19 conditions and flow scored higher in 11, with no ties. Both policies had zero successful episodes, and all episodes ended by truncation at 300 actions. These results do not establish statistical significance.

## 5. Experimental comparison (continued)

![Figure 5. Final held-out mean episodic maximum reward, with population standard deviation, and success rate. Error bars describe variation across reset conditions, not confidence intervals. Each bar uses all 30 episodes.](../artifacts/final_evaluation/figures/final_test_comparison.png)

The MSE policy had a higher mean score and more variation across reset conditions. Flow matching had a lower mean score and lower standard deviation, but neither policy was a reliable task solver. The zero success counts are important because a reasonable overlap reward does not guarantee completion.

![Figure 6. The two policies on the same 30 final reset conditions. The lower panel subtracts flow reward from MSE reward. Positive values favor MSE; negative values favor flow.](../artifacts/final_evaluation/figures/final_test_per_seed.png)

The paired comparison shows that the ranking depends on the reset condition. Flow did better in some episodes, even though its overall mean was lower. I did not discard failures or choose a favorable subset. Final test results were not used to change the models, integration steps, seed map, or training budget.

After the complete test, I selected each policy's strongest and weakest episode. All four recordings reproduced the original rewards and outcomes using the frozen models and original seeds. They are visual reproductions, not new independent trials.

## 5. Experimental comparison: rollout behavior

![Figure 7. Frames from the four selected same-seed reproductions. Each row shows the start, middle, and end. The examples were selected from the completed test records, not used for checkpoint selection.](../artifacts/final_evaluation/figures/final_test_rollout_frames.png)

The strongest MSE episode, reset 1010, reached maximum reward 0.996726 and moved the T close to the target, but its simulator success flag remained false. Its weakest example, reset 1001, had reward zero and did not recover after moving the T toward the upper area.

The strongest flow example, reset 1003, reached 0.679541. It achieved partial overlap before the T moved toward the top boundary. The weakest flow example, reset 1007, had reward zero and moved the T away without positive overlap. These are observations from four videos, so they do not prove a general cause of failure.

## 6. Discussion

| Measured CPU cost | MSE | Flow matching |
| --- | --- | --- |
| 20,000 training updates | 40.291 s | 57.414 s |
| Training process, including validation | 91.174 s | 143.125 s |
| Sampling per chunk query | 0.118 ms | 0.876 ms |
| Mean final episode action loop | 0.1297 s | 0.1566 s |
| All 30 unrecorded final episodes | 4.007 s | 4.738 s |

Flow uses ten velocity-network calls per chunk; MSE uses one. These are single local CPU measurements. Update time covers data retrieval and optimization; process time includes validation, setup, saving, and startup. Episode-loop time excludes reset. The 30-episode total includes setup and reset but excludes recording and file writing.

MSE achieved higher mean reward here, but the experiment does not establish why. Possible explanations include model fit, open-loop errors, and flow sampling variability. I did not isolate these factors, so none is a proven cause or evidence that more training would fix the results.

Imitation loss checks predictions at demonstration observations. Simulator reward measures what happens when the policy controls the next state. A small error can matter if it changes a later contact with the T, and the policy may reach unfamiliar states. The two losses also have different targets, so their raw values cannot rank simulator performance.

Different flow outputs do not prove useful actions, specific learned modes, or better completion. High reward also differs from success. Episode-maximum reward keeps credit for good overlap even if the final pose becomes worse. The MSE example near reward one still did not meet the separate simulator success condition.

The main limitations are one training seed, one small architecture, one demonstration split, and one fixed flow-noise map. Thirty resets show variation within this protocol, not across independently trained policies. I cannot claim statistical significance or universal superiority. Neither policy succeeded in the final test.

## 7. Conclusion

I implemented two ways to generate eight-action chunks. MSE was simpler and faster, and it achieved the higher mean score here. Flow matching generated different chunks from fresh noise, but that diversity did not produce better final results. I learned why complete simulator evaluation matters and why success, imitation loss, and reward need to be reported separately.

## References

[1] Berkeley CS 185/285. Assignment 1: Imitation Learning. Deep Reinforcement Learning, Decision Making, and Control, Spring 2026, pp. 1-4.

[2] berkeleydeeprlcourse. homework_spring2026, hw1. 2026. Commit 59e40fc035374fd9b29195a4c3bef02690b515b5. https://github.com/berkeleydeeprlcourse/homework_spring2026/tree/main/hw1. MIT license. I retained data.py and adapted policies, splitting, training, logging, and evaluation.

[3] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow Matching for Generative Modeling. International Conference on Learning Representations (ICLR), 2023.
