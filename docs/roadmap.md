# Roadmap

Each release has to pass its checks before work on the next one starts.

## v0.1 Baseline

- [x] fake dataset, redactions, colour attack, motion score, audit log, report
- [x] test the WILDTRACK loader on the real files
- [x] neural Re-ID attack with OSNet
- [x] person detection as a utility score

Released after these checks passed: a no-op anonymizer gives leakage of 1, the neural attack clearly beats chance on real raw video, and the same config gives the same numbers twice.

## v0.2 Stronger attacks

- [ ] bigger Re-ID model as a second neural attacker
- [ ] redaction with detected boxes, so missed people count as leaks
- [ ] attackers trained on anonymized output
- [ ] joining tracks across cameras by time and place
- [ ] vision language model that guesses clothing and carried items
- [ ] tracking as a utility score

Release when every attack falls to chance with shuffled ids, and trained attackers are at least as strong as untrained ones.

## v0.3 Synthetic people

- [ ] replace people with generated ones that keep the pose
- [ ] compare keeping a fake identity for a frame, a track or a session

Release when it leaks less than pixelation at the same or better detection score. If it does not, the negative result is published.

## v1.0 Simulator and audit UI

- [ ] CARLA scenes with occlusion, light changes, crowds and rare events
- [ ] check if the simulator ranks methods like real video does
- [ ] UI to compare frames side by side
- [ ] script that rebuilds every table and figure
