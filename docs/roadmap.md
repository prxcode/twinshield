# Roadmap

Each release has to pass its checks before work on the next one starts.

## v0.1 Baseline

- [x] fake dataset, redactions, colour attack, motion score, audit log, report
- [x] test the WILDTRACK loader on the real files
- [x] neural Re-ID attack with OSNet
- [x] person detection as a utility score

Released after these checks passed: a no-op anonymizer gives leakage of 1, the neural attack clearly beats chance on real raw video, and the same config gives the same numbers twice.

## v0.2 Stronger attacks

- [x] attacker trained on anonymized output
- [x] joining tracks across cameras by place and look
- [x] vision language model that describes clothing and carried items
- [x] tracking as a utility score
- [x] table that compares leakage against utility
- [ ] hand made clothing labels, to check the vision language model itself

Released after these checks passed: a no-op anonymizer gives leakage of 1 for the attacks that are not trained, the OSNet attack falls to chance when identities are swapped (60 swaps on real frames), the trained attacker beats the untrained one on blur and pixelate, and at least 98% of the VLM replies can be used.

## v0.3 Synthetic people

- [ ] redaction with detected boxes, so missed people count as leaks
- [ ] replace people with generated ones that keep the pose
- [ ] compare keeping a fake identity for a frame, a track or a session

Release when it leaks less than pixelation at the same or better detection score. If it does not, the negative result is published.

## v1.0 Simulator and audit UI

- [ ] CARLA scenes with occlusion, light changes, crowds and rare events
- [ ] check if the simulator ranks methods like real video does
- [ ] UI to compare frames side by side
- [ ] script that rebuilds every table and figure
