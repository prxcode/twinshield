# Changelog

## v0.3.0

Synthetic people. Each person is removed and a generated one is drawn in the same pose. On 20 WILDTRACK frames an attacker trained on this gets 0.07 to 0.11 leakage, compared to 0.64 for pixelate, and a detector finds people as well as on the original video. It does not hide where people walk.

- `synthetic` anonymizer. The generator only gets the empty background and the pose, never pixels of the real person
- `scope` decides if a new look is kept for a frame, a track or a session
- `boxes: detected` finds people without the dataset labels. It works for blur, pixelate, solid and synthetic
- `coverage` counts labelled people who were not fully hidden
- `twinshield compare` tests if one run leaks less than another on the same people
- Configs in `configs/synthetic`

Changed: `configs/tracking` now uses detected boxes, so its scores are lower than in v0.2. Runs also write `per_person.json`, which has true person ids and should not be shared. The `vlm` attack frees the GPU memory of its model when it is done.

## v0.2.0

Stronger attackers. It shows how much is still leaked when the attacker trains on the anonymized video, uses camera positions or asks a vision language model.

- `trained_osnet` attack: OSNet x1.0 trained on original and anonymized video, tested on people it has never seen
- `trajectory` attack: follows people across cameras by place and look
- `vlm` attack: asks a local model about clothes and bags
- `tracking` utility score
- `twinshield pareto` compares the strongest attack of each run with a utility score
- Reading video is about 12 times faster

Fixed: chance level. v0.1 used the formula for a random order, which is too low because crops of one person look alike. Chance is now measured by searching with crops of other people from the same camera. On the WILDTRACK frames it goes from 0.038 to 0.042 mAP for OSNet, so blur goes from 0.05 to 0.04 leakage and pixelate from 0.02 to 0.01. `map_chance` is now `map_chance_raw` and `map_chance_anon`.

Changed: configs are now in folders, for example `configs/fixture/blur.yaml`. New components are added as one line in `core/registry.py`. The fake dataset has new people in the test part, so its scores are different from v0.1.

## v0.1.0

First release. It hides people in multi-camera video, attacks the result and reports leakage and utility.

- Blur, pixelate and solid fill
- Two re-identification attacks: clothing colour and OSNet
- Two utility scores: motion and YOLOX person detection
- Fake dataset that needs no download, and a loader for WILDTRACK
- Script to get a small part of WILDTRACK without the 7 GB zip
- Audit log that shows later edits
- Result table from saved runs

Limits: people are hidden using the dataset boxes, so anyone without a label stays visible. Both attacks are used as they are and not trained on the anonymized video. A trained attacker can do better.
