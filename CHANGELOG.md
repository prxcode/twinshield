# Changelog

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
