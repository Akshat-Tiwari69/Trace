# Model card — `a4-roadseg-v4`

The road-segmentation model that the public site runs for uploaded images (P1). Everything here comes from the A51 record in [Evaluation.md](Evaluation.md); read that for the full protocol.

| | |
|---|---|
| Release | [`a4-roadseg-v4`](https://github.com/Akshat-Tiwari69/Trace/releases/tag/a4-roadseg-v4) (deployed 2026-10-06) |
| File | `road_v4.pt`, SHA-256 `5daf088a4fd0a57041db84e1513df173a16088bf80dd76adc60185cfce0b05f3` (the value pinned in `deploy/modal_app.py`) |
| Architecture | U-Net with a MiT-B5 (SegFormer) encoder and SCSE attention, `segmentation-models-pytorch` 0.3.4, PyTorch |
| Input | RGB (or grayscale), 512 px tiles at about 0.5 m per pixel, blended with a Hann window over larger images |
| Output | Per-pixel road probability, thresholded at **0.55** into a binary mask |
| Serving | Modal T4 GPU behind a shared key; the public host never runs the model |
| Rollback | `a4-roadseg-v3.3` (`road_v3_3.pt`, MiT-B3, threshold 0.50, SHA-256 `944ae64e…8bc12`); steps in [`deploy/RUNBOOK.md`](../deploy/RUNBOOK.md) |
| Loading | Both releases load with `torch.load(weights_only=True)`; full-pickle loads are refused by default |

## Intended use

Find the road network in a neighbourhood-scale satellite capture so the CPU pipeline can build a routable graph and measure which junctions the network depends on. It is a planning and demonstration tool. It is not for navigation, emergency routing, property decisions, or any claim about a road that the imagery does not show.

## Training data

Fine-tuned from ImageNet weights (no training from scratch) in two stages on Modal (A100):

1. DeepGlobe road extraction, SpaceNet-5 Mumbai train (×2), and road grid corpora for eleven Indian cities (Mumbai, Bengaluru, Delhi, Chennai, Ahmedabad, Jaipur, Lucknow, Pune, Bhubaneswar, Patna, Guwahati), 3,000 tiles per city per epoch, 12 epochs.
2. SpaceNet-only with a 2,000-tile DeepGlobe anchor (5 epochs). No stage-2 epoch beat stage 1, so the stage-1 model was released.

Kolkata and Hyderabad were kept out of training and used only as unseen-city checks. The city grid corpus is built locally from imagery and map labels whose terms do not allow redistribution, so the corpus is never committed. The model was released by owner decision without a completed license review of that corpus; that review is tracked separately (issue #172).

## Metrics

Each model at its own threshold; 95% paired-bootstrap confidence intervals.

| Metric | v3.3 (rollback) | **v4** | v4 − v3.3 |
|---|---:|---:|---|
| APLS, 127 frozen SpaceNet Mumbai chips | 0.3375 | **0.3839** | +0.0463 [+0.0279, +0.0650] |
| IoU, 508 held-out Mumbai tiles, RGB | 0.4699 | **0.5256** | +0.0557 |
| IoU, same tiles, grayscale (PAN proxy) | 0.4461 | **0.5152** | +0.0691 |
| APLS, Kolkata (unseen), 400 tiles | 0.2638 | **0.4117** | +0.1479 [+0.1312, +0.1648] |
| APLS, Hyderabad (unseen), 400 tiles | 0.3678 | **0.5073** | +0.1395 [+0.1220, +0.1562] |
| DeepGlobe validation IoU, 200 tiles | 0.6525 | 0.6464 | −0.0061 [−0.0199, +0.0061] |

APLS (Average Path Length Similarity) compares shortest routes on the predicted graph with routes on the ground-truth graph; 1 is perfect. IoU is pixel overlap with the labelled road mask.

## Limitations

- **Mumbai is a development benchmark, not an untouched test.** It was consulted repeatedly while choosing models. An untouched final test is tracked in issue #186.
- **Unseen-city labels share a source with the training corpus**, so part of the Kolkata and Hyderabad gain may be shared labelling style rather than better roads.
- **Grayscale is only an RGB-to-gray proxy.** There is no labelled evaluation on real Cartosat-3 PAN imagery (issue #191).
- Accuracy drops on imagery far from about 0.5 m per pixel, on heavy cloud or tree cover, and on road types the training cities lack. Hidden roads are not guessed: the graph step may bridge small gaps, and those links are marked as inferred.
- Serving (torch 2.13 on a T4) and training (torch 2.12) differ slightly; a staging run found 2 of 1,048,576 pixels different, both within 0.0001 of the threshold.
