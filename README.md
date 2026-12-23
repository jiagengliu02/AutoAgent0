<div align="center">

# <img src="docs/assets/autoagent0.png" alt="" width="50" align="center"> AutoAgent0

**An Agentic Runtime for Safe Closed-Loop Driving**

[![ICLR 2027 on OpenReview](https://img.shields.io/badge/ICLR_2027-OpenReview-3157A4)](https://openreview.net/forum?id=yNnjQDCNj4)
[![arXiv 2610.18866](https://img.shields.io/badge/arXiv-2610.18866-B31B1B?logo=arxiv)](https://arxiv.org/abs/2610.18866)
[![Project Page](https://img.shields.io/badge/Project_Page-6554C0)](https://jiagengliu02.github.io/AutoAgent0/)
[![License: Academic Research](https://img.shields.io/badge/License-Academic_Research-147D73)](LICENSE)

[Jiageng Liu](https://jiagengliu02.github.io/)<sup>1</sup> &ensp; [Seth Z. Zhao](https://sethzhao506.github.io/)<sup>1,&#42;</sup> &ensp; [Zewei Zhou](https://zewei-zhou.github.io/)<sup>1,&#42;</sup> &ensp; [Alejandro Huerta](https://www.linkedin.com/in/alejandro-huerta42/)<sup>1</sup><br>
[Aidan Bayer-Calvert](https://www.linkedin.com/in/aidan-bayer-calvert/)<sup>1</sup> &ensp; [Yuxin Bao](https://c13752hz.github.io/)<sup>1</sup> &ensp; [Haotian Lin](https://darthutopian.github.io/)<sup>2</sup> &ensp; [Robert Spataru](https://www.linkedin.com/in/robert-spataru/)<sup>1</sup><br>
[Zijun Cui](https://zijuncui.com/)<sup>3</sup> &ensp; [Yining Hong](https://evelinehong.github.io/)<sup>4</sup> &ensp; [Bolei Zhou](https://boleizhou.github.io/)<sup>1</sup> &ensp; [Jiaqi Ma](https://mobility-lab.seas.ucla.edu/about/)<sup>1</sup>

<sup>1</sup>[UCLA](https://www.ucla.edu/) &ensp; <sup>2</sup>[Carnegie Mellon University](https://www.cmu.edu/) &ensp; <sup>3</sup>[UT Dallas](https://www.utdallas.edu/) &ensp; <sup>4</sup>[Stanford University](https://www.stanford.edu/)

<sup>&#42;</sup> Project leaders and corresponding authors · [Seth Z. Zhao](mailto:sethzhao506@g.ucla.edu) and [Zewei Zhou](mailto:zeweizhou@ucla.edu)

**[Quick Start](docs/quickstart.md)** · [Checkpoints](docs/quickstart.md#checkpoints) · [Demos](https://jiagengliu02.github.io/AutoAgent0/#demonstrations) · [Results](#results) · [Citation](#citation)

</div>

https://github.com/user-attachments/assets/11e13673-be87-4c94-b13d-291de7a89fda

## News

- **Dec 2026** · AutoAgent0 was accepted at [ICLR 2027](https://openreview.net/forum?id=yNnjQDCNj4).
- **Oct 2026** · We released the [paper](https://arxiv.org/abs/2610.18866), [code](agenticdriving/), and [checkpoints](checkpoints/).

## Introduction

This is the official implementation of **AutoAgent0**, a runtime that checks a driving expert’s proposed trajectory before execution. If the trajectory fails verification, AutoAgent0 plans an alternative without retraining the expert.

- **[Scene context refinement](detection/closed_loop_detection.py)** uses independent detectors to identify pedestrians and static obstacles the expert may have missed.
- **[Rule-based verification](agenticdriving/verifiers/pdms.py)** checks each trajectory for collision risk, road boundaries, and progress along the route.
- **[Recovery planning](agenticdriving/orchestrator.py)** uses verifier feedback to refine maneuvers such as waiting, creeping forward, or steering around an obstacle.

![AutoAgent0 runtime overview](docs/assets/overview.png)

## Results

**Fail2Drive.** Driving score (DS) and success rate (SR), averaged over three runs.

| Method | In-distribution DS ↑ | Generalization DS ↑ | Average DS ↑ | Average SR (%) ↑ |
| --- | ---: | ---: | ---: | ---: |
| UniAD | 47.5 | 44.0 | 45.8 | 32.0 |
| + AutoAgent0 | **68.4** | **69.2** | **68.8** | **69.0** |
| SparseDriveV2 | 70.0 | 62.9 | 66.5 | 63.4 |
| + AutoAgent0 | **80.7** | **79.2** | **80.0** | **83.4** |
| BridgeDrive | 91.6 | 81.9 | 86.8 | 85.0 |
| + AutoAgent0 | **91.7** | **85.7** | **88.7** | **90.3** |

## Quick Start

The [setup guide](docs/quickstart.md#setup) covers CARLA and Fail2Drive. Check the [model checkpoints](docs/quickstart.md#checkpoints), then follow the [evaluation instructions](docs/quickstart.md#evaluation) to run a single route or all 200 episodes.

## Citation

If you use AutoAgent0 in your research, please cite our [ICLR 2027 paper](https://openreview.net/forum?id=yNnjQDCNj4).

```bibtex
@inproceedings{liu2027autoagent0,
  title = {{AutoAgent0}: An Agentic Runtime for Safe Closed-Loop Driving},
  author = {Liu, Jiageng and Zhao, Seth Z. and Zhou, Zewei and Huerta, Alejandro and
            Bayer-Calvert, Aidan and Bao, Yuxin and Lin, Haotian and Spataru, Robert and
            Cui, Zijun and Hong, Yining and Zhou, Bolei and Ma, Jiaqi},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=yNnjQDCNj4}
}
```
