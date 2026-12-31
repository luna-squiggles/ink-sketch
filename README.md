# Generating Timed Pen-and-Ink Sketches from Photographs

## Abstract

This repository contains an exploratory study of converting photographs into pen-and-ink sketches that resemble drawings made by hand in three, six or ten minutes. The intended system is a small vision-language model, able to run on a laptop, that selects what to draw and what to omit. No model has been trained. The work to date concerns the preceding problem of producing sketches good enough to serve as training examples. We describe a pipeline that combines manually specified compositions, a locally run image model and a procedural stroke renderer, and report observations from ten rounds of development on ten photographs. The results are mixed: architectural subjects were rendered acceptably, while plain surfaces and strongly lit scenes remain unresolved.

![Four photographs and the corresponding ten-minute sketches at successive rounds](docs/progress.jpg)

*Figure 1. Four photographs and the corresponding ten-minute sketches from rounds 2, 5, 8 and 10. Round 10 uses the revised stroke renderer and simpler underdrawings.*

## 1. Method

The pipeline has four stages.

1. **Composition.** `scenes.py` specifies, for each photograph, the crop, the elements to draw or omit, and the distribution of tone. These decisions are made by hand and are the intended learning target.
2. **Underdrawing.** `under.py` and `notan.py` use FLUX.2 Klein 4B, run locally, to produce an ink drawing from a blurred copy of the photograph. In `notan.py` a written plan states which areas are dark, which remain blank, and which lines to draw.
3. **Vectorisation.** `brush_trace.py` converts the underdrawing into a compact stroke code.
4. **Rendering.** Two renderers are provided. The first (`sketch.py`, `inkpen.py`) follows extracted contours with added perturbation. The second (`hand.py`, `hand2.py`) models smooth arm movements, overshoot, restated lines and hatching drawn in continuous bursts.

Sketch duration is estimated from the simulated movement of the pen.

## 2. Evaluation

Ten openly licensed photographs were each drawn at three durations, giving 30 sketches per round. From round 2 to round 8, a newly instantiated language-model reviewer assessed each set against a fixed list of criteria and a set of reference drawings.

| Round | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Sketches passed (of 30) | 12 | 15 | 15 | 16 | 15 | 11 | 15 |

Rounds 9 and 10 were not scored. Human assessment was informal and came from one person.

## 3. Observations

**Stroke movement.** Close comparison with the reference drawings indicated that the first renderer differed from them mainly in movement and hatching. Its lines followed contours slowly with random perturbation, and its hatching consisted of many separate, scattered strokes. The references showed fast, smooth strokes, restated lines and regular bursts of hatching.

**Dependence on the underdrawing.** In round 10 the revised renderer was applied to simplified underdrawings. The cathedral was judged substantially worse than in round 8. Applying the same renderer to the round 8 underdrawing recovered most of the lost structure, although the result is heavier than the original (Figure 2).

![The cathedral drawn by the first and second renderers from the same underdrawing](docs/cathedral-old-and-new-hand.jpg)

*Figure 2. The cathedral drawn from the same underdrawing by the first renderer (left) and the second (right).*

**Subject matter.** The cathedral was consistently the strongest subject. It contains many small, distinct forms, is lit from one side and stands against an empty background. The saucepan, which consists largely of one plain surface, exposed weaknesses in shading more readily.

**Duration.** Shorter sketches required their own compositions. Truncating a longer drawing produced results that appeared unfinished.

**Unsupported content.** The image model introduced elements that were not visible in the photographs, including a reader's face hidden by hair. Some of these errors originated in the written plans.

**Automated review.** The reviewer identified specific errors, but its scores changed little between rounds despite visible changes in the drawings, and they did not always agree with human judgement.

## 4. Limitations

The study uses ten photographs, and the pipeline was tuned on the same images used to assess it. The durations are approximate and can differ considerably from the requested time. Whether a small model can learn the compositional decisions in `scenes.py` has not been tested.

## 5. Reproduction

The project uses [uv](https://docs.astral.sh/uv/). Underdrawings are included, so the following commands do not require the image model:

    uv run python hand2.py r8 out cathedral:10
    uv run python hand.py r9b saucepan:3:10

The final number is the duration in minutes (3, 6 or 10). Output is written to `rounds/out` and `rounds/r10` respectively. New underdrawings can be generated with FLUX.2 Klein 4B; this was tested on an Apple silicon Mac with 48 GB of memory:

    uv run python notan.py mine_b 1,2,3 saucepan

`planner.py` and `check.py` contain preliminary tests of Inkling 2 Mini through Tinker and require an API key. The remaining scripts belong to earlier versions of the pipeline, parts of which are still in use.

## Acknowledgements

The project was inspired by [A Sketchy Teacher](https://madpanch.com/work/gesture-drawing/). Photographs are from Wikimedia Commons and are credited in [photos/CREDITS.md](photos/CREDITS.md). Drawings by other artists were consulted as style references; they are not included and were not used as training data. The code was written with Claude.
