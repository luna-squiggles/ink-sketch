# ink-sketch

Can a small model that runs on a Mac look at a photo and draw it the way a person would in ten minutes with a pen?

Not yet. This is an unfinished experiment, shared for what it taught. The aim was to teach taste: choosing what a drawing is about, leaving the rest out, and making the lines feel human. **No model has been trained.** Everything here is the work of finding out what good training examples would look like.

![Four photos and their sketches across the rounds](docs/progress.jpg)

## What we learned

**1. Zoom in on the strokes.** We spent eight rounds judging whole pictures and adjusting composition and shading. The sketches still felt wrong. Up close, the pen was not moving like a person's:

| A person | Our first pen |
|---|---|
| Quick, smooth sweeps that miss slightly, then go over again | Slow traces of an edge with random shake added |
| Hatching in even bursts, often without lifting the pen | Hundreds of separate strokes, scattered |
| Mostly gets darker by adding strokes | Relied too much on thicker lines |

Adding noise does not make a line look human. `hand.py` is the second attempt.

**2. A better pen does not save a weak drawing.** The new hand helped the pan, the café and the reader. It made the cathedral worse, because the drawing underneath had become too simple. Going back to the detailed drawing fixed most of that, but the old version is arguably still better. Below: old hand, then new hand, same drawing.

![The cathedral drawn with the old hand and the new hand](docs/cathedral-old-and-new-hand.jpg)

**3. Some subjects are easy.** The cathedral looked good long before anything else. It is made of many small, different shapes, a wobble suits it, and the light comes from one side. A saucepan is one big plain surface, so every weakness shows.

**4. Simple is not the same as unfinished.** A three minute sketch is not a ten minute one stopped early. It needs its own plan: fewer things, each one finished.

**5. Leave the background alone.** Hatching behind the subject was meant to add mood. It mostly added noise.

**6. Say what goes dark and what stays paper.** The most useful instruction to an image model was a short plan: what is dark, what stays bare, which few lines to draw, what to leave out. Giving it a very blurred photo stopped it copying detail.

**7. Never draw what the photo does not show.** Our tools invented a face behind a reader's hair, a candle flame and a wooden spoon. Sometimes our own prompts were to blame.

**8. An AI reviewer is a weak judge of taste.** A fresh reviewer scored each round out of 30: 12, 15, 15, 16, 15, 11, 15 for rounds 2 to 8. It caught real mistakes, but the score barely moved while the drawings changed a lot, and it passed sketches that a person found too clean.

## How it works

1. `scenes.py`: the choices for each photo, made by hand. What to crop, draw, skip and darken. A trained model would have to learn this part.
2. `under.py` and `notan.py`: FLUX.2 Klein 4B, running locally, makes a hidden drawing from a blurred photo.
3. `brush_trace.py`: turns that drawing into short pen code.
4. The pen: `sketch.py` and `inkpen.py` are the old hand. `hand.py` and `hand2.py` are the new one.

`planner.py` and `check.py` are early tests with Inkling 2 Mini on Tinker. They need your own key. `compose.py`, `trace.py`, `regions.py`, `ink_trace.py`, `loose.py` and `loose2.py` are older routes; some of their functions are still used.

## Try it

You need [uv](https://docs.astral.sh/uv/). The hidden drawings are included, so these run without FLUX:

    uv run python hand2.py r8 out cathedral:10       # detailed drawing, new hand
    uv run python hand.py r9b saucepan:3:10          # simpler drawing, new hand

The number at the end is the sketch time in minutes: 3, 6 or 10. It is only a rough guide. Sketches land in `rounds/out` and `rounds/r10`.

To make new hidden drawings with FLUX (tested on a 48 GB Apple silicon Mac):

    uv run python notan.py mine_b 1,2,3 saucepan

## Still open

- The cathedral needs the new hand's movement and the old hand's light touch.
- Glowing light, such as a candle, without filling in the background.
- Sketch times are not accurate yet.
- The real test: can a small model learn the choices in `scenes.py`, and leave the strokes to the hand?

## Credits

Inspired by [A Sketchy Teacher](https://madpanch.com/work/gesture-drawing/). Photos are from Wikimedia Commons under open licences: see [photos/CREDITS.md](photos/CREDITS.md). Other artists' sketches guided the style. They are not included here and were not used as training data.

The code was written with Claude.
