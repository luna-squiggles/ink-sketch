"""Black and bare: each scene is a short plan of what goes solid black, what stays paper, and what is drawn in line. notan.py ROUND SEEDS scene... """
import sys, os, time
from under import photo, squint
P = {  # solid black | bare paper | a few lines
 'saucepan': ("the whole side of the saucepan, except one thin bare highlight down its right side", "the big cloud of steam and the whole background", "the long handle pointing up to the left with a bare highlight along its top, the edge of the hob, and the outline of the rising steam in a few broken wandering lines"),
 'cafe': ("the four hanging lamps, each a different shape on its own cord, and the old man's jumper", "the slash of sunlight across his back, his white hair, and the whole background", "the long table edge, one coffee cup and saucer beside him, and the back of the second man further away"),
 'reader': ("her big mass of long curly hair, which hides her face completely", "the open book, her pale jacket and the whole background", "the pages, both hands holding the book, and a few folds in the sleeve"),
 'cathedral': ("the arched openings, the shadow under each ledge and the right-hand shadow side of the dome", "the sunlit left side and the whole sky", "the outline of the tower, its ledges, columns and small domes, and the thin cross on top"),
 'edinburgh': ("the wall in shadow on the right side of the lane and the dark opening at the far end", "the steps, the sky and the sunlit wall on the left", "the lantern, a few windows and the edges of the buildings"),
 'cottage': ("the windows, the open doorway and the shadow under the roof edge", "the front wall and the sky", "the roof, the tall chimney, the dark timber beams of the gable and the dormer windows"),
 'cooking': ("the hair of both people and the trousers of the person on the left", "their tops and the whole background", "the pot on the stove, the edge of the counter, and the reaching arm"),
 'wine': ("the wine in the glass and the dark table", "the glass itself, the candle glow and the background around it", "the outline of the wine glass and the candle holder"),
 'accordion': ("his hat, his jacket and the narrow folded bellows of the accordion", "his face, his hands, the front of the accordion and the whole background", "the features of his face, his collar, his fingers and the buttons of the accordion"),
 'castle': ("the windows and the deep shadow under every roof edge", "the white walls and the whole sky", "the curved roofs, one above another, and the sloping stone base"),
}
def prompt(n):
    b, w, l = P[n]
    return (f"Redraw this photo as a loose, quick sketch in black ink on white paper, made by an artist in ten minutes with a brush pen and a fine pen. Two values only. Solid black: {b}. Left as bare white paper: {w}. Drawn with a few uneven lines: {l}. "
            "Leave out everything else. Lines are restated, wobbly, thick and thin, and trail off into empty paper. Same viewpoint and position as the photo. No grey, no hatching, no colour, no text, no border.")
LESS = {
 'saucepan': 'counter front, reflections', 'cafe': 'windows, street, shopfronts, plants, chairs, plates, glasses, wall lines, coat on the chair, extra people', 'reader': 'plant, plant pot, window, curtains, cushions, sofa, mug',
 'cathedral': 'balusters, ornaments, chimney, roof, neighbouring wall', 'edinburgh': 'pipes, bricks, paving, crane, awning, signs, gutters', 'cottage': 'ivy, leaves, climbing plants, hedge, grass, flower pots, power lines, trees, fence, brick pattern, roof tiles',
 'cooking': 'flowers, vase, lamp, bottles, jars, window, cupboards, oven knobs, seams and pockets on the trousers', 'wine': 'plates, mats, second table, cracks, threads, pencil marks', 'accordion': 'bench, wall, straps, stitching, pattern on the accordion, trouser folds',
 'castle': 'trees, branches, neighbouring buildings, roof tiles, stone pattern'}
def terse(n):
    b, w, l = P[n]
    return (f"Turn this photo into a very simple brush and ink sketch on empty white paper, the kind an artist makes in three minutes: a few big solid black shapes and as few lines as possible. Solid black: {b}. Bare white paper: {w}. Only these lines: {l}. "
            f"Leave out completely: {LESS[n]}. Uneven, imperfect hand-drawn lines, some thick, some thin, with gaps. Same viewpoint, position and size as in the photo. No grey, no shading, no hatching, no texture, no small details, no colour, no text, no border.")
if __name__ == '__main__':
    import torch; from diffusers import Flux2KleinPipeline
    r, ks = sys.argv[1], sys.argv[2].split(','); few = r.endswith('b'); os.makedirs(f'rounds/{r}/ink', exist_ok=True)
    p = Flux2KleinPipeline.from_pretrained('black-forest-labs/FLUX.2-klein-4B', torch_dtype=torch.bfloat16).to('mps')
    for n in sys.argv[3:] or P:
        im = photo(n, True); z = (800 * 1072 / im.width / im.height) ** .5; w, h = (round(v * z / 16) * 16 for v in im.size); im = squint(im, 5000 if few else 90000, w, h)
        for k in ks:
            t = time.time(); p(image=im, prompt=(terse if few else prompt)(n), width=w, height=h, guidance_scale=1.0, num_inference_steps=4, generator=torch.Generator('cpu').manual_seed(int(k))).images[0].save(f'rounds/{r}/ink/{n}-{k}.png'); print(n, k, round(time.time() - t), 's', flush=True)
