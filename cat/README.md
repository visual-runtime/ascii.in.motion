# cat

![cat](preview.gif)

A cat at the window on christmas eve. There's a big lit up tree down in the
square, it's snowing, and it just sits there watching. The lights flicker and
one ear twitches once in a while. Loops every 6 seconds.

## run it

```
pip install -r ../requirements.txt
python cat.py
```

Writes `cat.mp4` (1080x1920, 6s, loops). Takes about 4 minutes. One frame only,
that goes to `cat.png`:

```
python cat.py --still 2.5
```

That one is the frame at 2.5 seconds, middle of the ear twitch:

<img src="still.png" width="340" alt="frame at 2.5s">

Notes:

- `--workers 4` if it eats too much of your cpu or memory, default is 8
- `--tree 1` makes the tree smaller, it's 1.35 now. `--plain` with `--still` shows
  the picture before it gets turned into letters
- this one needs opencv too, so run the pip line again if you already had the others
- it looks for Consolas first, then Menlo, then DejaVu Sans Mono. the letters will
  sit a bit differently depending on which one you have
- the code under the picture is the script reading itself, same as the others

## how it works, roughly

No image anywhere and no 3d program. The town is about 20 thousand flat faces,
walls and roofs and chimneys with a layer of snow on top, seen in perspective
from up at the window. Every pixel keeps whichever face is nearest. The further
away it is the more mist it gets.

The tree is a cone with thousands of little strokes for the branches and a few
hundred bulbs, each one flickering at its own speed. They all come back round
at the end of the loop so the video joins up. Same with the snow, every flake
follows the one in front and lands exactly where that one started.

The cat is a few smooth outlines filled in almost black, then combed: lots of
short hairs following the body, with the ones on the edge catching the light
from the tree. That's most of what makes it look like a cat and not a hole in
the picture.

Then every 6 x 10 pixels gets one letter, picked by how bright that bit is and
a little by its shape. A letter only changes if a new one is clearly better,
otherwise the whole thing flickers. The cat, the bulbs and the snow stay smooth
on top.
