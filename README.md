# ascii.in.motion

Animations made out of text characters (and dots, sometimes). This is the code behind the videos on
[@ascii.in.motion](https://instagram.com/ascii.in.motion).

Each piece is one python file in its own folder. Click a preview to go to it.

## pieces

### [lighthouse](lighthouse/)

[<img src="lighthouse/preview.gif" width="340" alt="lighthouse">](lighthouse/)

A lighthouse at night. The lamp turns, and at some point the beam lands on a
boat that was sitting there in the dark the whole time.

### [train](train/)

[<img src="train/preview.gif" width="340" alt="train">](train/)

A train window at sunset, all dots. Fields and lights rushing past, a pole every
few seconds, camera in hand.

### [prism](prism/)

[<img src="prism/preview.gif" width="340" alt="prism">](prism/)

The Dark Side of the Moon cover in letters. The camera rides the white beam
into the glass and comes out with the colours, then the light gets whipped
like a rope.

### [cat](cat/)

[<img src="cat/preview.gif" width="340" alt="cat">](cat/)

A cat at the window on christmas eve, watching the snow and the tree down in
the square.

more coming.

## running one

You need python 3.10 or newer.

```
pip install -r requirements.txt
cd lighthouse
python lighthouse.py
```

That writes an mp4 next to the script. It renders every frame from scratch so
it's slow, a few minutes on my machine. Each folder has its own notes.

## license

Personal use only. Please don't repost the code or the videos it makes, and
don't use it for anything commercial. Full terms in [LICENSE.txt](LICENSE.txt).
