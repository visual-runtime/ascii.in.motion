# lighthouse

![lighthouse](preview.gif)

A lighthouse on a rock at night. The lamp turns twice every 20 seconds. The
first time the beam comes round it lands on a small boat that was there all
along, you just couldn't see it. After that it stays faintly visible.

## run it

```
pip install -r ../requirements.txt
python lighthouse.py
```

Writes `lighthouse.mp4` (1080x1920, 20s, loops). Takes a few minutes. If you
just want to look at one frame:

```
python lighthouse.py --still 3
```

That one is the frame at 3 seconds:

<img src="still.png" width="340" alt="frame at 3s">

Notes:

- it looks for Lucida Console first and falls back to other monospace fonts. the
  letters will sit a bit differently depending on which one you have. if it finds
  none, put a path to any monospace .ttf in `FONTS` at the top of the file
- `--workers 4` if it eats too much of your cpu, default is 6
- the strip of code under the picture is read from the script itself, so if you
  edit the file the panel changes too. the highlighted lines are listed in
  `PANEL`, if you rename something there it will crash until you fix the list

## how it works, roughly

There's no image anywhere. The scene is a few simple shapes (cones, discs,
blobs) and a flat sea. For every character cell the script shoots 9 rays to see
what is there. If the cell is all one surface it gets a letter, heavier letters
for brighter surfaces. If an edge passes through the cell it gets a stroke that
runs along the edge. The sea sends a second ray upward to work out what it's
reflecting.

The tv look (curved glass, scanlines, the trails) is done at the end on the
finished picture.
