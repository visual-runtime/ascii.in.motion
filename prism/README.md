# prism

![prism](preview.gif)

The cover of The Dark Side of the Moon by Pink Floyd, redrawn in letters and
set moving. It starts on the cover, swings round onto the white beam, rides it
into the glass, comes out the other side with the colours and pulls back to the
cover. Then the light gets whipped like a rope a few times. It's timed to Time
(129.3 bpm) so most of it lands on a beat, but the video has no sound.

## run it

```
pip install -r ../requirements.txt
python prism.py
```

Writes `prism.mp4` (1080x1242, 13s, doesn't loop). One frame only, that goes to
`prism.png`:

```
python prism.py --still 13
```

That one is the frame at 13 seconds:

<img src="still.png" width="340" alt="frame at 13s">

Notes:

- this is the first one here that needs a graphics card. the 3d is drawn with
  opengl 3.3 through moderngl, only the letters are numpy and pillow like the
  others. if it can't get opengl going it says so and stops
- `--workers 4` if it eats too much of your cpu, default is one per core, 14 at most
- `-o` and a path if you want the file somewhere else
- no code panel under this one, it's just the picture
- it looks for Lucida Console first and then a few other monospace fonts. the
  letters will sit a bit differently depending on which one you have
- the glass spreads the colours a lot more than real glass does
- the cover isn't mine. design by Hipgnosis / Storm Thorgerson, art by George
  Hardie. this is fan art, the code is the only part that's mine

## how it works, roughly

No image anywhere. The prism is a triangle and the white beam is a line that
hits its left side. From there the script works out 60 colours separately with
Snell's law, each one bending a slightly different amount going in and again
coming out, so the spectrum opens up by itself. It also follows every bounce
off the inside of the glass till it's too faint to see.

Each beam is 16 thin lines side by side with a soft sheet of light between
them, plus specks of dust to fly past and thin lumpy air for the light to show
up in. The cover is seen from very far away through a very long lens, so it's
flat like the print. Then the camera comes in beside the beam and rides along
it. Every frame is a few moments averaged together, more of them when it's
moving fast, which is where the blur comes from.

The rope: every slam sends a wave down the beam, timed to reach the glass on
the beat. Light further out left the glass earlier, so it's still doing what
the glass did to it a moment ago.

Last, the frame gets cut into cells of 6 x 10 pixels, 180 across and 124 down.
If a clear line runs through a cell it gets the stroke that leans the same way,
everything else goes by brightness, from a dot up to a #. Only the brightest
cell across a line gets the stroke, or every line comes out three thick.
