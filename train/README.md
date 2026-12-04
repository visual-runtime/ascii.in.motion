# train

![train](preview.gif)

Looking out of a train window at sunset. The fields and lights rush past, the
near ones faster than the far ones, a pole flicks by every few seconds and the
camera is handheld so it never quite sits still. Loops every 20 seconds.

## run it

```
pip install -r ../requirements.txt
python train.py
```

Writes `train.mp4` (1080x1920, 20s, loops). This one is quicker than the
lighthouse, a couple of minutes. One frame only:

```
python train.py --still 3
```

That one is the frame at 3 seconds:

<img src="still.png" width="340" alt="frame at 3s">

Notes:

- `--workers 4` if it eats too much of your cpu, default is 10
- same as the lighthouse, the code under the picture is the script reading itself.
  the lit up lines are in `PANEL`, rename something there and it crashes till you
  fix the list
- the speed on the window is made up, the train doesnt actually go anywhere

## how it works, roughly

No image anywhere again. The sky is a couple of gradients with clouds made out of
noise, the window is four corners with the corners rounded off, and the carriage
is a dark wall with some warm light leaking onto it.

Outside, every row of the ground scrolls at its own speed, slow near the horizon
and fast at the bottom, and every row is timed to come back round exactly once a
loop so the video joins up. The lights and smears are just stretched blobs
riding on those rows.

Then the whole frame gets squashed down to 135 x 155 dots, each dot picks the
nearest of 56 colours, and bright dots glow a bit into the gaps.
