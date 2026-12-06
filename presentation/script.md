# CRISPAI Boots — 3-minute narration

Team CRISPAI Boots · Neuraffica "Fly Brain & Tiny Machines" BioCompute hackathon · 2026-12-05

`build.sh` reads the narration paragraphs below (every line that does not start with `#`, `_` or `` ` ``)
and speaks each slide's section to `audio/sNN.aiff`. Edit the words here, then re-run `./build.sh`.
Timings are what the current TTS build produces (see `build/timings.txt` after a build).

## Slide 1 — Title
_0:00–0:13 · photo of Boots_

This is CRISPAI Boots. Boots is a Petoi Bittle X robot dog, and today he runs on a fruit fly's brain. Our question for Fly Brain and Tiny Machines: can fly wiring teach a tiny robot what to love, and what to avoid?

## Slide 2 — The question
_0:13–0:26_

Robots usually need thousands of labelled examples. A fruit fly learns good from bad in one or two. So: can a fly-shaped brain teach Boots to approach and avoid from one or two examples? And does the fly's real wiring matter?

## Slide 3 — The brain
_0:26–0:52_

The brain is the fly's mushroom body, after Aso and colleagues, 2014. Sixty-four projection neurons encode colour and edges. They feed two thousand Kenyon cells, each wired to seven random inputs, and APL inhibition lets only the top five percent fire. They drive two outputs, approach and avoid. Dopamine does the learning: a reward weakens the active cells' synapses onto avoid; a punishment weakens those onto approach.

## Slide 4 — How we trained Boots
_0:52–1:17 · 4 muted clips: IMG_8540 floor, IMG_8541 from 0:12, IMG_8542 pen, IMG_8544 mat_

Here's how we trained Boots, in four steps. First, the bare floor, so the brain learns that nothing here means nothing to do. Second, show and click: pizza is a reward, orange is a punishment, the cup is neutral. Each click is one dopamine lesson, twelve shots each. Third, the pen: Boots works within a foot of its centre. Fourth, his home, the CRISPAI BOOTS mat, where an overhead camera walks him back.

## Slide 5 — Live demo (operator's own voice)
_1:17–1:51 · BOOTS_CRISPAI.mov with the operator's own audio_

_No TTS here: this segment plays the operator's own audio from BOOTS_CRISPAI.mov, cuts 0:00–0:19 and 1:05–1:20 (see DEMO in build/build.py). Roughly what he says: "Boots is my dog. There are things he loves as treats, and he hates oranges, so when he sees oranges he goes back and sits down. We use the cup as a thing for him to sit on his favourite mat." / "I'm using the computer to send the commands to the dog. The threat-avoidance training is done with this camera, which I put on top of the suitcase to mimic what the dog sees."_

## Slide 6 — Hardware
_1:51–2:03 · clip IMG_8542 from 0:02 (the pen)_

The hardware: a Bittle X over Bluetooth, no cable. A Seeed XIAO ESP32-S3 Sense camera streams small JPEG frames over Bluetooth, about twelve a second. A MacBook runs the brain.

## Slide 7 — Results
_2:03–2:37_

Results. Tested on later re-shows, pizza triggers approach seventy percent of the time, orange triggers avoid sixty-six, and the cup triggers sit ninety-three. Wrong-way actions stay at three percent of frames or fewer, and Boots waits for four agreeing frames before acting. Does wiring matter? Our FlyEye looming detector, built from the fly's optic-lobe connectome, scores ninety-one percent with real wiring, seventy-six to eighty-two shuffled, and about fifty for a small CNN. In the kit simulator, the connectome caught thirty-four of thirty-four threats; random wiring caught zero.

## Slide 8 — Honest caveat and next
_2:37–2:54 (end · total 2:54.4)_

Honestly: on a synthetic three-class test, plain logistic regression beat the fly circuit, point seven three to point four nine at five shots. The fly's win is one-shot dopamine learning, on the device. Next: the readout on the XIAO, camera-guided homing, and more objects. Thanks from Boots.
