# CRISPAI Boots — 3-minute narration

Team CRISPAI Boots · Neuraffica "Fly Brain & Tiny Machines" BioCompute hackathon · 2026-12-05

`build.sh` reads the narration paragraphs below (every line that does not start with `#`, `_` or `` ` ``)
and speaks each slide's section to `audio/sNN.aiff`. Edit the words here, then re-run `./build.sh`.
Timings are what the current TTS build produces (see `build/timings.txt` after a build).

## Slide 1 — Title
_0:00–0:14 · photo of Boots_

This is CRISPAI Boots. Boots is a Petoi Bittle X robot dog, and today he runs on a fruit fly's brain. Our question for Fly Brain and Tiny Machines: can fly wiring teach a tiny robot what to love, and what to avoid?

## Slide 2 — The question
_0:14–0:32_

Robots usually need thousands of labelled examples to learn what is good and what is bad. A fruit fly learns that from one or two experiences. So we asked two things. Can a fly-shaped brain make Boots learn approach and avoid from one or two examples? And does the fly's actual wiring matter?

## Slide 3 — The brain
_0:32–1:03_

The brain is the fly's mushroom body, following Aso and colleagues, 2014. The camera image becomes sixty-four projection neurons that encode colour and edges. They fan out to two thousand Kenyon cells, each wired to seven random projection neurons. Inhibition from the APL neuron lets only the top five percent fire, so every object gets a sparse, distinct code. The Kenyon cells feed two output neurons: approach, and avoid. Whichever is stronger decides what Boots does.

## Slide 4 — Training
_1:03–1:20 · clip IMG_8541 from 0:12 (operator shows pizza / orange / cup)_

Learning is dopamine. A reward weakens the synapses from the active Kenyon cells to the avoid neuron. A punishment weakens their synapses to approach. One click is one lesson. Here I'm training him from my own video: pizza is a reward, orange is a punishment, and the cup means sit.

## Slide 5 — Behaviours and home
_1:20–1:38 · clip IMG_8544 (the BOOTS mat)_

Pizza: Boots walks forward and dances. Orange: he jumps, says no, and backs away. Cup: he sits. And he doesn't wander off. He stays within about a foot of his home, this mat that says BOOTS, and an overhead camera tracks his yellow body to walk him back.

## Slide 6 — Hardware
_1:38–1:52 · clip IMG_8542 from 0:02 (the pen)_

The hardware is tiny. The Bittle X talks over Bluetooth, with no cable. A Seeed XIAO ESP32-S3 Sense camera streams small JPEG frames over Bluetooth at about twelve frames a second. A MacBook runs the brain.

## Slide 7 — Results
_1:52–2:31_

Results. Trained from my video and tested on later re-shows, pizza triggers approach seventy percent of the time, orange triggers avoid sixty-six percent, and the cup triggers sit ninety-three percent. The wrong action shows up on three percent of frames or fewer, and Boots needs four agreeing frames before he acts. Does wiring matter? Our FlyEye looming detector, built from the fly's optic-lobe connectome, scores ninety-one percent with real fly wiring, seventy-six to eighty-two with shuffled wiring, and about fifty for a small CNN. In the kit simulator, the connectome caught thirty-four of thirty-four threats. Random wiring caught zero.

## Slide 8 — Honest caveat and next
_2:31–2:51 (end · total 2:50.8)_

To be honest: on a synthetic three-class test, plain logistic regression beat the fly circuit, point seven three to point four nine at five shots. The fly's win is one-shot dopamine learning, on the device. Next: the readout on the XIAO, camera-guided homing, and more objects. Thank you from Boots.
