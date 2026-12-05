# FIREFLY — Problem statement (Fly Brain & Tiny Machines, Sat 2026-12-05, submit by 16:00)

## One line
**Does a fruit fly's real escape wiring still beat shuffled wiring when it runs on a real robot,
facing real hands, instead of in a simulator?**

## Why this one (what the screens told us)
- **Neuraffica's own handout ("Learning How Biology Computes")** describes *Flit*: a 100-neuron
  agent wired from the MaleCNS v1.0 connectome that reacts to an approaching object. In simulation
  it beat all 100 degree-preserving shuffled networks at the main timing, the advantage faded
  as more wiring was shuffled, but it **did not hold at two other timings**, and a **six-parameter
  conventional program did about as well**. Their stated method: *measure, perturb, benchmark,
  find what matters.*
- **The rules (QR "Instructions and Rules" + plan):** the brain has to matter, compare against a
  standard baseline with numbers, run it on a device.
- **Submission poster:** a 3-minute YouTube video of the robot performing, plus code link and the starter-kit PR number.
- **Hardware on our table:** Bittle X robot dog, a Seeed camera/sensor module, toy sensors
  (gesture, motion/IR).

So the most useful entry for this audience is **Flit's open question, taken off the simulator
and onto a body**, using their own controls. It is the starter kit's "Swatter Dodge" task, set up
as an experiment instead of a party trick.

## The statement
A hand swoops toward the Bittle X. A small controller wired from the fly's looming/escape circuit
(MaleCNS) reads the dog's left/right sensor and decides whether, and which way, to jump back.
We ask whether **the fly's wiring itself** gives better escapes than:
1. **degree-preserving shuffles** of the same circuit (same neurons, same in/out counts),
2. **random** wiring of the same size,
3. a **simple threshold rule** on proximity (the "six-parameter program" Neuraffica reported),
4. a **looming/frame-difference** detector (the standard engineering baseline).

Measured over the **same set of real hand approaches** at **three approach speeds** (slow pass,
normal, fast swoop), since speed is where Flit's advantage broke down.

## What we measure (per model, per speed)
- **Caught**: threats escaped / threats  · **False escapes**: slow non-threat passes that triggered
- **Reaction time (ms)** from the hand entering the sensor's range · **Side correct** (left/right)
- Headline chart: **escape score vs. % of wiring shuffled** (0 / 25 / 50 / 100 %), real-robot version of Flit's curve

## Honest win condition
- **Win:** the fly circuit catches ≥ shuffled/random with fewer false escapes at ≥ 2 of 3 speeds on the real dog.
- **Also a valid result:** it does not, and we show **where** (which speed) it breaks. That matches Flit's
  bounded claim, and it is the data Neuraffica says it wants.
- Simulator first pass (`results/sim-seed1.txt`, 40 approaches): connectome 19/19 caught with 3 false escapes;
  shuffled (rewired) 11/19; random 0/19; proximity rule 9/19 with 4 false; looming 19/19 with 4 false, but faster (23 ms vs 61 ms).
  So the honest story is likely "fewer false escapes than looming, slower to react". Real hands will confirm or break this.

## Scope for 3.5 hours (cut lines)
| By | Done when |
|---|---|
| 13:00 | Sensor on the dog, watch-only mode logging, left/right calibrated |
| 13:45 | 30 real approaches × 3 speeds recorded once; all 5 models scored on the same recording (replay) |
| 14:30 | Shuffle-fraction sweep (0/25/50/100 %, 20 shuffles each) on the recording → table + chart |
| 15:00 | Live escapes with the connectome driving the dog (the video shot) |
| 15:30 | 3-min video: question → dog dodging → scoreboard → honest takeaway. Unlisted YouTube |
| 15:45 | Submit form (code link + starter-kit PR #) |

**Fallback:** if the dog won't move by 13:45, score everything in replay from the real sensor logs
(still real-world data) + a short clip of the dog dodging once.

## Hardware update 12:40: the Seeed box (video IMG_8261)
The box holds a **Seeed Studio XIAO ESP32S3 Sense** (SKU 113991115 on the jar label): camera board, Wi-Fi/BLE antenna,
heatsinks and header pins. Getting-started guide: https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/
- ESP32-S3, 8 MB PSRAM, camera (OV2640/OV3660), microphone, SD card slot, no motion sensor (IMU). About 54 ms for a 96×96 int8 model on the chip.
- The kit says **"the XIAO Sense is the eye"**: the Petoi camera can't give raw frames, so fly vision (looming)
  needs the XIAO mounted on the dog's head. The kit's XIAO firmware is **only planned (stub README)**, so we write the camera code ourselves.
- This joins the parallel **FlyEye** track (`eye/`: fly optic-lobe wiring, 605 edges, vs a same-size CNN vs rewired wiring, all on synthetic looming clips).

**Two tiers, same question:**
1. **Core (guaranteed):** the IR-sensor escape experiment above. It works today in the simulator.
2. **Eye upgrade (if the XIAO streams by 14:00):** the XIAO streams 96×96 grayscale frames over USB or its own Wi-Fi
   access point to the laptop. FlyEye spots the looming hand → the dog escapes. The same scoreboard
   (fly wiring vs rewired vs CNN) on **real camera frames**, not synthetic clips. Stretch: run the readout on the XIAO itself.

## Pitch line for the video
"Neuraffica's Flit showed fly wiring beats shuffled wiring in simulation, at one timing.
We gave it legs and real hands. Here is where the fly's wiring still matters and where it stops."
