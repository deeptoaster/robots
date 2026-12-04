# Robots

Will's pet robots

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -e . --group dev
```

## Benjamin

Benjamin is a compact hexapod robot powered by an Arduino Uno and two SG90
servos per leg.

### Commands

- `analyze-benjamin-strokes [design]` prints how much each tripod stroke slips,
  bobs, and tilts across neutral knee angles.
- `train-benjamin [design]` trains a PPO policy and saves it, with the design
  it used, under `runs/benjamin/`.
- `view-benjamin [design]` opens the MuJoCo viewer with servo sliders.
- `view-benjamin [design] --gait` walks a scripted tripod gait forward,
  backward, sideways, and turning, and prints how far each motion actually
  went.
- `view-benjamin --policy runs/benjamin/<run>/policy.zip` plays back a trained
  policy on the design it was trained with.

Designs are `knee-over-hip` (the default) and `outboard-knee`.
`--neutral-knee-angle` sets the neutral pose in degrees; 0 puts the foot
directly below the knee axis.
