# One jump in DuckMac

This experiment pairs the repo's `walk_flat_10k.onnx` with [joanfox/Happy Hop](https://huggingface.co/joanfox/microduck-happy-hop/tree/c0447da668255436eea070e862ad8eb89bad2ba1) (Apache-2.0). The download script checks the pinned revision's byte count and SHA-256 before loading it. The model stays local.

**Simulation only.** The policy uses the same 61 observations and 14 HOME-relative actions as this project's backlash model. The walking policy, randomized servo latency and contact-based handoff here differ from the publisher's setup. Results below apply to DuckMac on flat ground. They do not establish safe impact loads, motor temperatures, battery margins or physical balance. The controller relies on simulator state for contact and height.

## Run

From the repo root, complete [the usual setup in the README](README.md), including the upstream robot and mjlab scene. The C++ stepper also builds on Linux with a C++17 compiler. For CPU benchmarks keep BLAS single-threaded so it doesn't compete with the physics workers.

```bash
export OPENBLAS_NUM_THREADS=1
.venv/bin/python tools/fetch_happy_hop.py
.venv/bin/python -m duckmac.jump --validation 16
.venv/bin/python -m duckmac.jump --threads 2 --validation 96 --population 12 --trials 8 --generations 5 --output runs/jump.json
.venv/bin/python -m duckmac.jump --threads 2 --load reports/jump.json --seed 1042 --validation 128 --output runs/check.json
.venv/bin/python -m unittest discover -s tests -p test_jump.py
```

The default runs the unmodified hop policy with the same handoff used for training. The cross-entropy method samples multipliers for hip pitch, knee and ankle actions, shared across legs and constrained to 0.88–1.12. Each generation fits the next distribution to the top quarter by mean score. Each candidate sees different randomized robots. The saved JSON holds the final distribution mean and metrics. Both ONNX networks stay frozen. Use `--load` to opt into a candidate. No run promotes it automatically.

## Reading the results

At 50 Hz, the walking policy holds zero commands for one second. The switch requires both feet down and an upright trunk for the final five frames. The hop ends on two-foot contact after flight or after three seconds. Walking resumes for the remaining time, including one full second of recovery. Commands stay zero throughout. New evaluations recreate the environment with the same seed for both policies (`--seed` plus one).

- **success** counts trials with at least two consecutive unsupported frames with trunk rise over 5 mm, a measured lift of at least 30 mm for both foot sites together, and a stable finish. Lift is relative to the pre-jump stance. Foot sites are proxies for sole clearance.
- **stable** requires a ready start, no resets or severe tilt, under 10 cm final horizontal displacement, and both feet grounded with upright trunk and speed under 0.15 m/s for the last 200 ms. A robot that stays put can pass this check alone.
- **peak_mm** averages the lower foot's peak simultaneous lift during qualifying flight, counting invalid and missed trials as zero. **reset** includes simulator failures and falls. All rates use all trials as denominator.
- **score** gives an unstable finish −2. A stable finish earns 1 plus lift scaled to 35 mm and capped at 1, minus drift in meters, plus 6 for success.

## Other Hugging Face resources

[Pollen's policies](https://huggingface.co/pollen-robotics/microduck-policies) and [training bundles](https://huggingface.co/pollen-robotics/microduck-training) are useful starting points for other skills. Check each model's observation order, joint layout, latency and required preprocessing. [Mike0021's jump](https://huggingface.co/Mike0021/microduck-jump-policy) documents a custom filter and a high fall rate. [HannesVonEssen's long jump](https://huggingface.co/HannesVonEssen/microduck-long-jump) targets raised platforms. Neither is loaded here.

## Recorded CPU runs

| Simulation batch | Policy | 30 mm success | Stable finish | Resets | Mean peak |
|---|---|---:|---:|---:|---:|
| [Validation](reports/jump.json), 96 trials | Original | 16 | 71 | 7 | 22.7 mm |
| Same | Tuned | 13 | 69 | 6 | 22.9 mm |
| [Fresh seed](reports/jump_check.json), 128 trials | Original | 27 | 97 | 9 | 25.2 mm |
| Same | Tuned | 27 | 99 | 5 | 25.6 mm |

The tuned gains came from 480 training episodes. They did not consistently improve jump success. Keep the original as the benchmark. The next experiment should separate takeoff and landing gains so stronger push-off can be tested independently of recovery. Repeat across seeds before drawing conclusions about reset rates.
