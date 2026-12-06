# R4 MuJoCo classical control

This baseline runs the R4 model with a 1 ms MuJoCo step, feedback update and LQR update. The packaged model and gains are pinned by the baseline and asset manifests.

From this directory, use the locked Ubuntu Python environment. Set the R4_PYTHON environment variable to use an existing environment by absolute path.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
sha256sum --quiet -c ASSETS.sha256
bash launch_play.sh
```

Press **P** to run, let the robot settle on its wheels, and press **C** to place a 20 cm step ahead of the current heading and start the climb. The controls also include **W/S** for drive, **A/D** to aim the gimbal in follow mode or strafe while spinning, **E/Q** for height, **J** for jump, **F** for the 90 rpm spin, **Space** to cancel the climb, and **R** to reset. In follow mode, the chassis aligns its forward axis with the measured gimbal heading. Press **F** again to return to follow. The controller uses the measured chassis heading and yaw rate to select an intercept of the held gimbal heading and brake into alignment. The drive command resumes once the yaw error and yaw rate have settled. Run the launcher with --legacy-step to use the 2 cm climb.

Replay the nominal 20 cm case with the same controller, or specify a fixed starting yaw or step distance.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B evaluate_climb20.py
```

The 20 cm climb uses the normal LQR for detect, contact and restand. The riser and
nosing/tread portions of tuck use PD. The wheel-to-step gap
triggers contact approach, sustained load on both wheels starts tuck, and
sustained deck support with centered wheels starts restand. The tuck reference
includes the riser, nosing and tread. Restand extends to nominal height and
commands zero speed. Both wheels must remain supported while leg length,
attitude, linear and angular speeds meet the settling thresholds for 0.50 s.

The contact approach targets 28° of rearward leg swing. The tuck reference
uses 84 ms for the first portion and 64 ms for the second. Deck support and
wheel position can extend the actual PD phase before restand.

The replay reports recovery time from first deck support to the beginning
of the successful settling window. Use `--yaw-deg` to replay the acceptance
cases at −1°, −0.5°, 0°, +0.5° and +1°.
