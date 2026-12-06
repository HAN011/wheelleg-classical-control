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

The climb snapshot reaches and parks on the deck in the nominal case. The replay records a chassis impact during the climb and a VMC domain exit at an initial yaw of −1°. The replay reports the deck support interval and final speed using the experiment's parking criterion.
