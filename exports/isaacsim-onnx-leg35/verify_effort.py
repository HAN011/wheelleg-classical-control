"""Verify ONNX effort against independently assembled NumPy channels."""
import json
import time

import numpy as np
import onnx

from policy_abi import GAINS, OBS_SIZE, Policy, ROOT, digest, read


LEG_AXES = (0, 1, 3, 4)
EXPECTED_LEG_LIMIT_NM = 35.0


def verify():
    model = ROOT / 'bundle/policy.onnx'
    onnx.checker.check_model(str(model), full_check=True)
    policy = Policy(model)
    rng = np.random.default_rng(290930)
    schedule = read(ROOT / 'gain_schedules.json')
    table = np.array([schedule['modes'][mode]['csl']['coefficients'] for mode in GAINS])
    limits = np.asarray(schedule['csl_lengths_m'])[[0, -1]]
    signs = np.array(read(ROOT / 'vmc-verification.json')['wheel_forward_signs'])
    n = 4096
    error = rng.normal(size=(n, 10)) * np.array([.2, .5, .6, 4, .45, 5, .45, 5, .3, 2])
    length = rng.uniform(.12, .37, size=(n, 2))
    angle = rng.uniform(-.8, .8, size=(n, 2))
    leg = length[:, :, None] * np.stack((np.sin(angle), -np.cos(angle)), axis=2)
    jac = rng.uniform(-.26, .26, size=(n, 2, 2, 2))
    force = rng.uniform(-160, 500, size=(n, 2))
    split = rng.uniform(-10, 10, size=(n, 1))
    spring = rng.uniform(-15, 15, size=(n, 4))
    wheel = rng.uniform(-4., 4., size=(n, 2))
    gain = np.arange(n) % len(GAINS)
    override = np.arange(n) // len(GAINS) % 2
    moment = rng.uniform(-45, 45, size=(n, 2))
    longitudinal = rng.uniform(-100, 100, size=(n, 2))
    mix = np.where(np.arange(n) // (2*len(GAINS)) % 2, .18, 1.)
    obs = np.column_stack((error,length,jac.reshape(n,8),leg.reshape(n,4),force,split,
                           spring,wheel,gain,override,moment,longitudinal,mix))
    assert obs.shape == (n, OBS_SIZE)

    expect = np.empty((n,6))
    terms = np.array(schedule['terms'])
    for i in range(n):
        l = length[i]
        basis = np.prod(np.clip(l,*limits) ** terms, axis=1)
        raw = (table[gain[i]] @ basis) @ error[i]
        wheels = wheel[i] if override[i] else -(raw[:2] + wheel[i]).clip(-5,5) * signs
        moments = (np.clip(raw[2:] + moment[i],-15,15) - .3*split[i]*[1.,-1.]).clip(-50,50)
        tangent = leg[i, :, [1,0]].T * [-1.,1.] / l[:,None]**2
        radial = leg[i] / l[:,None]
        virtual = radial * force[i,:,None] + tangent * moments[:,None] * mix[i]
        virtual[:,0] += longitudinal[i]
        legs = np.einsum('sij,si->sj', jac[i], virtual).ravel() + spring[i]
        expect[i] = [*legs[:2],wheels[0],*legs[2:],wheels[1]]
    raw_legs = expect[:, LEG_AXES]
    assert np.all(np.any(raw_legs > EXPECTED_LEG_LIMIT_NM, axis=0))
    assert np.all(np.any(raw_legs < -EXPECTED_LEG_LIMIT_NM, axis=0))
    expect[:, LEG_AXES] = np.clip(raw_legs, -EXPECTED_LEG_LIMIT_NM, EXPECTED_LEG_LIMIT_NM)
    candidate = policy(obs)
    assert np.all(np.abs(candidate[:, LEG_AXES]) <= EXPECTED_LEG_LIMIT_NM)
    max_error = np.max(np.abs(candidate-expect))
    assert max_error < 1e-4, max_error
    bad = obs[0].copy()
    bad[0] = np.nan
    try:
        policy(bad)
    except FloatingPointError:
        pass
    else:
        raise AssertionError('Accepted a nonfinite observation')
    bad = obs[0].copy()
    bad[10] = 0.
    try:
        policy(bad)
    except FloatingPointError as error:
        assert str(error) == 'Nonfinite ONNX output'
    else:
        raise AssertionError('Accepted a nonfinite effort')
    timings = []
    for x in obs[:1000]:
        start = time.perf_counter_ns()
        policy(x)
        timings.append((time.perf_counter_ns()-start)/1000.)
    receipt = dict(cases=n, gain_modes=list(GAINS), wheel_override_cases=int(override.sum()),
                   max_error_nm=float(max_error), onnx_sha256=digest(model),
                   onnx_provider=policy.session.get_providers(), nonfinite_input_rejected=True,
                   nonfinite_output_rejected=True, leg_joint_effort_limit_nm=EXPECTED_LEG_LIMIT_NM,
                   saturated_leg_values=int(np.sum(np.abs(candidate[:, LEG_AXES]) == EXPECTED_LEG_LIMIT_NM)),
                   batch1_median_us=float(np.median(timings)), batch1_p99_us=float(np.percentile(timings,99)))
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    verify()
