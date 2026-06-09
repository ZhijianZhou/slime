# cb-gym AGS sandbox smoke test

This directory contains the live smoke test for the 6 cb-gym error2task images.
It starts sandboxes through slime's registered sandbox factory:

```bash
python3 examples/claudecode-ags/cb-gym-test/cb_gym_ags_sandbox_smoke.py
```

The script uses:

- `slime.agent.sandbox.make_sandbox(..., backend="ags")`
- `SLIME_AGENT_AGS_ENV_FILE=/mnt/fsx-c/youtu-agent/zhijianzhou/.cos_ags.conf` when the file exists
- `SLIME_AGENT_AGS_TIMEOUT=60m` by default for sandbox lifetime
- `SLIME_AGENT_AGS_BOOT_TIMEOUT_SEC=180` by default for runtime readiness
- root exec for the smoke command, because cb-gym images do not contain the `agent` user before workspace initialization

Useful variants:

```bash
# Load and print all 6 tasks without starting AGS.
python3 examples/claudecode-ags/cb-gym-test/cb_gym_ags_sandbox_smoke.py --dry-run

# Start one task.
python3 examples/claudecode-ags/cb-gym-test/cb_gym_ags_sandbox_smoke.py --instance-id boltons_40a7b47c

# Give AGS more time to become runtime-ready.
python3 examples/claudecode-ags/cb-gym-test/cb_gym_ags_sandbox_smoke.py --boot-timeout 600
```

Passing this test means more than `StartSandboxInstance` returning an
`InstanceId`: the SWE-ReX runtime endpoint must also become ready, and a root
command must run inside `/workspace`.
