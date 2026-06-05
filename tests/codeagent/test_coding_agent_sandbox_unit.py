from examples.coding_agent_rl.sandbox import _eval_cmd_script_body, _testbed_conda_activation_script


def test_eval_cmd_activates_testbed_conda_before_pytest():
    body = _eval_cmd_script_body("/testbed", "python -m pytest -q astropy/utils/tests/test_misc.py")

    assert "source /opt/miniconda3/bin/activate" in body
    assert "conda activate testbed" in body
    assert body.index("conda activate testbed") < body.index("python -m pytest")
    assert 'if [ "$_SLIME_TESTBED_ACTIVE" != "1" ]' in body


def test_testbed_conda_activation_does_not_shadow_active_env():
    script = _testbed_conda_activation_script()

    assert "export PATH=/opt/miniconda3/bin:$PATH" in script
    assert script.index('if [ "$_SLIME_TESTBED_ACTIVE" != "1" ]') < script.index(
        "export PATH=/opt/miniconda3/bin:$PATH"
    )
