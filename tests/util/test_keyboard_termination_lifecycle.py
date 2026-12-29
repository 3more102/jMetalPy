import subprocess
import sys


class TestKeyboardTerminationLifecycle:
    def test_should_not_keep_a_finished_process_alive(self):
        code = (
            "from jmetal.util.termination_criterion import StoppingByKeyboard; "
            "StoppingByKeyboard(); print('main finished', flush=True)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            try:
                # Leave stdin open without sending an Enter key. The background
                # input listener must not prevent normal process shutdown.
                return_code = process.wait(timeout=10)
                assert return_code == 0
                assert b"main finished" in process.stdout.read()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    def test_should_observe_enter_key_while_process_is_running(self):
        code = """
import time
from jmetal.util.termination_criterion import StoppingByKeyboard
criterion = StoppingByKeyboard()
deadline = time.monotonic() + 5
while not criterion.is_met and time.monotonic() < deadline:
    time.sleep(0.01)
assert criterion.is_met
print("criterion met", flush=True)
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            input=b"\n",
            capture_output=True,
            timeout=10,
            check=True,
        )
        assert b"criterion met" in result.stdout
