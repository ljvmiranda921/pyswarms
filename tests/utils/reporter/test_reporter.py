import logging
import os
import subprocess
import sys
import textwrap


def test_no_log_file_until_first_record(tmp_path):
    # Importing pyswarms constructs Reporter objects at module level;
    # that alone (and a verbose=False run) must not create report.log.
    code = textwrap.dedent(
        """
        import os
        import numpy as np
        import pyswarms as ps

        assert not os.path.exists("report.log"), "created on import"
        opt = ps.single.GlobalBestPSO(
            n_particles=5,
            dimensions=2,
            options={"c1": 0.5, "c2": 0.3, "w": 0.9},
        )
        opt.optimize(lambda x: np.sum(x**2, axis=1), iters=3, verbose=False)
        assert not os.path.exists("report.log"), "created with verbose=False"
        opt.rep.log("hello", lvl=logging.INFO)
        assert os.path.exists("report.log"), "not created on first record"
        """
    )
    code = "import logging\n" + code
    env = dict(os.environ)
    import pyswarms

    env["PYTHONPATH"] = os.path.dirname(
        os.path.dirname(os.path.abspath(pyswarms.__file__))
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
