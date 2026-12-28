"""
`import autolens` does not load the heavy modules that only some features use.

A module-level import of one of them in any module `autolens` imports puts its cost on every process, so it belongs in
the functions which use it. So does an annotation which names a lazily loaded class of `autofit` (e.g.
`af.Aggregator`, which loads the database), unless the module has `from __future__ import annotations`.
"""

import subprocess
import sys


def test__importing_autolens_does_not_load_the_database_or_matplotlib():
    # A fresh process, because this one may have imported all of them already.
    script = (
        "import sys, autolens; "
        "names = ('sqlalchemy', 'autofit.database', 'matplotlib', 'scipy.ndimage'); "
        "print([name for name in names if name in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
