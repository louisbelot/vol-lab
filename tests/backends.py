import os

import pytest

from vollab import core

needs_core = pytest.mark.skipif(
    not core.available() and not os.environ.get("VOLLAB_REQUIRE_CORE"),
    reason="C++ core not built",
)
BACKENDS = ["numpy", pytest.param("cpp", marks=needs_core)]
