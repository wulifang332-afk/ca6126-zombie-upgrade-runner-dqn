"""Backward-compatible imports for the Zombie Upgrade Runner environment.

The project code now lives in the ``zombie_upgrade_runner`` package. This
module keeps the original course/test import path working:

    from env import ZombieUpgradeRunnerEnv
"""

from zombie_upgrade_runner.env import *  # noqa: F401,F403
