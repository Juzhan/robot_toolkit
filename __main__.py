"""``python -m robot_toolkit`` is the task CLI, the same as ``rtk task``."""

from .tasks.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
