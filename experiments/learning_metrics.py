"""Compatibility CLI for the packaged trace metric implementation."""
from glucoenv.learning.metrics import *  # noqa: F401,F403
from glucoenv.learning.metrics import main

if __name__ == '__main__':
    main()
