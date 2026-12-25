"""Backwards-compatible entry point for the multi-policy width benchmark."""
from .batched_training import benchmark, main

__all__ = ['benchmark', 'main']

if __name__ == '__main__':
    raise SystemExit(main())
