"""Lets `python -m mltool ...` work without installing the package."""
from mltool.cli import main

raise SystemExit(main())
