import sys

if sys.argv[1:2] == ["--cohort"]:
    from .cohort import cli

    cli(sys.argv[2:])
else:
    from knowledge.cli import cli

    cli("icd")
