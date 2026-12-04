"""Unified Virtual Patient Builder viewer. Run with --help for configuration options."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "app.json"), help="Application configuration JSON.")
    parser.add_argument("--bundle", help="Override the input Bundle path, or latest.")
    parser.add_argument("--appearance", help="Override the initial appearance: default, latest, or a preset JSON path.")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--no-show", dest="no_show", action="store_true", help="Save an offscreen initial render and exit.")
    display.add_argument("--show", dest="no_show", action="store_false", help="Open the interactive viewer.")
    parser.set_defaults(no_show=None)
    args = parser.parse_args(argv)
    from application_config import read_config, resolve_input
    try:
        settings = read_config(args.config)
        # Config paths are relative to the project root; command-line paths use the current directory.
        bundle = resolve_input(args.bundle if args.bundle is not None else settings["bundle"], "latest",
                               Path.cwd() if args.bundle is not None else ROOT)
        appearance = resolve_input(args.appearance if args.appearance is not None else settings["appearance"], "default",
                                   Path.cwd() if args.appearance is not None else ROOT)
        no_show = args.no_show if args.no_show is not None else settings["no_show"]
        from patient_application import run_application
        command = subprocess.list2cmdline(["python", "app.py", *list(argv if argv is not None else sys.argv[1:])])
        run_application(bundle_path=bundle, appearance_path=appearance, no_show=no_show,
                        configuration={"file": str(Path(args.config).resolve()), "settings": settings,
                                       "resolved_bundle": bundle or "latest", "resolved_appearance": appearance or "default",
                                       "no_show": no_show}, window_size=settings["window_size"], command=command)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Application error: {error}\n")


if __name__ == "__main__":
    main()
