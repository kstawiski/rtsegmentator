"""rtseg-python: the bundled interpreter with the part of Python's command line that the portal uses.

rtseg-python [-u -B -E -s -I -X option -W option] script.py | -c code | -m module [arguments]
"""
import multiprocessing
import runpy
import sys
import traceback


def main(argv):
    isolated = False
    while argv:
        option = argv.pop(0)
        if option in ("-X", "-W"):
            argv[:1] = []
        elif option == "-c" and argv:
            code, sys.argv = argv[0], ["-c", *argv[1:]]
            if not isolated:
                sys.path.insert(0, "")
            module = type(sys)("__main__")
            sys.modules["__main__"] = module
            exec(compile(code, "<string>", "exec"), module.__dict__)
            return 0
        elif option == "-m" and argv:
            name, sys.argv = argv[0], argv
            if not isolated:
                sys.path.insert(0, "")
            runpy.run_module(name, run_name="__main__", alter_sys=True)
            return 0
        elif option.startswith("-"):
            letters = option[1:]
            if not letters or letters.startswith(("X", "W")):
                if letters:
                    continue
                break
            if letters.strip("uBEsISPOq"):
                break
            isolated |= "I" in letters or "P" in letters
        else:
            sys.argv = [option, *argv]
            if not isolated:
                from os.path import abspath, dirname
                sys.path.insert(0, dirname(abspath(option)))
            runpy.run_path(option, run_name="__main__")
            return 0
    print(__doc__.strip(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
