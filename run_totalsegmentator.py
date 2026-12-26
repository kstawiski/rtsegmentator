"""The TotalSegmentator program, but the folder of a model part appears only when all its files are there.

TotalSegmentator unpacks a download into its final place and later takes every existing folder for a complete one.
Here the download goes to a folder of its own, and a complete part moves to its place. An interrupted first run
then loses only the part that it was loading.
"""
import os
import shutil
import sys

from platform_support import replace_file

COMPLETE = ".rtsegmentator-complete"
UNPACKING = "new"  # Short, because Windows limits the length of a path.


def whole(download):
    def download_and_move(source, folder):
        new = folder / UNPACKING
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir()
        try:
            result = download(source, new)
            for part in list(new.iterdir()):
                if not part.is_dir() or (folder / part.name).exists():
                    continue
                (part / COMPLETE).touch()
                for path in part.rglob("*"):
                    if path.is_file():
                        with path.open("r+b") as file:
                            os.fsync(file.fileno())  # Otherwise the name can outlive the contents in a power failure.
                replace_file(part, folder / part.name, seconds=60)  # A virus scanner reads the large files first.
            return result
        finally:
            shutil.rmtree(new, ignore_errors=True)
    return download_and_move


def main():
    from totalsegmentator import libs
    for name in ("download_url_and_unpack", "download_model_with_license_and_unpack"):
        setattr(libs, name, whole(getattr(libs, name)))
    from totalsegmentator.bin.TotalSegmentator import main as program
    return program()


if __name__ == "__main__":
    sys.exit(main())
