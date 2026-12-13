"""Preview or organize TRUST files on a Linux RunPod volume."""
import argparse
import os
from pathlib import Path
import sys


def active_job(paths):
    """Check visible Linux processes for training commands and open workspace paths."""
    for proc in Path("/proc").glob("[0-9]*"):
        if proc.name == str(os.getpid()):
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if any(os.path.basename(arg) in JOBS for arg in args):
                return proc.name
            for link in (proc / "cwd", *(proc / "fd").glob("*")):
                try:
                    target = Path(os.readlink(link))
                except OSError:
                    continue
                if any(path == target or path in target.parents for path in paths):
                    return proc.name
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return None


JOBS = {b"run_7b.sh", b"muse2.py", b"muse.py", b"tofu.py", b"tofu_v17.py",
        b"ou_muse2.py", b"ou_muse.py", b"ou.py", b"ou3.py"}


def move_item(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    if source.is_file():
        source.rename(destination)
        return
    # Create the relative link first so unsupported volumes fail before the move.
    temporary = source.with_name(f".{source.name}.link-{os.getpid()}")
    temporary.symlink_to(destination.relative_to(source.parent), target_is_directory=True)
    try:
        source.rename(destination)
        try:
            temporary.rename(source)
        except OSError:
            if not os.path.lexists(source):
                destination.rename(source)
            raise
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--apply", action="store_true", help="Move the listed items after training stops")
    args = parser.parse_args()
    root = args.workspace.resolve(strict=True)
    storage = root / "TRUST-data"
    layout = {
        "ou": "results",
        "ou_smoke": "smoke",
        "seeds_1_2": "legacy/seeds_1_2",
        "runpod_7b_seeds_1_2.zip": "uploads/runpod_7b_seeds_1_2.zip",
    }
    plan = []
    conflicts = []
    print("TRUST workspace" if args.apply else "Preview only. Use --apply to move files.")
    for name, relative in layout.items():
        source = root / name
        dest = storage / relative
        if storage.is_symlink() or dest.parent.is_symlink() or dest.is_symlink():
            conflicts.append(f"Unexpected link at or above {dest}")
            continue
        if source.is_symlink():
            if source.resolve() == dest and dest.is_dir():
                print(f"Linked   {name} -> {dest.relative_to(root)}")
            else:
                conflicts.append(f"Unexpected link at {source}")
            continue
        if not source.exists():
            continue
        if os.path.lexists(dest):
            conflicts.append(f"Both {source} and {dest} exist")
            continue
        if name.endswith(".zip"):
            recognized = source.is_file()
        elif name == "seeds_1_2":
            recognized = (source / "run_7b.sh").is_file()
        else:
            recognized = any((source / sub).is_dir() for sub in ("muse", "muse2"))
        if not recognized:
            print(f"Skip     {name} (unrecognized contents)")
            continue
        print(f"Move     {name} -> {dest.relative_to(root)}")
        plan.append((source, dest))
    if conflicts:
        parser.error("\n".join(conflicts))
    if not plan:
        print("No pending moves.")
        return
    if not args.apply:
        return
    if sys.platform != "linux":
        parser.error("Apply this on the Linux pod.")
    pid = active_job([source for source, _ in plan])
    if pid:
        parser.error(f"Process {pid} may be using these files. Finish active runs and leave their folders first.")
    for source, dest in plan:
        move_item(source, dest)
        print(f"Moved    {source.name} -> {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
