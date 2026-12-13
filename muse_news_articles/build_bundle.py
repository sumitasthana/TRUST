"""Build the standalone RunPod upload for the MUSE-News 7B seed runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    folder = Path(__file__).resolve().parent
    output = folder.parent / "runpod_7b_seeds_1_2.zip"
    files = [folder / name for name in
             ("run_7b.sh", "muse.py", "muse2.py", "run_progress.py", "report_gap.py")]
    files.append(folder.parent / "experiment_utils" / "experiment_common.py")
    with TemporaryDirectory(dir=output.parent) as temporary:
        archive = Path(temporary) / output.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
            for path in files:
                bundle.write(path, path.name)
        archive.replace(output)
    print(output)


if __name__ == "__main__":
    main()
