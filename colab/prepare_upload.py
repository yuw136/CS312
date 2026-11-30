"""Build the small code archive to upload to MyDrive/CS312/code/."""

from pathlib import Path

from colab.workspace import write_code_zip


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "colab_notebooks" / "CS312-code.zip"
    write_code_zip(root, destination, prefix="CS312")
    print(destination)


if __name__ == "__main__":
    main()
