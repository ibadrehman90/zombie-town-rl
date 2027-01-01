"""Turns a picture with a plain light background into one the game can use.

    python art/cut_out.py art/my-zombie.jpg zombie

This writes art/zombie.png: the background is transparent, and the figure fills the square
with its feet at the bottom. The original is not changed. Names the game knows: art/README.md
"""

import argparse
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

SIZE = 512
MARGIN = 0.03  # empty space around the figure, as a share of the square
MARKER = (255, 0, 255)


def cut_out(picture, tolerance):
    """Only removes background that is connected to the edge, so light parts inside the
    figure, such as teeth and eyes, stay."""
    picture = picture.convert("RGB")
    # A border makes sure that the background is one connected area.
    framed = Image.new("RGB", (picture.width + 2, picture.height + 2), picture.getpixel((0, 0)))
    framed.paste(picture, (1, 1))
    filled = framed.copy()
    ImageDraw.floodfill(filled, (0, 0), MARKER, thresh=tolerance)
    difference = ImageChops.difference(filled, Image.new("RGB", filled.size, MARKER))
    figure = difference.convert("L").point(lambda value: 255 if value else 0)
    # Drop specks, and one pixel of the pale edge that JPG leaves around a figure.
    figure = figure.filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.MinFilter(3))
    framed.putalpha(figure)
    return framed.crop(figure.getbbox())


def fit(figure):
    """Centers the figure in a square, with its feet at the bottom."""
    room = round(SIZE * (1 - 2 * MARGIN))
    scale = room / max(figure.size)
    figure = figure.resize([round(side * scale) for side in figure.size], Image.Resampling.LANCZOS)
    square = Image.new("RGBA", (SIZE, SIZE))
    square.paste(figure, ((SIZE - figure.width) // 2, SIZE - round(SIZE * MARGIN) - figure.height))
    return square


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("picture", type=Path)
    parser.add_argument("name", help="what it is in the game, for example zombie")
    parser.add_argument("--tolerance", type=int, default=60,
                        help="higher removes more; lower it if parts of the figure disappear")
    args = parser.parse_args()

    result = Path(__file__).parent / f"{args.name}.png"
    if result.resolve() == args.picture.resolve():
        parser.error("this would overwrite the original. Rename it first")
    fit(cut_out(Image.open(args.picture), args.tolerance)).save(result)
    print(f"Saved {result}")


if __name__ == "__main__":
    main()
