"""Small controlled English corpus. Hold out complete stories, share grammar."""

from itertools import product
from pathlib import Path
from random import Random


def prepare(root: Path):
    names = "Lily Ben Tom Rose Max Mia Sam Lucy Anna Leo".split()
    colors = "red blue green yellow white orange".split()
    toys = "ball kite car boat bear train".split()
    places = ["garden", "park", "yard", "house", "forest", "village"]
    friends = ["a friend", "a little dog", "a small cat", "a rabbit"]
    stories = []
    for name, color, toy, place, friend in product(
        names, colors, toys, places, friends
    ):
        stories.append(
            f"Once upon a time, {name} had a {color} {toy}. "
            f"One day, {name} went to the {place} and met {friend}. "
            f"They played with the {toy} until it was time to go home. "
            f"{name} was happy.\n\n"
        )
    Random(42).shuffle(stories)
    root.mkdir(parents=True, exist_ok=True)
    for split, rows in [
        ("train", stories[1000:]),
        ("validation", stories[:500]),
        ("test", stories[500:1000]),
    ]:
        path = root / (split + ".txt")
        data = "".join(rows).replace("a orange", "an orange").encode()
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(path)
        path.write_bytes(data)


if __name__ == "__main__":
    prepare(Path("data/stories"))
