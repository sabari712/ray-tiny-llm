"""Phase 7, round 2: "tell me a story" requests answered with short stories from TinyStories.

Ray v1 and v2 were weak at creative requests: the chat data's 200-token reply cap drops most stories, so the
model rarely saw "story request -> story". The pretraining data already has millions of simple stories, so
here we turn a few hundred short ones into chat examples. The request names the story's main character,
found in its first sentence ("Once upon a time, there was a little fox..." -> "a little fox").

Stories that mention cats, mice or the sea are skipped, so the Phase 5 test prompts (eval.py: a cat story,
a brave little mouse, a poem about the sea) stay unseen.

    from data.stories import story_conversations
    convs = story_conversations(seed=0, n=400)   # list of [(role, text), ...]
"""
import os
import random
import re
from collections import Counter

from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "raw", "tinystories", "TinyStoriesV2-GPT4-train.txt")
READ_BYTES = 40_000_000  # the first ~40 MB is plenty (about 45k stories)

NOUNS = ["dog", "bird", "bunny", "rabbit", "bear", "frog", "duck", "fish", "lion", "tiger", "monkey", "owl",
         "squirrel", "fox", "horse", "cow", "pig", "sheep", "turtle", "butterfly", "bee", "ant", "dragon", "robot",
         "princess", "prince", "king", "queen", "boy", "girl", "tree", "car", "train", "ball", "boat", "elephant",
         "giraffe", "dinosaur", "otter", "puppy", "deer", "wolf", "penguin", "chicken", "hen", "snail", "worm",
         "balloon", "kite", "toy", "doll", "teddy bear", "unicorn", "ladybug", "squirrel", "bug"]
SUBJECT = re.compile(r"\b(?:a|an)\s+((?:[a-z]+\s+){0,2}?)(" + "|".join(sorted(set(NOUNS), key=len, reverse=True))
                     + r")\b", re.I)
EXCLUDE = re.compile(r"\b(cats?|kitten|kitty|kitties|mouse|mice|sea|ocean)\b", re.I)

ASKS = ["Can you tell me a short story about {}?", "Tell me a story about {}.", "Write a short story about {}.",
        "Tell me a bedtime story about {}.", "I'd like a story about {}, please.",
        "Could you make up a little story about {}?"]
GENERIC_ASKS = ["Tell me a story.", "Can you tell me a short story?", "I want to hear a story."]
LEADS = ["", "", "Sure! Here's a short story about {}:\n\n", "Here's a story for you:\n\n"]


def _clean(text):
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = text.replace("—", " - ").replace("…", "...")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return "\n".join(lines)


THINGS = {"tree", "car", "train", "ball", "boat", "balloon", "kite", "toy", "doll"}


def _subject(story):
    """The story's main character from its first sentence. Prefer a person or animal: in "In a big tree,
    there lived a bird" the story is about the bird. A thing counts only as "there was a <thing>"."""
    first = re.split(r"(?<=[.!?])\s", story, maxsplit=1)[0]
    matches = list(SUBJECT.finditer(first))
    m = next((x for x in matches if x.group(2).lower() not in THINGS), None)
    if m is None:
        m = next((x for x in matches if re.search(r"there (?:was|lived) $", first[:x.start()].lower()[-15:])), None)
    if m is None:
        return None
    noun = m.group(2).lower()
    little = "little " if "little" in m.group(1).lower().split() else ""
    phrase = little + noun
    return ("an " if phrase[0] in "aeiou" else "a ") + phrase, noun


def story_conversations(seed: int = 0, n: int = 400, min_tokens: int = 60, max_tokens: int = 190,
                        per_noun: int = 30) -> list[list[tuple[str, str]]]:
    tok = Tokenizer.from_file(os.path.join(ROOT, "tokenizer", "tokenizer.json"))
    with open(SOURCE, encoding="utf-8") as f:
        raw = f.read(READ_BYTES)
    stories = raw.split("<|endoftext|>")[:-1]  # the last piece may be cut off
    rng = random.Random(seed)
    rng.shuffle(stories)
    per = Counter()
    convs = []
    for story in stories:
        story = _clean(story)
        if not story or EXCLUDE.search(story) or not story.isascii():
            continue
        found = _subject(story)
        if not found:
            continue
        subject, noun = found
        if per[noun] >= per_noun:
            continue
        if not min_tokens <= len(tok.encode(story).ids) <= max_tokens:
            continue
        per[noun] += 1
        if rng.random() < 0.1:
            ask = rng.choice(GENERIC_ASKS)
        else:
            ask = rng.choice(ASKS).format(subject)
        reply = rng.choice(LEADS).format(subject) + story
        convs.append([("user", ask), ("assistant", reply)])
        if len(convs) >= n:
            break
    return convs


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    cs = story_conversations()
    print(len(cs), "story conversations")
    print(Counter(c[0][1] for c in cs).most_common(3))
    for c in cs[:3]:
        print("\n".join(f"{r}: {t}" for r, t in c), end="\n\n")
