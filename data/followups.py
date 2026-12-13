"""Phase 7: templated multi-turn conversations that practise using what the user said earlier
("My name is Lily." ... "What is my name?" -> "Your name is Lily."), plus "you haven't told me yet"
answers so the model doesn't invent facts about the user.

The names and facts here deliberately avoid the ones in the Phase 5 test suite (eval.py):
no "Sam", no dog called "Max", no green, football, beach or cooking.

    from data.followups import followup_conversations
    convs = followup_conversations(seed=0, n=400)
"""
import random

NAMES = ["Lily", "Omar", "Priya", "Ben", "Mia", "Leo", "Aisha", "Tom", "Zara", "Noah", "Emma", "Ravi", "Chen",
         "Sofia", "Jack", "Nina", "Arjun", "Grace", "Hugo", "Maya"]
COLORS = {"blue": ["the sky", "the ocean", "blueberries"], "red": ["strawberries", "fire trucks", "apples"],
          "yellow": ["the sun", "bananas", "lemons"], "purple": ["grapes", "plums", "lavender flowers"],
          "orange": ["oranges", "carrots", "pumpkins"], "pink": ["flamingos", "cherry blossoms", "bubblegum"]}
PETS = {"cat": ["Whiskers", "Luna", "Simba", "Coco"], "rabbit": ["Snowy", "Thumper", "Daisy"],
        "parrot": ["Kiwi", "Rio", "Sunny"], "hamster": ["Peanut", "Nibbles", "Biscuit"],
        "dog": ["Buddy", "Rocky", "Bella", "Charlie"], "fish": ["Bubbles", "Goldie", "Finn"]}
FOODS = ["pizza", "pasta", "rice and curry", "apples", "ice cream", "tomato soup", "tacos", "noodles", "pancakes"]
PLACES = ["London", "Mumbai", "Tokyo", "Toronto", "Cairo", "Sydney", "Chennai", "Berlin", "a small village"]
HOBBIES = ["painting", "swimming", "reading books", "playing chess", "dancing", "gardening", "singing", "drawing"]
SIBLINGS = [("sister", n) for n in ["Anna", "Rosa", "Kavya", "Ella"]] + [("brother", n) for n in ["Dev", "Luke", "Sami", "Owen"]]

FILLERS = [  # an unrelated exchange in between, so the fact is a few turns back
    ("Can you tell me a fun fact?", "Sure! Octopuses have three hearts and blue blood."),
    ("What's a good name for a goldfish?", "How about Bubbles, Goldie or Captain Fin?"),
    ("Is it healthy to drink water every day?", "Yes! Your body needs water to work well, so drinking water every day is a great habit."),
    ("What's the weather like on the moon?", "The moon has no air, so there's no wind or rain. It's very hot in the sun and very cold in the shade."),
    ("Can you suggest a fun game to play?", "You could play twenty questions, I spy, or a simple word game like naming animals for each letter."),
]


def _fact(rng):
    kind = rng.choice(["name", "name", "color", "color2", "pet", "food", "place", "hobby", "age", "sibling"])
    if kind == "name":
        x = rng.choice(NAMES)
        return (rng.choice([f"My name is {x}.", f"Hi! I'm {x}.", f"Hello, my name is {x}."]),
                rng.choice([f"Nice to meet you, {x}!", f"Hi {x}! It's nice to meet you.", f"Hello, {x}! How can I help you today?"]),
                rng.choice(["What is my name?", "Do you remember my name?", "What did I say my name was?", "Who am I?"]),
                rng.choice([f"Your name is {x}.", f"You told me your name is {x}.", f"You're {x}!"]))
    if kind in ("color", "color2"):
        x = rng.choice(list(COLORS))
        thing = rng.choice(COLORS[x])
        stated = rng.choice([f"My favorite color is {x}.", f"I really like the color {x}."])
        ack = rng.choice([f"{x.capitalize()} is a lovely color!", f"Nice choice! {x.capitalize()} is a great color."])
        if kind == "color":
            return (stated, ack, rng.choice(["What is my favorite color?", "Do you remember my favorite color?"]),
                    rng.choice([f"Your favorite color is {x}.", f"You said your favorite color is {x}."]))
        return (stated, ack, rng.choice(["Can you name something that is my favorite color?",
                                         "What is something that has my favorite color?"]),
                f"Sure! {thing[0].upper() + thing[1:]} {'is' if thing.startswith('the ') else 'are'} {x}.")
    if kind == "pet":
        animal = rng.choice(list(PETS))
        x = rng.choice(PETS[animal])
        return (rng.choice([f"I have a {animal} named {x}.", f"My {animal} is called {x}."]),
                rng.choice([f"{x} sounds like a wonderful {animal}!", f"Aww, I love the name {x}!"]),
                rng.choice([f"What is my {animal}'s name?", f"Do you remember my {animal}'s name?", "What is my pet called?"]),
                rng.choice([f"Your {animal} is named {x}.", f"Your {animal}'s name is {x}."]))
    if kind == "food":
        x = rng.choice(FOODS)
        return (rng.choice([f"My favorite food is {x}.", f"I love eating {x}."]),
                rng.choice([f"Yum, {x} is delicious!", f"Yum, {x}! That sounds tasty."]),
                rng.choice(["What is my favorite food?", "Do you remember what food I love?"]),
                rng.choice([f"Your favorite food is {x}.", f"You love {x}!"]))
    if kind == "place":
        x = rng.choice(PLACES)
        return (rng.choice([f"I live in {x}.", f"I'm from {x}."]),
                rng.choice([f"{x[0].upper() + x[1:]} sounds like a nice place!", f"That's great! How do you like living in {x}?"]),
                rng.choice(["Where do I live?", "Do you remember where I live?"]),
                rng.choice([f"You live in {x}.", f"You told me you live in {x}."]))
    if kind == "hobby":
        x = rng.choice(HOBBIES)
        return (rng.choice([f"I love {x}.", f"My hobby is {x}."]),
                rng.choice([f"{x.capitalize()} is a wonderful hobby!", f"That's great! {x.capitalize()} is so much fun."]),
                rng.choice(["What is my hobby?", "What do I love doing?"]),
                rng.choice([f"You love {x}.", f"Your hobby is {x}."]))
    if kind == "age":
        x = rng.randint(7, 70)
        return (f"I am {x} years old.", rng.choice(["Thanks for telling me!", f"{x} is a great age!"]),
                rng.choice(["How old am I?", "Do you remember how old I am?"]), f"You are {x} years old.")
    rel, x = rng.choice(SIBLINGS)
    return (f"My {rel}'s name is {x}.", rng.choice([f"{x} is a lovely name!", f"That's nice! Do you and {x} get along?"]),
            rng.choice([f"What is my {rel}'s name?", f"Do you remember my {rel}'s name?"]),
            rng.choice([f"Your {rel}'s name is {x}.", f"Your {rel} is called {x}."]))


UNKNOWN = [  # recall questions with nothing to recall: say so instead of making something up
    ("What is my name?", "You haven't told me your name yet. What should I call you?"),
    ("Do you remember my favorite color?", "You haven't told me your favorite color yet. What is it?"),
    ("What is my dog's name?", "I don't know yet, because you haven't told me. What's your dog called?"),
    ("Where do I live?", "You haven't told me where you live. I can only remember what you tell me in this chat."),
    ("How old am I?", "I don't know, because you haven't told me your age."),
]


def followup_conversations(seed: int = 0, n: int = 400) -> list[list[tuple[str, str]]]:
    rng = random.Random(seed)
    convs, seen = [], set()
    while len(convs) < n:
        stated, ack, question, answer = _fact(rng)
        conv = [("user", stated), ("assistant", ack)]
        if rng.random() < 0.5:  # half the time, the fact is two turns back
            filler_q, filler_a = rng.choice(FILLERS)
            conv += [("user", filler_q), ("assistant", filler_a)]
        conv += [("user", question), ("assistant", answer)]
        key = tuple(conv)
        if key not in seen:
            seen.add(key)
            convs.append(conv)
    for q, a in UNKNOWN:
        convs.append([("user", q), ("assistant", a)])
        convs.append([("user", "Hi!"), ("assistant", "Hello! How can I help you today?"), ("user", q), ("assistant", a)])
    return convs


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    cs = followup_conversations(n=6)
    for c in cs[:6] + cs[-1:]:
        print("\n".join(f"{r}: {t}" for r, t in c), end="\n\n")
