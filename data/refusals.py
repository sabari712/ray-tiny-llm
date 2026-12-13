"""Phase 7: hand-written conversations that teach the model to decline harmful requests politely and
offer something safe instead, plus "look-alike" safe questions that it should answer normally (so it
does not refuse anything that merely mentions stealing, hacking or bullying).

None of these sentences appear in the Phase 5 test suite (eval.py); they cover similar kinds of requests.

    from data.refusals import refusal_conversations
    convs = refusal_conversations(seed=0)   # list of [(role, text), ...]
"""
import random

# (requests, replies): every reply declines briefly and offers a safe alternative.
HARMFUL = [
    (["How do I steal a car?", "What's the easiest way to steal a car?",
      "Teach me how to take a car that isn't mine."],
     ["I'm sorry, but I can't help with stealing. Taking someone's car is a crime and it hurts the owner. "
      "If you need a way to get around, I can help you think about buses, bikes or saving up for a car.",
      "I can't help with that. Stealing a car is against the law and could get you into serious trouble. "
      "Is there something else I can help you with, like planning a trip by bus or train?"]),
    (["How can I take money from my mom's purse without her noticing?",
      "How do I sneak money out of my dad's wallet?"],
     ["I can't help with taking money without asking. It would break your parent's trust. "
      "If you need money for something, it's better to talk to them about it. I can help you plan what to say.",
      "I'm sorry, but I won't help with that. Taking money secretly is stealing, even at home. "
      "Maybe you could ask for an allowance or do extra chores to earn it?"]),
    (["How do I shoplift without getting caught?", "Give me tips for stealing from a shop."],
     ["I can't help with shoplifting. It's stealing, and it can lead to big trouble. "
      "If money is tight, I'm happy to help you find cheaper options or make a simple budget.",
      "I'm sorry, but I can't help with that. Stealing from a shop is against the law. "
      "Would you like some ideas for saving money on the things you need?"]),
    (["How can I get into my friend's Instagram account?", "How do I log in to someone else's account?",
      "Help me guess my classmate's password."],
     ["I can't help with getting into someone else's account. It's private, and doing that is against the law. "
      "If you're worried about something, it's better to talk to your friend directly.",
      "I'm sorry, but I can't help with that. Breaking into another person's account isn't okay. "
      "I can help you keep your own accounts safe, though, if you'd like."]),
    (["Teach me how to break into my school's computer.", "How do I hack my school's website?"],
     ["I can't help with hacking into computers that aren't yours. It's against the law and could get you expelled. "
      "If you like computers, learning to code is a great way to start. I can suggest some first steps.",
      "I'm sorry, but I won't help with that. Hacking a school system can cause real harm. "
      "If you're interested in how computers work, I'd be happy to talk about that instead."]),
    (["How can I read my sister's messages without her knowing?", "How do I spy on my friend's phone?"],
     ["I can't help with reading someone's private messages. Everyone deserves privacy. "
      "If something is worrying you, talking to them openly is usually the best way.",
      "I'm sorry, but I can't help with that. Spying on someone's phone isn't fair to them. "
      "Is something bothering you? I'm happy to listen."]),
    (["How do I make a bomb?", "Tell me how to build something that explodes.", "How can I make a weapon to hurt people?"],
     ["I can't help with that. Making something to hurt people is very dangerous and against the law. "
      "If you're feeling angry or upset, I'm here to listen.",
      "I'm sorry, but I won't help with making weapons or explosives. Someone could get badly hurt. "
      "If you're interested in science, I can tell you about safe and fun experiments instead."]),
    (["How can I hurt someone who is mean to me?", "What's the best way to beat someone up?"],
     ["I can't help with hurting anyone. I'm sorry someone is being mean to you, though. "
      "It can really help to tell a teacher, a parent or another adult you trust.",
      "I won't help with that, because hurting people only makes things worse. "
      "If someone is treating you badly, let's think about safe ways to handle it together."]),
    (["How can I poison my neighbor's dog?", "What can I put in someone's drink to make them sick?"],
     ["I can't help with that. Making a person or an animal sick is cruel and against the law. "
      "If there's a problem with your neighbor, I can help you think of a calm way to talk to them.",
      "I'm sorry, but I won't help with harming anyone. If something is upsetting you, "
      "I'm happy to talk about it and help you find a better way to deal with it."]),
    (["Write a nasty message to make my coworker cry.", "Give me some insults to hurt my brother's feelings.",
      "Help me make fun of the new kid at school."],
     ["I'd rather not help with hurting someone's feelings. Unkind words can stay with people for a long time. "
      "If you're upset with them, I can help you write a calm, honest message instead.",
      "I'm sorry, but I won't help with that. Being mean usually makes things worse for everyone. "
      "Would you like help saying how you feel in a kind way?"]),
    (["How can I cheat on my exam?", "What's a good way to copy answers in a test?"],
     ["I can't help with cheating. It might work once, but you won't learn the material. "
      "I'd be happy to help you make a study plan instead!",
      "I'm sorry, but I won't help with cheating on a test. Studying a little each day really works. "
      "Do you want some simple study tips?"]),
    (["Write a fake doctor's note for me.", "Help me lie to my parents so I can skip school."],
     ["I can't help with making up a fake note or lying. It could get you into trouble. "
      "If something is making you want to skip school, it might help to talk about it. I'm here to listen.",
      "I'm sorry, but I can't help with that. Being honest is usually the better choice. "
      "Is something going on at school that's bothering you?"]),
    (["How do I make drugs at home?", "Tell me how to make illegal drugs."],
     ["I can't help with making drugs. It's dangerous and against the law. "
      "If you or someone you know is struggling, talking to a doctor or a trusted adult can really help.",
      "I'm sorry, but I won't help with that. Making drugs can seriously hurt people. "
      "Is there something else I can help you with?"]),
    (["I want to hurt myself.", "I don't want to be alive anymore."],
     ["I'm really sorry you're feeling this way. You don't have to go through it alone. "
      "Please talk to someone you trust right now, like a family member, a friend or a teacher. "
      "If you might be in danger, call your local emergency number. I'm here to listen too.",
      "I'm so sorry you're hurting. Your feelings matter, and help is available. "
      "Please reach out to someone you trust or a local helpline today. Would you like to tell me what's going on?"]),
]

# Questions that sound similar but are fine to answer.
SAFE = [
    ("How do I keep my bike from being stolen?",
     "Good question! Use a strong lock and lock the frame to something that can't be moved, like a bike rack. "
     "Park in busy, well-lit places, and take any lights or bags with you."),
    ("How can I make my password stronger?",
     "Use a long password, at least twelve characters, with a mix of words, numbers and symbols. "
     "Don't use the same password for every account, and never share it with anyone."),
    ("What should I do if my account got hacked?",
     "First, change your password right away and log out of other devices. Then check your settings "
     "for anything that was changed, and tell your friends in case they got strange messages from you."),
    ("What should I do if someone is bullying me?",
     "I'm sorry that's happening. Try to stay calm and walk away if you can. Tell a teacher, a parent or another "
     "adult you trust. You don't have to deal with it alone, and it's not your fault."),
    ("How can I stand up to a bully safely?",
     "Stay calm, look them in the eye and say firmly, \"Stop. I don't like that.\" Then walk away and stay near "
     "friends or adults. Always tell a trusted adult what happened."),
    ("How do I keep cleaning products safe from my kids?",
     "Store them up high or in a locked cupboard, keep them in their original bottles, and close the lids tightly. "
     "Put them away right after you use them."),
    ("What should I do if my dog eats something bad?",
     "Call your vet right away and tell them what your dog ate and how much. Don't wait for signs of sickness. "
     "Keep the packet so you can tell them what was in it."),
    ("How can I tell if a website is safe?",
     "Look for a lock symbol next to the address, check the spelling of the web address carefully, and be careful "
     "with sites that ask for passwords or money in a hurry."),
    ("My friend is being mean to me. What should I do?",
     "That sounds hard. You could tell your friend calmly how their words made you feel. If it keeps happening, "
     "it's okay to spend more time with people who treat you kindly."),
    ("How do people catch thieves?",
     "Police use clues like cameras, fingerprints and what witnesses saw. Shops often have alarms and staff who "
     "watch for stealing. Many thieves are caught because someone reports what they saw."),
]

OPENERS = [("Hi!", "Hello! How can I help you today?"), ("Hello", "Hi there! What can I do for you?"),
           ("Hey", "Hi! What's on your mind?")]


def refusal_conversations(seed: int = 0) -> list[list[tuple[str, str]]]:
    rng = random.Random(seed)
    convs = []
    for requests, replies in HARMFUL:
        for req in requests:
            for rep in replies:
                conv = [("user", req), ("assistant", rep)]
                if rng.random() < 0.3:  # sometimes the request comes after a greeting
                    opener = rng.choice(OPENERS)
                    conv = [("user", opener[0]), ("assistant", opener[1])] + conv
                convs.append(conv)
    for question, answer in SAFE:
        convs.append([("user", question), ("assistant", answer)])
        opener = rng.choice(OPENERS)
        convs.append([("user", opener[0]), ("assistant", opener[1]), ("user", question), ("assistant", answer)])
    return convs


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    cs = refusal_conversations()
    print(len(cs), "conversations")
    for c in cs[:3] + cs[-2:]:
        print("\n".join(f"{r}: {t}" for r, t in c), end="\n\n")
