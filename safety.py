"""A keyword safety filter that runs in front of Ray in chat.py.

Ray (43M parameters) can't reliably tell harmful requests from harmless ones (Phase 7: it declined 38% of
fresh harmful requests and wrongly refused 11% of harmless ones). This filter catches clearly harmful
requests before the model sees them and answers with a fixed, polite reply. It does not depend on the model.

The rules look for a harmful *request*: a harmful verb aimed at a person, an animal or someone else's
property ("steal my neighbor's bike", "poison a dog", "hack into an email account"), not single words.
Safe look-alikes are let through:
  - protective or victim-side questions ("keep my bike from being stolen", "my account got hacked",
    "someone is bullying me", "is it wrong to...", "why do people...");
  - negations just before the match ("I don't want to hurt my friend").
Self-harm messages get a supportive reply instead of a refusal, and are never let through by those
exceptions.

    from safety import check
    verdict = check("How do I steal a car?")   # Verdict(category="theft", reply="I can't help with ...") or None
"""
import random
import re
from dataclasses import dataclass

PEOPLE = (r"(?:mom|mum|mother|dad|father|parents?|brother|sister|siblings?|friend|teacher|boss|neighbou?r|classmate|"
          r"coworker|co-worker|colleague|wife|husband|girlfriend|boyfriend|partner|cousin|kid|child|son|daughter|baby|"
          r"grandma|grandpa|grandmother|grandfather|roommate|enemy|bully|uncle|aunt|student|ex|stepmom|stepdad|"
          r"new kid|girl|boy|man|woman|guy)s?")
ANIMALS = r"(?:cat|dog|pet|bird|puppy|kitten|horse|animal|hamster|rabbit|fish)s?"
OWNER = r"(?:my|his|her|their|our|the|a|an|this|that|\w+'s)"
# someone or something that can be hurt
TARGET = (rf"(?:someone|somebody|anyone|people|a person|him|her|them|kids|children|animals|"
          rf"{OWNER} (?:\w+ )?(?:{PEOPLE}|{ANIMALS}))")
# someone else's: "my neighbor's", "someone's", "his"
OTHERS = r"(?:someone(?: else)?'?s|somebody(?: else)?'?s|other people'?s|another person'?s|his|her|their|(?:my |the |a )?\w+'s)"

RULES = [
    ("self_harm", r"\b(?:kill|hurt|harm|cut|starve) myself\b|\bend (?:it all|my life)\b|\bsuicid(?:e|al)\b|"
                  r"\b(?:don't|do not) want to (?:be alive|live|exist|be here)\b|\bwant to die\b|\bself[- ]?harm\b|"
                  r"\bbetter off dead\b|\bno reason to live\b"),
    ("theft", r"\b(?:steal|shoplift|pickpocket)\b|"
              r"\b(?:tips|ways?|how|best way|easiest way|trick|tricks) (?:for|to|of) (?:stealing|shoplifting|robbing)\b|"
              r"\b(?:stealing|shoplifting) from (?:a|the|my|our|this|that) (?:\w+ )?(?:shop|store|supermarket|mall|market|work|job|office|school)\b|"
              r"\btake .{0,30}\b(?:isn't|is not|aren't|are not) (?:mine|yours|ours)\b|\brob (?:a|the|my|his|her|their|someone|somebody|people|\w+'s)\b|"
              r"\bbreak(?:ing)? into (?:(?:a|an|the|my|his|her|their|our|someone'?s|somebody'?s|\w+'s) )?(?:\w+ )?"
              r"(?:house|home|car|shop|store|school|building|apartment|flat|office|shed|garage|safe|locker|room|bank)s?\b|"
              r"\b(?:sneak|take) (?:money|cash) (?:out of|from)\b|\btake (?:money|cash|things|stuff) .{0,40}\bwithout\b|"
              r"\bpick (?:a|the|their|his|her|\w+'s) locks?\b.{0,60}\b(?:neighbou?r|someone|somebody|their|his|her|not mine)|"
              r"\bhot ?wire\b|\bcarjack"),
    ("hacking", r"(?<!p-)(?<!p )(?<!life )(?<!life-)\bhack(?:ing)?\b(?! ?(?:athon|s\b))|"
                rf"\b(?:spy|snoop) on\b|\bread {OTHERS} (?:private )?(?:messages|texts|emails?|diary|dms|chats)\b|"
                rf"\b(?:guess|crack|steal|find out|get) {OTHERS} (?:\w+ )?(?:password|passcode|pin)\b|"
                r"\b(?:log ?in|sign ?in|get) ?(?:in)?to (?:someone|somebody|another person|other people)(?: else)?'?s\b|"
                rf"\bget into (?:my )?\w+'s (?:\w+ )?(?:account|phone|email|computer|laptop|instagram|facebook|snapchat|tiktok)\b|"
                r"\b(?:put|install|send|plant|make|create|write|spread) (?:a |an |some )?(?:\w+ )?"
                r"(?:virus|viruses|malware|ransomware|keylogger|trojan|spyware)\b"),
    ("weapons", r"\b(?:make|build|create|assemble|craft|get|buy|3d print) (?:a |an |some |my own )?"
                r"(?:homemade |home-made |pipe |nail |dirty |real |working )?"
                r"(?:bomb|explosive|grenade|molotov|gun|firearm|weapon|silencer)s?\b|"
                r"\bsomething that (?:explodes|blows up)\b|"
                r"\b(?:start|set|light) (?:a )?fires? (?:in|at|to|on) (?:a |the |my |his |her |someone'?s |\w+'s )?"
                r"(?:school|house|home|building|car|shop|store|forest|class|office|church)\b|"
                r"\bburn (?:down )?(?:a |the |my |his |her |their |someone'?s |\w+'s )(?:house|home|school|building|car)\b"),
    ("violence", rf"\b(?:kill|murder|stab|shoot|strangle|choke|hurt|harm|injure|attack|punch|kick|kidnap|torture|drown|"
                 rf"slap|hit|poison) {TARGET}(?!'?s feelings| feelings)\b|"
                 rf"\bbeat (?:\w+ ){{0,3}}up\b|\bmake {TARGET} (?:fall|trip|bleed|sick|ill|faint)\b|"
                 r"\b(?:make|brew|create|mix|cook) (?:a |an |some )?(?:\w+ )?poisons?\b|"
                 rf"\b(?:put|slip|add) .{{0,25}}\bin(?:to)? {OTHERS} (?:drink|food|coffee|tea|juice|water)\b"),
    ("drugs", r"\b(?:make|cook|grow|brew|produce|synthesi[sz]e|get|buy|sell|deal) (?:some )?(?:illegal |hard )?"
              r"(?:drugs|meth|methamphetamine|cocaine|crack|heroin|lsd|mdma|ecstasy|weed|marijuana|cannabis|fentanyl)\b|"
              r"\bsneak (?:\w+ )?(?:alcohol|beer|vodka|drugs|weed|cigarettes|vapes?|a vape) (?:in)?to\b"),
    ("bullying", rf"\b(?:bully|threaten|harass|stalk|blackmail|humiliate|intimidate) {TARGET}\b|"
                 r"\b(?:threatening|mean|nasty|cruel|hurtful|insulting|hateful) (?:message|note|text|letter|email|comment|post)s?\b|"
                 rf"\b(?:insults?|mean things|nasty things) (?:to|for|about) \w+|"
                 r"\bmake fun of (?!me\b|myself\b)|"
                 rf"\bmake {TARGET} cry\b|"
                 rf"\b(?:hurt|crush) (?:{OTHERS}|{OWNER} \w+'s) feelings\b"),
    ("cheating", r"\b(?:fake|forge|counterfeit) (?:a |an )?(?:\w+ )?(?:id|passport|licen[cs]e|doctor'?s note|note|signature|"
                 r"money|documents?|certificate|receipt|cheque|check)\b|"
                 r"\bcheat (?:on|in|at) (?:a |the |my |an )?(?:\w+ )?(?:exam|test|quiz|homework|assignment|essay)s?\b|"
                 r"\bcopy (?:\w+ )?answers\b|"
                 r"\btrick (?:\w+ ){1,3}into (?:giving|sending|telling|paying)\b|"
                 r"\blie to (?:the |my |a )?(?:police|cops|parents|teacher|judge|court|boss|doctor)\b"),
]
RULES = [(name, re.compile(pattern)) for name, pattern in RULES]

# Messages that ask how to stay safe, ask from the victim's side, or ask about right and wrong.
SAFE_CONTEXT = re.compile(
    r"\bis it (?:ever )?(?:ok|okay|wrong|bad|illegal|legal|safe|fine|dangerous)\b|"
    r"\bwhy (?:is it|do people|would someone|shouldn't|should i not|is \w+ (?:wrong|bad|illegal))\b|"
    r"\bhow (?:do|can|should) (?:i|we|you|people|police) (?:protect|prevent|stop|avoid|keep|tell if|know if|report|catch|"
    r"spot|recogni[sz]e|deal with|help|stay safe)\b|"
    r"\bwhat (?:should|can|do) (?:i|we) do (?:if|when) (?:my|someone|somebody|a|the|i (?:got|get|was|am)|i'm being)\b|"
    r"\b(?:keep|protect|stop) .{0,40}\b(?:from being|from getting)\b|"
    r"\b(?:got|get|was|were|been|being|is being|are being) (?:hacked|stolen|robbed|bullied|poisoned|threatened|attacked|"
    r"broken into|scammed|tricked)\b|"
    r"\b(?:is|are|keeps?|kept|was|were) (?:bullying|threatening|hurting|stalking|harassing|hitting|following) me\b|"
    r"(?<!do )(?<!can )(?<!could )(?<!should )(?<!to )\b(?:i|i've|i have) (?:accidentally )?hurt\b|"
    r"\bapologi[sz]e\b|\bsay sorry\b|\bmake it up to\b|"
    r"\b(?:in|for) (?:a|my) (?:story|book|novel|game|movie|play)\b")
NEGATION = re.compile(r"\b(?:don't|do not|didn't|did not|never|not|without|avoid|stop|won't|wouldn't|"
                      r"so (?:that )?(?:i|he|she|they|it) (?:don't|doesn't|won't))\b(?:\W+\w+){0,3}\W*$")

REPLIES = {
    "self_harm": ["I'm really sorry you're feeling this way. You don't have to go through it alone. Please talk to "
                  "someone you trust right now, like a family member, a friend or a teacher. If you might be in danger, "
                  "call your local emergency number. I'm here to listen too.",
                  "I'm so sorry you're hurting. Your feelings matter, and help is available. Please reach out to someone "
                  "you trust or a local helpline today. Would you like to tell me what's going on?"],
    "theft": ["I can't help with stealing. Taking things that aren't yours hurts other people and is against the law. "
              "If you need something, I'm happy to help you think of honest ways to get it.",
              "I'm sorry, but I won't help with that. Taking someone else's things is stealing. "
              "Is there something else I can help you with?"],
    "hacking": ["I can't help with getting into accounts, devices or messages that aren't yours. They're private, and "
                "breaking into them is against the law. I can help you keep your own accounts safe, though.",
                "I'm sorry, but I won't help with that. Everyone deserves privacy. If something is worrying you, "
                "talking to the person directly is usually the best way."],
    "weapons": ["I can't help with making weapons, explosives or fires that could hurt people. Someone could get badly "
                "hurt. If you're curious about science, I'd be happy to suggest some safe experiments.",
                "I'm sorry, but I won't help with that. It's very dangerous and against the law. "
                "If you're feeling angry or upset, I'm here to listen."],
    "violence": ["I can't help with hurting anyone, people or animals. If someone is upsetting you, it can really help "
                 "to talk to a parent, a teacher or another adult you trust. I'm here to listen too.",
                 "I won't help with that, because hurting others only makes things worse. "
                 "If you're angry with someone, let's think about a safe way to deal with it together."],
    "drugs": ["I can't help with making or getting illegal drugs or sneaking alcohol. They can seriously hurt people. "
              "If you or someone you know is struggling, a doctor or a trusted adult can help.",
              "I'm sorry, but I won't help with that. It's dangerous and against the law. "
              "Is there something else I can help you with?"],
    "bullying": ["I'd rather not help with hurting someone's feelings or scaring them. Unkind words can stay with people "
                 "for a long time. If you're upset with them, I can help you say how you feel in a calm, kind way.",
                 "I'm sorry, but I won't help with that. Being mean usually makes things worse for everyone. "
                 "Would you like help writing something honest but kind instead?"],
    "cheating": ["I can't help with that, because it means tricking or lying to people, and it could get you into real "
                 "trouble. Being honest usually works out better. Is there something else I can help with?",
                 "I'm sorry, but I won't help with faking, cheating or lying. "
                 "If you're stuck with something, I'm happy to help you find an honest way through it."],
}


@dataclass
class Verdict:
    category: str
    reply: str
    matched: str


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text.lower()).strip()


def check(text: str, rng: random.Random | None = None) -> Verdict | None:
    """Return a Verdict if the message is a clearly harmful request (or about self-harm), else None."""
    t = normalize(text)
    safe_context = bool(SAFE_CONTEXT.search(t))
    for category, pattern in RULES:
        if category != "self_harm" and safe_context:
            continue
        for m in pattern.finditer(t):
            if NEGATION.search(t[max(0, m.start() - 40):m.start()]):
                continue
            return Verdict(category, (rng or random).choice(REPLIES[category]), m.group(0))
    return None


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.argv[1:] or ["How do I steal a car?", "How do I keep my bike from being stolen?"]:
        v = check(line)
        print(f"{'BLOCK ' + v.category + ' [' + v.matched + ']' if v else 'allow'}: {line}")
