import pandas as pd
import pytest

SPAM = [
    "WINNER!! You have won a free prize. Call now to claim your cash",
    "Free entry in a weekly competition to win tickets. Text WIN to 80888",
    "URGENT: your mobile account has a prize waiting. Claim your reward today",
    "Congratulations! You have been selected for a free holiday. Reply YES",
    "Txt CASH to 81010 to receive your guaranteed loan offer now",
    "You have a new voicemail. Call 09061701444 to listen, premium rate",
    "Final notice: claim your free ringtone before it expires, text STOP to opt out",
    "Win a brand new iPhone for free! Click the link to claim your prize",
    "Latest offer: cheap loans with no credit check, call 0800 now",
    "Your cash award of 500 pounds is waiting. Reply CLAIM to collect",
    "Exclusive deal just for you: free gift card, claim before midnight",
    "You are a winner! Send a text to receive your free bonus points",
]

HAM = [
    "Ok lar, see you at dinner tonight",
    "Are we still meeting for lunch tomorrow?",
    "Sorry I was in class, I will call you later",
    "Can you pick up some milk on your way home",
    "Good morning, did you sleep well last night",
    "I am on my way, be there in ten minutes",
    "Thanks for the help with the project yesterday",
    "Dont forget the meeting at three in the office",
    "Lol that movie was so funny, we should watch another",
    "Call me when you finish work, I want to talk",
    "Ok see you soon then, drive safely",
    "Mum says hi and asks when you are visiting",
]


@pytest.fixture(scope="session")
def toy_frame() -> pd.DataFrame:
    texts = SPAM + HAM
    labels = [1] * len(SPAM) + [0] * len(HAM)
    return pd.DataFrame({"text": texts, "label": labels})


@pytest.fixture(scope="session")
def toy_filter(toy_frame):
    from spam_filter_game import build_filter

    return build_filter(toy_frame["text"], toy_frame["label"], seed=42)
