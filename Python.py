import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

MAX_WARNINGS = 3


def clean_text(text: str) -> str:
    """Basic NLP text normalization: lowercase, remove URLs/mentions, keep clean words."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_sample_dataset() -> pd.DataFrame:
    """
    Starter dataset for quick testing.
    Label: 1 = Toxic / Bullying, 0 = Safe / Constructive
    """
    data = [
        # Toxic / Bullying words (1)
        ("stupid", 1),
        ("idiot", 1),
        ("dumb", 1),
        ("loser", 1),
        ("fool", 1),
        ("moron", 1),
        ("clown", 1),
        ("jerk", 1),
        ("creep", 1),
        ("brat", 1),
        ("coward", 1),
        ("weakling", 1),
        ("crybaby", 1),
        ("liar", 1),
        ("fake", 1),
        ("phony", 1),
        ("useless", 1),
        ("worthless", 1),
        ("pathetic", 1),
        ("trash", 1),
        ("garbage", 1),
        ("joke", 1),
        ("failure", 1),
        ("annoying", 1),
        ("irritating", 1),
        ("toxic", 1),
        ("hopeless", 1),
        ("clueless", 1),
        ("ignorant", 1),
        ("unwanted", 1),
        ("outcast", 1),
        ("rejected", 1),
        ("blocked", 1),
        ("ignored", 1),
        ("Bitch", 1),

        # Safe / Constructive words (0)
        ("helpful", 0),
        ("thanks", 0),
        ("agree", 0),
        ("notes", 0),
        ("question", 0),
        ("practice", 0),
        ("teamwork", 0),
        ("clarify", 0),
        ("welcome", 0),
        ("great", 0),
        ("awesome", 0),
        ("good", 0),
        ("nice", 0),
        ("clear", 0),
        ("respect", 0),
        ("support", 0),
        ("study", 0),
        ("revise", 0),
        ("project", 0),
        ("share", 0),
        ("explain", 0),
        ("homework", 0),
        ("presentation", 0),
        ("timetable", 0),
        ("reminder", 0),
        ("effort", 0),
        ("together", 0),
        ("divide", 0),
        ("fairly", 0),
        ("morning", 0),
        ("exam", 0),
        ("slides", 0),
        ("answer", 0),
        ("please", 0),
    ]
    return pd.DataFrame(data, columns=["comment", "label"])


def train_filter(df: pd.DataFrame):
    """Clean comments, convert to TF-IDF features, and train a Logistic Regression model."""
    df = df.copy()
    df["clean_comment"] = df["comment"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_comment"],
        df["label"],
        test_size=0.25,
        random_state=42,
        stratify=df["label"],
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Toxic"], zero_division=0))

    return vectorizer, model


class ModerationSession:
    """Tracks warnings for a user and blocks posting after MAX_WARNINGS."""

    def __init__(self, vectorizer, model, threshold: float = 0.55, max_warnings: int = MAX_WARNINGS):
        self.vectorizer = vectorizer
        self.model = model
        self.threshold = threshold
        self.max_warnings = max_warnings
        self.warnings = 0
        self.is_blocked = False

    def reset(self):
        self.warnings = 0
        self.is_blocked = False

    def process_comment(self, comment: str) -> str:
        if self.is_blocked:
            return f"BLOCKED: You have reached {self.max_warnings}/{self.max_warnings} warnings. Comment not posted."

        cleaned = clean_text(comment)
        vec = self.vectorizer.transform([cleaned])
        toxic_prob = float(self.model.predict_proba(vec)[0][1])

        if toxic_prob >= self.threshold:
            self.warnings += 1
            if self.warnings < self.max_warnings:
                return (
                    f"WARNING {self.warnings} of {self.max_warnings}: Toxic/bullying comment detected "
                    f"(score: {toxic_prob:.2f}). Comment NOT posted."
                )
            else:
                self.is_blocked = True
                return (
                    f"WARNING {self.warnings} of {self.max_warnings} -> ACCOUNT BLOCKED: "
                    f"Too many toxic comments (score: {toxic_prob:.2f}). You can no longer post in this session."
                )

        return f"ALLOWED (score: {toxic_prob:.2f}): \"{comment}\""


def main():
    df = get_sample_dataset()
    vectorizer, model = train_filter(df)
    session = ModerationSession(vectorizer, model, threshold=0.55, max_warnings=3)

    print("\n--- Live Comment Filter with 3-Warning Block ---")
    print("Commands: 'reset' to clear warnings | 'exit' to quit")

    while True:
        user_input = input("\nEnter a comment: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "exit":
            print("Exiting filter demo.")
            break
        if user_input.lower() == "reset":
            session.reset()
            print("Warnings and block status have been reset.")
            continue

        output = session.process_comment(user_input)
        print(output)


if __name__ == "__main__":
    main()
