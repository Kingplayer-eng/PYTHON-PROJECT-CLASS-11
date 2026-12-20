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
        # Toxic / Bullying (1)
        ("you are so stupid nobody wants you here", 1),
        ("shut up loser go away", 1),
        ("you are pathetic and useless at this game", 1),
        ("nobody likes you stop posting", 1),
        ("what an idiot you have zero brain", 1),
        ("you look trash in that photo", 1),
        ("delete your account nobody cares about you", 1),
        ("stop being such a crybaby weakling", 1),
        ("you are a total joke and a failure", 1),
        ("leave the group you are annoying", 1),
        ("why are you always so dumb and slow", 1),
        ("you deserve to be mocked for that", 1),
        ("fuck",1     )

        # Safe / Constructive (0)
        ("great job on the presentation today", 0),
        ("can you explain how you solved question three", 0),
        ("i disagree with your point but here is another view", 0),
        ("good luck with the match tomorrow", 0),
        ("thanks for sharing these helpful notes", 0),
        ("nice artwork the colors look really balanced", 0),
        ("let us practice together before the exam", 0),
        ("i think we can improve this slide with a chart", 0),
        ("welcome to the study group feel free to ask questions", 0),
        ("that was a close game well played everyone", 0),
        ("could you send the homework link please", 0),
        ("awesome teamwork on the project", 0),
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
