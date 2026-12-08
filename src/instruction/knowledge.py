
import hashlib


KNOWLEDGE = [
    (
        "mythology", "hesiod_homerica_collection",
        ["Who is Zeus?", "Tell me about Zeus.",
         "Who rules the Olympian gods?"],
        "Zeus is the ruler of the Olympian gods. "
        "He is associated with thunder and lightning."
    ),
    (
        "mythology", "hesiod_homerica_collection",
        ["Who is Cronus?", "Who was Zeus's father?"],
        "Cronus is a Titan and the father of Zeus. "
        "He swallowed his children because he feared "
        "being overthrown by one of them."
    ),
    (
        "mythology", "hesiod_homerica_collection",
        ["Who is Prometheus?", "Tell me about Prometheus."],
        "Prometheus is a figure in Greek mythology "
        "who stole fire for humanity and was punished "
        "by Zeus."
    ),
    (
        "mythology", "hesiod_homerica_collection",
        ["Who is Pandora?", "Tell me the story of Pandora."],
        "In Hesiod's account, Pandora opens a jar "
        "that releases troubles into the human world. "
        "Hope remains inside the jar."
    ),
    (
        "mythology", "hesiod_homerica_collection",
        ["Who is Athena?", "Tell me about Athena."],
        "Athena is a Greek goddess associated with "
        "wisdom, warfare and craftsmanship."
    ),
    (
        "mythology", "apollonius_argonautica",
        ["Who is Jason?", "Who led the Argonauts?"],
        "Jason led the Argonauts on their voyage "
        "in search of the Golden Fleece."
    ),
    (
        "mythology", "apollonius_argonautica",
        ["What is the Argonautica?",
         "What is the story of the Argonauts?"],
        "The Argonautica is an epic poem by "
        "Apollonius of Rhodes about Jason and "
        "the Argonauts seeking the Golden Fleece."
    ),
    (
        "mythology", "apollonius_argonautica",
        ["Who is Medea?", "How did Medea help Jason?"],
        "Medea is the daughter of King Aeetes. "
        "She uses her knowledge of magic to help "
        "Jason obtain the Golden Fleece."
    ),
    (
        "philosophy", "aristotle_nicomachean_ethics",
        ["What is virtue according to Aristotle?",
         "How does Aristotle describe moral virtue?"],
        "Aristotle describes moral virtue as a "
        "disposition developed through habit, "
        "involving appropriate choices and actions."
    ),
    (
        "philosophy", "aristotle_nicomachean_ethics",
        ["What is happiness according to Aristotle?",
         "Explain eudaimonia."],
        "Aristotle describes happiness as activity "
        "of the soul in accordance with virtue "
        "over a complete life."
    ),
    (
        "philosophy", "epictetus_enchiridion",
        ["What does Epictetus teach?",
         "Explain the main idea of the Enchiridion."],
        "Epictetus distinguishes between things "
        "within our control, such as our judgments "
        "and choices, and things outside our control."
    ),
    (
        "philosophy", "epictetus_enchiridion",
        ["What can we control according to Epictetus?",
         "Explain the Stoic idea of control."],
        "According to Epictetus, our judgments, "
        "desires and choices are within our control. "
        "External possessions and reputation are not."
    ),
    (
        "philosophy", "plato_phaedo",
        ["What is Plato's Phaedo about?",
         "Tell me about the Phaedo."],
        "The Phaedo is a dialogue by Plato describing "
        "the final hours of Socrates and discussing "
        "the immortality of the soul."
    ),
    (
        "philosophy", "aristotle_poetics",
        ["What is tragedy according to Aristotle?",
         "How does Aristotle define tragedy?"],
        "Aristotle describes tragedy as an imitation "
        "of a serious and complete action that "
        "arouses pity and fear."
    ),
    (
        "history", "thucydides_peloponnesian_war",
        ["Who was Thucydides?",
         "Who wrote about the Peloponnesian War?"],
        "Thucydides was an ancient Greek historian "
        "who wrote an account of the Peloponnesian War."
    ),
    (
        "history", "thucydides_peloponnesian_war",
        ["What was the Peloponnesian War?",
         "Who fought in the Peloponnesian War?"],
        "The Peloponnesian War was a conflict "
        "between Athens and Sparta and their allies."
    ),
    (
        "history", "xenophon_anabasis",
        ["What is Anabasis about?",
         "Tell me about Xenophon's Anabasis."],
        "Anabasis describes the expedition of Cyrus "
        "the Younger and the retreat of Greek "
        "mercenaries after his death."
    ),
    (
        "drama", "sophocles_oedipus_trilogy",
        ["Who is Oedipus?", "Tell me about Oedipus."],
        "Oedipus is a mythical king of Thebes "
        "who discovers that he unknowingly killed "
        "his father and married his mother."
    ),
    (
        "drama", "sophocles_oedipus_trilogy",
        ["Who is Antigone?", "Tell me about Antigone."],
        "Antigone is the daughter of Oedipus. "
        "In Sophocles' play, she defies Creon's "
        "order by burying her brother Polynices."
    )
]


CONVERSATIONS = [
    (
        "mythology", "hesiod_homerica_collection",
        [
            ("Who is Cronus?",
             "Cronus is a Titan and the father of Zeus."),
            ("Why did he swallow his children?",
             "He feared that one of his children "
             "would overthrow him."),
            ("Did Zeus escape?",
             "Yes. Rhea hid Zeus and gave Cronus "
             "a stone wrapped in swaddling clothes.")
        ]
    ),
    (
        "mythology", "apollonius_argonautica",
        [
            ("Who was Jason?",
             "Jason was the leader of the Argonauts."),
            ("What was he searching for?",
             "He was searching for the Golden Fleece."),
            ("Who helped him obtain it?",
             "Medea helped him through her knowledge "
             "of magic.")
        ]
    ),
    (
        "philosophy", "epictetus_enchiridion",
        [
            ("What does Epictetus teach?",
             "He teaches us to distinguish what "
             "we control from what we cannot control."),
            ("Can I control other people's opinions?",
             "No. Their opinions are outside your "
             "control, but your own judgments "
             "and choices are within your control.")
        ]
    ),
    (
        "philosophy", "plato_phaedo",
        [
            ("What is the Phaedo?",
             "It is a dialogue by Plato about "
             "the final hours of Socrates."),
            ("What philosophical topic does it discuss?",
             "It discusses the immortality of the soul.")
        ]
    )
]


def make_record(category, source, messages, group):

    fingerprint = repr(messages)

    return {
        "id": hashlib.sha256(
            fingerprint.encode("utf-8")
        ).hexdigest()[:24],
        "category": category,
        "task_type": (
            "natural_qa" if len(messages) == 2
            else "natural_multi_turn"
        ),
        "generation_method": "authored_seed",
        "source_document_ids": [source],
        "source_passage_id": None,
        "source_verified": False,
        "knowledge_group": group,
        "context": "",
        "evidence": "",
        "messages": messages
    }


def generate_knowledge_examples():

    for index, (category, source, questions, answer) in enumerate(
        KNOWLEDGE
    ):

        for question in questions:

            yield make_record(
                category,
                source,
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer}
                ],
                f"knowledge_{index}"
            )

    for index, (category, source, turns) in enumerate(
        CONVERSATIONS
    ):

        messages = []

        for question, answer in turns:

            messages.extend([
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer}
            ])

        yield make_record(
            category,
            source,
            messages,
            f"conversation_{index}"
        )
