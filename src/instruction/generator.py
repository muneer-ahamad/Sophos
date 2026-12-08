
import hashlib


def make_example(
    passage,
    task_type,
    messages,
    context=""
):

    content = "|".join(
        message["content"]
        for message in messages
    )

    example_id = hashlib.sha256(
        (
            passage["passage_id"]
            + task_type
            + content
        ).encode("utf-8")
    ).hexdigest()[:24]

    return {
        "id": example_id,
        "category": passage["category"],
        "task_type": task_type,
        "generation_method": "template",
        "source_document_ids": [
            passage["document_id"]
        ],
        "source_passage_id": passage["passage_id"],
        "source_paragraph_index": (
            passage["paragraph_index"]
        ),
        "evidence": passage["text"],
        "context": context,
        "messages": messages
    }


def pair(question, answer):

    return [
        {
            "role": "user",
            "content": question
        },
        {
            "role": "assistant",
            "content": answer
        }
    ]


def generate_examples(passage, nlp, rng):

    text = passage["text"]
    title = passage["title"]
    author = passage["author"]

    parsed = nlp(text)

    entities = sorted({
        entity.text.strip()
        for entity in parsed.ents
        if entity.label_ in {
            "PERSON", "GPE", "ORG", "NORP"
        }
        and 2 <= len(entity.text.strip()) <= 60
    })

    context = (
        f"Source: {title}\n"
        f"Author: {author}\n"
        f"Passage: {text}"
    )

    # Task 1: Literary passage presentation

    question = rng.choice([
        f"Share an excerpt from {title}.",
        f"Give me a passage from {title}.",
        f"Can you quote something from {title}?"
    ])

    answer = (
        f"Here is a passage from {title} "
        f"by {author}:\n\n{text}"
    )

    yield make_example(
        passage,
        "literary_excerpt",
        pair(question, answer),
        context
    )

    # Task 2: Source attribution

    question = rng.choice([
        "Who wrote the work in this context?",
        "Identify the author of this passage.",
        "Who is the author of this work?"
    ])

    yield make_example(
        passage,
        "source_attribution",
        pair(
            question,
            f"The author of {title} is {author}."
        ),
        context
    )

    # Task 3: Extractive contextual QA

    if entities:

        entity = rng.choice(entities)

        sentences = [
            sentence.text.strip()
            for sentence in parsed.sents
            if any(
                item.text.strip() == entity
                for item in sentence.ents
            )
        ]

        if sentences:

            evidence = sentences[0]

            question = rng.choice([
                f"What does this passage say about {entity}?",
                f"What information about {entity} is given here?",
                f"Find the statement concerning {entity}."
            ])

            answer = (
                f"The passage states: {evidence}"
            )

            yield make_example(
                passage,
                "extractive_qa",
                pair(question, answer),
                context
            )

            # Task 4: Multi-turn conversation

            messages = pair(
                question,
                answer
            )

            messages.extend(
                pair(
                    "Which work is that from?",
                    f"It is from {title} by {author}."
                )
            )

            yield make_example(
                passage,
                "multi_turn",
                messages,
                context
            )
