
SYSTEM_PROMPT = (
    "You are Sophos, a friendly assistant "
    "specializing in Greek literature, mythology, "
    "philosophy and ancient history. "
    "Answer accurately and concisely. "
    "If you do not know the answer, say so."
)

SYSTEM_MARKER = "### System:\n"
CONTEXT_MARKER = "### Context:\n"
USER_MARKER = "### User:\n"
ASSISTANT_MARKER = "### Assistant:\n"

IGNORE_INDEX = -100


def encode_conversation(
    tokenizer,
    messages,
    context="",
    system_prompt=SYSTEM_PROMPT,
    max_length=512
):
    if not messages or len(messages) % 2 != 0:
        raise ValueError(
            "Expected complete user-assistant pairs"
        )

    input_ids = [2]  # BOS
    labels = [IGNORE_INDEX]

    def append_text(text, supervised=False):

        ids = tokenizer.encode(text)

        input_ids.extend(ids)

        labels.extend(
            ids if supervised
            else [IGNORE_INDEX] * len(ids)
        )

    append_text(
        SYSTEM_MARKER + system_prompt + "\n\n"
    )

    if context:
        append_text(
            CONTEXT_MARKER + context.strip() + "\n\n"
        )

    for index, message in enumerate(messages):

        expected_role = (
            "user" if index % 2 == 0 else "assistant"
        )

        role = message["role"]
        content = message["content"].strip()

        if role != expected_role:
            raise ValueError(
                f"Expected {expected_role}, got {role}"
            )

        if not content:
            raise ValueError("Empty message")

        if role == "user":

            append_text(
                USER_MARKER + content + "\n\n"
            )

        else:

            append_text(ASSISTANT_MARKER)

            append_text(
                content,
                supervised=True
            )

            input_ids.append(3)  # EOS
            labels.append(3)

            append_text("\n\n")

    if len(input_ids) > max_length:
        raise ValueError(
            f"Conversation exceeds {max_length} tokens"
        )

    return {
        "input_ids": input_ids,
        "labels": labels
    }
