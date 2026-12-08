
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.assistant.engine import SophosAssistant


def main():

    print("Loading Sophos...", flush=True)

    assistant = SophosAssistant(
        ROOT / "artifacts/retrieval"
    )

    print("\n" + "=" * 60)
    print("SOPHOS")
    print("Your guide to ancient Greek literature")
    print("=" * 60)

    print(
        "\nCommands: /exit, /reset, /sources\n"
    )

    print(
        "Sophos: Hello! What would you "
        "like to explore today?"
    )

    while True:

        try:

            message = input("\nYou: ").strip()

            if not message:
                continue

            if message == "/exit":

                print("Sophos: Farewell!")
                break

            if message == "/reset":

                assistant.reset()
                print("Conversation reset.")
                continue

            if message == "/sources":

                for source in assistant.last_sources:

                    print(
                        f"{source['title']} — "
                        f"{source['author']}"
                    )

                    print(source["url"])

                continue

            result = assistant.respond(message)

            print(
                "\nSophos:",
                result["answer"]
            )

            for index, source in enumerate(
                result["sources"], start=1
            ):

                print(
                    f"\n[{index}] {source['url']}"
                )

        except (KeyboardInterrupt, EOFError):

            print("\nSophos: Farewell!")
            break


if __name__ == "__main__":
    main()
