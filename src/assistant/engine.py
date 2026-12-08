
import re
import random

from pathlib import Path

from src.retrieval.search import HybridRetriever
from src.retrieval.reranker import retrieve_evidence
from src.retrieval.query import term_coverage
from src.retrieval.cache import CachedRetriever

class SophosAssistant:

    
    def __init__(
        self,
        index_directory=None,
        retriever=None,
        cached_retriever=None
    ):

        if retriever is None:

            if index_directory is None:
                raise ValueError(
                    "An index directory is required"
                )

            retriever = HybridRetriever(
                Path(index_directory)
            )

        self.retriever = retriever

        self.cached_retriever = (
            cached_retriever
            if cached_retriever is not None
            else CachedRetriever(
                self.retriever,
                maxsize=256
            )
        )

        self.history = []
        self.last_sources = []


    def detect_intent(self, message):

        text = message.casefold().strip()
        text = re.sub(r"[.!?]+$", "", text)

        if text in {
            "hello", "hi", "hey", "hey sophos",
            "good morning", "good evening",
            "greetings", "hello sophos"
        }:
            return "greeting"

        if text in {
            "who are you",
            "what is your name",
            "introduce yourself",
            "what can you help me with",
            "what are you designed to do"
        }:
            return "identity"

        if text in {
            "thanks", "thank you", "thank you sophos"
        }:
            return "gratitude"

        if text in {
            "who wrote this",
            "who wrote this work",
            "who is the author",
            "which work is that from",
            "what is your source",
            "where is that from"
        }:
            return "source_followup"

        if text in {
            "tell me more", "continue",
            "explain further", "more details"
        }:
            return "followup"

        if text in {
            "tell me a story",
            "tell me an ancient greek story",
            "tell me an anecdote",
            "give me a random passage"
        }:
            return "random_passage"

        if re.search(
            r"\b(?:favorite|favourite)\b",
            text
        ):
            return "uncertain"

        if re.search(
            r"\b(?:python program|"
            r"artificial intelligence|"
            r"stock market|weather forecast|"
            r"cryptocurrency|smartphone)\b",
            text
        ):
            return "out_of_domain"

        return "knowledge"

    def make_source(self, passage):

        return {
            "passage_id": passage["id"],
            "document_id": passage["document_id"],
            "title": passage["title"],
            "author": passage["author"],
            "url": passage.get("source_url"),
            "paragraph_start": passage["paragraph_start"],
            "paragraph_end": passage["paragraph_end"]
        }

    
    def extract_evidence(self, question, passage):

        text = passage["text"].strip()

        # Remove literary line references.
        text = re.sub(
            r"\(ll?\.\s*\d+(?:[-–]\d+)?\)",
            "",
            text
        )

        text = re.sub(r"\s+", " ", text).strip()

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text
        )

        candidates = []

        for index, sentence in enumerate(sentences):

            sentence = sentence.strip()

            if len(sentence.split()) < 5:
                continue

            if not sentence.endswith((".", "!", "?")):
                continue

            if sentence.endswith(
                ("ll.", "l.", "Mr.", "Dr.", "pp.")
            ):
                continue

            coverage = term_coverage(
                question, sentence
            )

            if coverage <= 0:
                continue

            candidates.append({
                "index": index,
                "text": sentence,
                "coverage": coverage
            })

        if not candidates:
            return None

        best = max(
            candidates,
            key=lambda item: item["coverage"]
        )

        return best["text"]


    def knowledge_response(self, question):

        results = self.cached_retriever.search(
            question,
            top_k=5
        )

        candidates = [
            item for item in results
            if item["query_coverage"] >= 0.35
            and not item["editorial_warning"]
        ]

        if not candidates:

            return (
                "I couldn't find sufficiently "
                "relevant evidence in my Greek "
                "literature collection. Could you "
                "rephrase your question?",
                []
            )

        
        best = None
        evidence = None
        best_score = float("-inf")

        for candidate in candidates:

            extracted = self.extract_evidence(
                question, candidate
            )

            if not extracted:
                continue

            coverage = term_coverage(
                question, extracted
            )

            score = (
                0.45 * candidate["rerank_score"]
                + 0.55 * coverage
            )

            if score > best_score:
                best = candidate
                evidence = extracted
                best_score = score

        if best is None:
            return (
                "I found related literary sources, "
                "but couldn't isolate a sufficiently "
                "relevant passage to answer your question.",
                []
            )


        answer = (
            "I found this potentially relevant "
            "passage in my collection:\n\n"
            f"“{evidence}”\n\n"
            f"Source: {best['title']}, "
            f"by {best['author']}."
        )

        return answer, [self.make_source(best)]

    def random_passage(self):

        candidates = [
            chunk for chunk in self.retriever.chunks
            if chunk["category"] == "mythology"
        ]

        if not candidates:
            return "No mythology passages found.", []

        passage = random.choice(candidates)

        answer = (
            "Here is a passage from Greek mythology:"
            "\n\n"
            f"“{passage['text']}”\n\n"
            f"Source: {passage['title']}, "
            f"by {passage['author']}."
        )

        return answer, [self.make_source(passage)]

    def respond(self, message):

        message = message.strip()

        if not message:
            return {
                "answer": "Please enter a question.",
                "intent": "empty",
                "sources": []
            }

        intent = self.detect_intent(message)
        sources = []

        if intent == "greeting":

            answer = (
                "Hello! I'm Sophos, your guide to "
                "Greek literature, mythology, "
                "philosophy and ancient history. "
                "What would you like to explore?"
            )

        elif intent == "identity":

            answer = (
                "I'm Sophos, an independently "
                "developed Greek literature assistant. "
                "I can help you explore ancient texts, "
                "discover mythology and find relevant "
                "philosophical passages with sources."
            )

        elif intent == "gratitude":

            answer = "You're welcome!"

        elif intent == "out_of_domain":

            answer = (
                "I specialize in Greek literature, "
                "mythology, philosophy and ancient "
                "history. That topic is outside "
                "my current knowledge collection."
            )

        elif intent == "uncertain":

            answer = (
                "I don't have verified evidence "
                "for that personal preference in "
                "my collection."
            )

        elif intent == "source_followup":

            if self.last_sources:

                sources = self.last_sources.copy()

                answer = "\n".join(
                    f"{source['title']} — "
                    f"{source['author']}"
                    for source in sources
                )

            else:

                answer = (
                    "We haven't discussed a literary "
                    "source yet."
                )

        elif intent == "followup":

            if self.last_sources:

                source = self.last_sources[0]

                answer = (
                    f"We were discussing "
                    f"{source['title']}. "
                    "Which part would you like "
                    "to explore further?"
                )

                sources = self.last_sources.copy()

            else:

                answer = (
                    "Which topic would you like "
                    "to explore?"
                )

        elif intent == "random_passage":

            answer, sources = self.random_passage()

        else:

            answer, sources = (
                self.knowledge_response(message)
            )

        if sources:
            self.last_sources = sources.copy()

        result = {
            "answer": answer,
            "intent": intent,
            "sources": sources
        }

        self.history.append({
            "user": message,
            "assistant": result
        })

        # Bound session memory.
        self.history = self.history[-20:]

        return result

    def reset(self):

        self.history.clear()
        self.last_sources.clear()
