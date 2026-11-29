"""Prompt format shared by the instruction dataset, fine-tuning, evaluation and app."""

SYSTEM_PROMPT = (
    "You are a helpful, polite customer support assistant for an online store. "
    "Answer the customer's question using the reference information when it is relevant. "
    "Give clear, step-by-step guidance and keep a friendly, professional tone."
)


def build_user_message(question: str, context: str | None = None) -> str:
    if context:
        return f"Reference information:\n{context}\n\nCustomer question: {question}"
    return f"Customer question: {question}"


def build_messages(question: str, context: str | None = None, answer: str | None = None) -> list[dict]:
    """Chat-format messages. Pass `answer` to build a training example."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, context)},
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages
