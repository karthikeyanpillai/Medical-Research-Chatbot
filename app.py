"""Gradio entry point for the Medical-Llama3-8B educational chatbot."""
from __future__ import annotations

from typing import Iterator

import gradio as gr

from src.chatbot import MedicalChatbot
from src.config import settings
from src.safety import emergency_response

chatbot: MedicalChatbot | None = None


def get_chatbot() -> MedicalChatbot:
    global chatbot
    if chatbot is None:
        chatbot = MedicalChatbot()
        chatbot.load()
    return chatbot


def respond(message: str, history: list[dict]) -> Iterator[str]:
    message = (message or "").strip()
    if not message:
        yield "Please enter a question."
        return

    emergency = emergency_response(message)
    if emergency:
        yield emergency
        return

    try:
        yield from get_chatbot().stream_answer(message, history or [])
    except Exception as exc:
        print(f"[ERROR] Inference failed: {type(exc).__name__}: {exc}")
        yield (
            "I couldn't generate a response. Check the terminal for the error, "
            "verify your GPU memory and dependencies, and try again."
        )


with gr.Blocks(title=settings.app_title, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        f"# {settings.app_title}\n"
        "An educational medical-information chatbot powered by "
        f"`{settings.model_id}`.\n\n"
        "**Safety notice:** This tool is not a doctor and cannot diagnose, prescribe, "
        "or replace professional medical care. Do not enter personally identifying "
        "or confidential health information."
    )
    gr.ChatInterface(
        fn=respond,
        type="messages",
        examples=[
            "What is the difference between a viral and bacterial infection?",
            "What are common symptoms of iron deficiency?",
            "What questions should I ask my doctor about high blood pressure?",
        ],
        chatbot=gr.Chatbot(height=520, type="messages"),
        textbox=gr.Textbox(
            placeholder="Ask a general health-information question...",
            lines=2,
        ),
        title="Medical information assistant",
        description="Responses may be incomplete or incorrect. Verify important information with a qualified clinician.",
    )

if __name__ == "__main__":
    print("[INFO] Pre-loading model at startup...")
    get_chatbot()
    print("[INFO] Starting Gradio server...")
    demo.queue().launch(
        server_name=settings.host,
        server_port=settings.port,
        share=settings.share,
    )
