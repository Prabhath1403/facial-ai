#!/usr/bin/env python3
"""
Interactive Terminal Chatbot — AuraDerm

Loads the real classifier model and Gemini LLM, allowing you to load and test
any skin image file and chat interactively with the assistant.

Usage:
    python test_chatbot_terminal.py

Commands inside the chatbot:
    /load <path>  — load and analyse a new image file
    /image        — re-display classification results for the current image
    /reset        — clear conversation history and re-analyse the current image
    /quit         — exit the session
"""

import os
import sys
import uuid
import logging

# Ensure project root is on the Python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import settings
from services.classifier import SkinClassifier
from services.llm_client import GeminiClient
from services.system_prompt import SYSTEM_PROMPT

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,  # keep the chatbot output clean
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("chatbot")

# ── Colour helpers (ANSI) ───────────────────────────────────────────────────
CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RESET   = "\033[0m"


def banner():
    print(f"""
{CYAN}{BOLD}╔═══════════════════════════════════════════════════════════╗
║            AuraDerm  —  Terminal Chatbot Test              ║
╚═══════════════════════════════════════════════════════════╝{RESET}
{DIM}Commands:  /load <path>   /image   /reset   /quit{RESET}
""")


def print_classification(result, image_name: str = ""):
    """Pretty-print classifier output."""
    header = f"── Classification Result ({image_name}) ──" if image_name else "── Classification Result ──"
    print(f"\n{YELLOW}{BOLD}{header}──────────────────────────{RESET}")
    print(f"  Label      : {BOLD}{result.label}{RESET}")
    print(f"  Confidence : {result.confidence * 100:.2f}%")
    print(f"  Escalate   : {'⚠ YES' if result.escalate else '✓ No'}")
    if result.escalation_reason:
        print(f"  Reason     : {result.escalation_reason}")
    print(f"{DIM}  Top-5 probabilities:{RESET}")
    sorted_probs = sorted(result.all_probabilities.items(), key=lambda x: x[1], reverse=True)
    for name, prob in sorted_probs[:5]:
        bar = "█" * int(prob * 30)
        print(f"    {name:40s} {prob*100:6.2f}%  {bar}")
    print(f"{YELLOW}{'─' * 52}{RESET}\n")


def load_image_and_classify(image_path: str, classifier, gemini):
    """Load image from path, store in Gemini client, run classifier, and return (image_id, result)."""
    image_path = os.path.expanduser(image_path)
    if not os.path.isabs(image_path):
        image_path = os.path.join(PROJECT_ROOT, image_path)

    if not os.path.isfile(image_path):
        print(f"{RED}  ✗ Image file not found: {image_path}{RESET}")
        return None, None, None

    try:
        with open(image_path, "rb") as f:
            image_bytes = f.read()
    except Exception as err:
        print(f"{RED}  ✗ Error reading image file: {err}{RESET}")
        return None, None, None

    image_id = str(uuid.uuid4())
    gemini.store_image(image_id, image_bytes)
    result = classifier.predict(image_bytes)
    return image_path, image_id, result


def main():
    banner()

    # ── 1. Load classifier ──────────────────────────────────────────────────
    print(f"{GREEN}[1/3]{RESET} Loading EfficientNetV2-M classifier …")
    try:
        classifier = SkinClassifier(
            model_path=settings.MODEL_PATH,
            confidence_threshold=settings.CONFIDENCE_THRESHOLD,
            escalation_classes=settings.ESCALATION_CLASSES,
        )
    except Exception as exc:
        print(f"{RED}  ✗ Failed to load classifier: {exc}{RESET}")
        sys.exit(1)
    print(f"  ✓ Classifier ready (device={classifier.device})")

    # ── 2. Initialise Gemini client ────────────────────────────────────────
    print(f"{GREEN}[2/3]{RESET} Initialising Gemini LLM client …")
    gemini = GeminiClient(classifier=classifier)
    print(f"  ✓ Gemini client ready (model={settings.GEMINI_MODEL})")

    # ── 3. Prompt for initial image ─────────────────────────────────────────
    default_img = "test.webp"
    print(f"{GREEN}[3/3]{RESET} Select an image to analyse.")
    user_path = input(f"{YELLOW}Enter image path [default: {default_img}]: {RESET}").strip()
    if not user_path:
        user_path = default_img

    current_path, current_image_id, classification_result = load_image_and_classify(
        user_path, classifier, gemini
    )

    while not current_image_id:
        user_path = input(f"{YELLOW}Please enter a valid image path: {RESET}").strip()
        if not user_path:
            user_path = default_img
        current_path, current_image_id, classification_result = load_image_and_classify(
            user_path, classifier, gemini
        )

    print(f"  ✓ Image loaded: {current_path}")
    print_classification(classification_result, os.path.basename(current_path))

    # ── 4. Conversation loop ─────────────────────────────────────────────────
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"I've uploaded a photo of my skin for you to look at. "
                f"[User uploaded an image. Image reference ID: {current_image_id}]"
            ),
        },
    ]

    print(f"{CYAN}{BOLD}AuraDerm:{RESET} Analysing your image, please wait …\n")
    try:
        reply = gemini.chat(messages)
    except Exception as exc:
        print(f"{RED}  ✗ Gemini API error: {exc}{RESET}")
        reply = "(Could not reach Gemini API — continuing in offline mode.)"
    messages.append({"role": "assistant", "content": reply})
    print(f"{CYAN}{BOLD}AuraDerm:{RESET} {reply}\n")

    # Interactive REPL
    while True:
        try:
            user_input = input(f"{GREEN}{BOLD}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{DIM}Bye!{RESET}")
            break

        if not user_input:
            continue

        # ── Slash commands ───────────────────────────────────────────────
        if user_input.lower() == "/quit":
            print(f"{DIM}Exiting chatbot. Goodbye!{RESET}")
            break

        if user_input.lower().startswith("/load"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print(f"{RED}Usage: /load <image_path>{RESET}\n")
                continue

            new_path_req = parts[1].strip()
            print(f"\n{GREEN}Loading new image: {new_path_req} …{RESET}")
            new_path, new_id, new_result = load_image_and_classify(new_path_req, classifier, gemini)

            if new_id:
                current_path = new_path
                current_image_id = new_id
                classification_result = new_result
                print_classification(classification_result, os.path.basename(current_path))

                # Reset conversation or add turn for new image
                messages.append({
                    "role": "user",
                    "content": (
                        f"I have uploaded a new skin photo. "
                        f"[User uploaded an image. Image reference ID: {current_image_id}]"
                    ),
                })
                print(f"{CYAN}{BOLD}AuraDerm:{RESET} Analysing your new image, please wait …\n")
                try:
                    reply = gemini.chat(messages)
                except Exception as exc:
                    reply = f"(Error calling Gemini: {exc})"
                messages.append({"role": "assistant", "content": reply})
                print(f"{CYAN}{BOLD}AuraDerm:{RESET} {reply}\n")
            continue

        if user_input.lower() == "/reset":
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"I've uploaded a photo of my skin for you to look at. "
                        f"[User uploaded an image. Image reference ID: {current_image_id}]"
                    ),
                },
            ]
            print(f"{YELLOW}Conversation reset for current image ({os.path.basename(current_path)}).{RESET}\n")
            continue

        if user_input.lower() == "/image":
            print_classification(classification_result, os.path.basename(current_path))
            continue

        # ── Normal message ───────────────────────────────────────────────
        messages.append({"role": "user", "content": user_input})

        try:
            reply = gemini.chat(messages)
        except Exception as exc:
            reply = f"(Error calling Gemini: {exc})"

        messages.append({"role": "assistant", "content": reply})
        print(f"\n{CYAN}{BOLD}AuraDerm:{RESET} {reply}\n")


if __name__ == "__main__":
    main()
