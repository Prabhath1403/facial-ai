# Skincare Diagnosis Chatbot Backend — Implementation Plan

## Context

Building a backend for a skincare e-commerce app (existing website + Android app).
The backend powers a chatbot that:
1. Talks to users about skin concerns (scoped strictly to skincare — no off-topic conversation)
2. Accepts photo uploads and classifies the skin condition using a pre-trained EfficientNetV2-M model
3. Recommends products from the e-commerce catalog based on the detected condition
4. Uses the Grok API (x.ai, OpenAI-compatible SDK) as the conversational LLM, with function/tool
   calling to invoke the image classifier and product search as needed

## Non-negotiable safety requirement

If the classifier's top predicted class is `malignant` (or any class name indicating a
possible cancerous/pre-cancerous lesion), the backend must HARD-CODE a bypass of the normal
recommendation flow — regardless of confidence score, regardless of what the LLM decides to say.

Similarly, if classifier confidence is below a configurable threshold (default 0.6), treat
the result as "uncertain" and route to a dermatologist-referral response.

## Architecture

```
[Website / Android App]
        |
        v
   POST /chat  (single endpoint both clients call)
        |
        v
[FastAPI Backend]
    |-- Conversation Manager (per-user message history)
    |-- Grok API client (tool-calling enabled)
    |-- Tool: classify_skin_image  --> calls the local EfficientNetV2-M model
    |-- Tool: search_products      --> queries product catalog (stub for now)
    |-- Escalation Guard           --> hard-coded safety check on classifier output
    |-- Image upload handler       --> POST /upload-image
```

## File architecture

```
skincare-chatbot-backend/
├── main.py
├── config.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
│
├── models/
│   └── skin_classifier.pt
│
├── schemas/
│   ├── __init__.py
│   ├── chat.py
│   ├── classifier.py
│   └── product.py
│
├── services/
│   ├── __init__.py
│   ├── classifier.py
│   ├── products.py
│   ├── llm_client.py
│   ├── conversation.py
│   └── system_prompt.py
│
├── routers/
│   ├── __init__.py
│   ├── chat.py
│   ├── upload.py
│   └── health.py
│
├── tools/
│   ├── __init__.py
│   └── tool_definitions.py
│
├── utils/
│   ├── __init__.py
│   └── image_preprocessing.py
│
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py
│   ├── test_products.py
│   ├── test_chat_endpoint.py
│   ├── test_image_flow.py
│   └── sample_images/
│
└── Dockerfile
```

## Checklist

- [x] Project scaffolding created (FastAPI app structure, `.env` handling, `requirements.txt`)
- [x] Classifier service built and loads checkpoint successfully at startup
- [x] Classifier service returns correct `{label, confidence, all_probabilities, escalate}` shape
- [x] Malignant / low-confidence hard-coded escalation logic implemented and unit-tested
- [x] Product recommendation service stub built with mock data matching real schema shape
- [x] Grok client wrapper implemented with tool-calling request/response loop
- [x] `classify_skin_image` tool schema defined and wired to the classifier service
- [x] `search_products` tool schema defined and wired to the product service
- [x] System prompt written and scoped correctly (skincare-only, intake flow, no diagnosis language)
- [x] Conversation manager implemented (per-user history, swappable storage interface)
- [x] `POST /chat` endpoint implemented and returns correct response shape
- [x] `POST /upload-image` endpoint implemented
- [x] `GET /health` endpoint implemented
- [x] Error handling added for Grok API failures
- [x] Error handling added for classifier/image errors
- [x] Unit tests written for classifier service
- [x] Unit tests written for escalation logic specifically
- [x] Integration test: text-only `/chat` conversation works end-to-end
- [x] Integration test: image-upload `/chat` conversation triggers classifier tool correctly
- [x] Integration test: malignant/low-confidence case correctly bypasses product recommendation
- [x] README written covering setup, env vars, run instructions, and safety-logic location

