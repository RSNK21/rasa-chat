---
title: Dr Ra Sa Chatbot
emoji: 🎼
colorFrom: yellow
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
---

# RaSa chat API

Answers the RaSa chat on brahmavidya.co.in from the writings of Padma Shri Dr. R. Sathyanarayana.
The code is fetched from GitHub (RSNK21/rasa-chat, branch `website-api`) when the Space starts;
push there, then restart the Space to update it.

Space secrets: `OPENROUTER_API_KEY` (AI summaries; without it, passages only) and `ADMIN_TOKEN`
(feedback download and `/usage`). Optional: `AI_MODEL`, `DAILY_BUDGET_INR`, `REPO_BRANCH`.

A Brahmavidya project.
