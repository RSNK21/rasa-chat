"""
Starter for the RaSa chat API on a Hugging Face Space (Gradio SDK).

The real code lives on GitHub (RSNK21/rasa-chat, branch website-api). This file fetches it
each time the Space starts and runs api.py, so to update the Space: push to GitHub, then
Settings -> Restart this Space.
"""

import os
import shutil
import subprocess
import sys

REPO = "https://github.com/RSNK21/rasa-chat.git"
BRANCH = os.environ.get("REPO_BRANCH", "website-api")
CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rasa-chat-code")

shutil.rmtree(CODE, ignore_errors=True)
subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, REPO, CODE], check=True)
os.chdir(CODE)
sys.path.insert(0, CODE)

import gradio as gr  # noqa: E402
import spaces  # noqa: E402
import uvicorn  # noqa: E402


@spaces.GPU(duration=5)
def _gpu_placeholder():
    """ZeroGPU Spaces must declare one GPU function to start. RaSa runs on CPU and never calls this."""
    return None


from api import app  # noqa: E402  (the FastAPI app: /health, /meta, /chat, /feedback, /usage)

with gr.Blocks(title="RaSa chat API") as info:
    gr.Markdown(
        "## RaSa chat API\n"
        "This Space answers the RaSa chat on [brahmavidya.co.in](https://brahmavidya.co.in), "
        "from the writings of Padma Shri Dr. R. Sathyanarayana.\n\n"
        "Status: [/health](/health)"
    )
    # ZeroGPU looks for a GPU function wired to the page; this hidden button is that wire.
    gr.Button("gpu", visible=False).click(_gpu_placeholder)

# The API routes come first; the small page above shows at the Space's front door.
# ssr_mode=False: on Spaces, Gradio would otherwise start a Node helper that takes the port.
app = gr.mount_gradio_app(app, info, path="/", ssr_mode=False)

if __name__ == "__main__":
    # Use the address the Space gives Gradio (on ZeroGPU it is not always 7860).
    uvicorn.run(
        app,
        host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )
