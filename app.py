import gradio as gr
import uvicorn
from web_app import app as fastapi_app

with gr.Blocks() as healthcheck_ui:
    gr.Markdown("VeriTrust E-KYC Engine")

app = gr.mount_gradio_app(fastapi_app, healthcheck_ui, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)