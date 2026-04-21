import gradio as gr
from plate_function import detect_plate

with gr.Blocks() as demo:
    gr.Markdown("# 🚗 License Plate Detection System")
    gr.Markdown("## Deteksi plat nomor dari foto kendaraan.")
    gr.Markdown("Upload foto mobil untuk mendeteksi plat nomornya.")

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload foto mobil di sini!")
            predict_btn = gr.Button("DETECT!")
        with gr.Column():
            output_annotated = gr.Image(type="pil", label="Detection result...")
            output_crop     = gr.Image(type="pil", label="Crop plat...")
            output_summary  = gr.Textbox(label="summary", lines=4)
            status_box      = gr.HTML(label="Status message")

    predict_btn.click(
        fn=detect_plate,
        inputs=input_image,
        outputs=[output_annotated, output_crop, output_summary, status_box]
    )

demo.launch()