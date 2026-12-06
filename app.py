"""Recycling sorter: upload a photo, get the bin and see where the model looked."""
from pathlib import Path

import gradio as gr

from src.inference import classify, explain, load_bundle

ROOT = Path(__file__).parent
model, bundle = load_bundle(ROOT / "models" / "recycling_sorter.pt")
CLASSES = bundle["classes"]
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))


def sort_item(image):
    if image is None:
        return None, None, "Upload a photo or click an example below."
    probs = classify(model, image, CLASSES)
    top, conf = next(iter(probs.items()))
    if conf < 0.5:
        note = (f"**Not sure.** Best guess: {top} ({conf:.0%}). The model only knows "
                f"{', '.join(CLASSES)}, so it cannot say \"none of these\".")
    else:
        note = f"**{top.capitalize()}** ({conf:.0%} confident)."
    return probs, explain(model, image), note


with gr.Blocks(title="Recycling Sorter") as demo:
    gr.Markdown(
        "# Recycling Sorter\n"
        "Which bin does it go in? An EfficientNet-B0 pretrained on ImageNet, with a new final layer trained on "
        f"{bundle['n_train']} photos. Test accuracy {bundle['test_accuracy']:.0%}. "
        "Works best with one item on a plain background, like the training photos.")
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="pil", label="Your photo", sources=["upload", "webcam", "clipboard"])
            button = gr.Button("Sort it", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            label_out = gr.Label(num_top_classes=len(CLASSES), label="Probabilities")
            cam_out = gr.Image(label="Where the model looked (Grad-CAM)")
    gr.Examples(EXAMPLES, inputs=image_in, outputs=[label_out, cam_out, verdict], fn=sort_item,
                cache_examples=False)
    button.click(sort_item, inputs=image_in, outputs=[label_out, cam_out, verdict])
    image_in.upload(sort_item, inputs=image_in, outputs=[label_out, cam_out, verdict])

if __name__ == "__main__":
    demo.launch()
