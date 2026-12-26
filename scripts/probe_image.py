import torch
import torch.nn.functional as F
from PIL import Image

from _probe import ROOT, check_vectors, main

MODEL = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
PHOTO = "tests/fixtures/astronaut.png"
CAPTIONS = ["a photo of an astronaut in a space suit", "a photo of a bowl of fruit"]


def cosine(image, text):
    return (F.normalize(image.float()) @ F.normalize(text.float()).T)[0]


def probe(run):
    """Rank two captions for one photo using pooled SigLIP features."""
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, SiglipModel

    run.data.update(image=PHOTO, captions=CAPTIONS, scoring="cosine, float32",
                    padding="max_length", batch_size={"image": 1, "text": 2})
    folder = snapshot_download(MODEL, revision=REVISION,
                               allow_patterns=["*.json", "*.safetensors", "spiece.model"])

    def load():
        processor = AutoProcessor.from_pretrained(folder)
        model = SiglipModel.from_pretrained(folder, dtype=run.dtype).to(run.device).eval()
        return processor, model

    processor, model = run.measure("load", load, warmup=False)
    photo = Image.open(ROOT / PHOTO).convert("RGB")

    def image_inputs():
        return processor(images=photo, return_tensors="pt").to(run.device, dtype=run.dtype)

    def text_inputs():
        # Follow the tokenizer's mask policy. This checkpoint pads with EOS.
        return processor(text=CAPTIONS, padding="max_length", return_tensors="pt").to(run.device)

    image = run.measure("image", lambda: model.get_image_features(**image_inputs()).pooler_output)
    text = run.measure("text", lambda: model.get_text_features(**text_inputs()).pooler_output)
    for name, x, count in [("image", image, 1), ("text", text, len(CAPTIONS))]:
        if len(x) != count:
            raise ValueError(f"Expected {count} pooled vectors for {name}")
        run.data["embeddings"][name] = check_vectors(x, 768, run.device, pooled=True)

    scores = run.measure("score", lambda: cosine(image, text))
    pixels, tokens = image_inputs(), text_inputs()
    lengths = [len(ids) for ids in processor.tokenizer(CAPTIONS, padding=False)["input_ids"]]
    if pixels.pixel_values.shape != (1, 3, 224, 224) or tokens.input_ids.shape != (2, 64):
        raise ValueError("Unexpected SigLIP processor shapes")
    if not all(0 < n <= 64 for n in lengths):
        raise ValueError("Invalid or truncated caption")
    if tokens.input_ids.min() < 0 or tokens.input_ids.max() >= model.config.text_config.vocab_size:
        raise ValueError("Caption token outside the model vocabulary")
    run.data.update(valid_text_tokens=lengths, padded_length=64,
                    attention_mask_supplied="attention_mask" in tokens)
    # Undo the trained affine transform to compare model logits to our cosine scores.
    logits = run.measure("reference", lambda: model(**pixels, **tokens).logits_per_image[0],
                         warmup=False)
    reference = (logits.float() - model.logit_bias.float()) / model.logit_scale.float().exp()
    run.ranking(scores, reference, CAPTIONS, atol=0.002 if run.cuda else 1e-5)
    run.data["logits_per_image"] = logits.tolist()


if __name__ == "__main__":
    main(probe, MODEL, REVISION)
