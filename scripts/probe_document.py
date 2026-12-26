import torch
from PIL import Image, ImageDraw, ImageFont

from _probe import check_vectors, main

MODEL = "ModernVBERT/colmodernvbert-merged"
REVISION = "a8b921f15ec3c8ba4264d40e1dbd7d77ea1336f0"
QUERY = "What time does the train to Paris depart?"
PAGES = {
    "timetable": ["TRAIN DEPARTURES", "Destination     Time", "Paris                 09:45",
                  "Berlin                11:30", "Rome                14:00"],
    "recipe": ["CHOCOLATE CAKE", "Ingredients", "Flour               200 g",
               "Sugar               100 g", "Chocolate         150 g"],
}


def page(lines):
    image = Image.new("RGB", (800, 1000), "white")
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        y = 80 + i * 155
        draw.text((55, y), line, font=ImageFont.load_default(size=56), fill="black")
        draw.line((55, y + 85, 745, y + 85), fill="gray", width=2)
    return image


def valid_rows(x, mask):
    if x.ndim != 2 or mask.shape != x.shape[:1]:
        raise ValueError("Scoring mask does not match token embeddings")
    return x[mask.bool()]


def maxsim(query, document):
    return (query.float() @ document.float().T).amax(dim=1).sum()


def probe(run):
    """Rank two synthetic page images for one train timetable question."""
    from huggingface_hub import snapshot_download
    from sentence_transformers import MultiVectorEncoder

    run.data.update(query=QUERY, pages=PAGES, batch_size=1, scoring="MaxSim, float32")
    folder = snapshot_download(MODEL, revision=REVISION,
                               allow_patterns=["*.json", "*.jinja", "*.safetensors"])
    model = run.measure("load", lambda: MultiVectorEncoder(
        folder, device=run.device, model_kwargs={"dtype": run.dtype}
    ).to(dtype=run.dtype).eval(), warmup=False)

    def encode(name, encoder, item):
        # Raw mode exposes the final scoring mask, including model-specific tokens.
        def forward():
            features, = encoder([item], output_value=None, show_progress_bar=False)
            raw = features["token_embeddings"]
            return valid_rows(raw, features["attention_mask"]), list(raw.shape)

        vectors, raw_shape = run.measure(name, forward)
        info = check_vectors(vectors, 128, run.device)
        run.data["embeddings"][name] = dict(info, raw_shape=raw_shape)
        return vectors

    pages = [encode(name, model.encode_document, page(lines)) for name, lines in PAGES.items()]
    query = encode("query", model.encode_query, QUERY)
    scores = run.measure("score", lambda: torch.stack([maxsim(query, p) for p in pages]))
    reference = run.measure("reference", lambda: model.similarity(
        [query.float()], [p.float() for p in pages])[0], warmup=False)
    run.ranking(scores, reference, list(PAGES))


if __name__ == "__main__":
    main(probe, MODEL, REVISION)
