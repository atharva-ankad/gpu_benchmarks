"""Immutable input revisions, expected test counts and SHA-256 of original files."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Split:
    repo: str
    revision: str
    counts: tuple[int, int, int]
    files: dict[str, tuple[int, str]]


ANNOTATIONS = (
    "nlphuji/flickr30k/resolve/2b239befc81b6e3f035ce6bd52f5f4d60f5625f7/flickr_annotations_30k.csv"
)

SPLITS = {
    "flickr30k": Split(
        "noonamkha/flickr30k-karpathy",
        "bdcbbe6830a225abd5cb9fc7e2c413999edb3a46",
        (1000, 5000, 5000),
        {
            "corpus": (
                141418509,
                "b830f55574fcd405b0f4304cd298803fc3610d62385165b9bba8283e1daae183",
            ),
            "annotations": (
                12896305,
                "395990db603ab8bafd5c7ab2746b22058bb1e75b78b3eb56ad755931364ac137",
            ),
        },
    ),
    "arxivqa": Split(
        "vidore/arxivqa_test_subsampled_beir",
        "4abc1ddbb7247b6bb1447227923c0b9ebef5dd49",
        (500, 500, 500),
        {
            "corpus": (
                77165595,
                "0c6eb7c3cfea1170bf667baebe3483264bfdf161129919f4a48d61db7f00cfc5",
            ),
            "queries": (30417, "8b79de0faed1ab653aaad7171a9359c15ca680b02a328e7330d022accb00c618"),
            "qrels": (6729, "4cad681f037ccf47fefc29c51f82316286f9a68902af53c9f28df6184dc6b09b"),
        },
    ),
    "infovqa": Split(
        "vidore/infovqa_test_subsampled_beir",
        "d83d5be7ff1ceaa340e6cd5d2d2c4129c707243c",
        (500, 494, 500),
        {
            "corpus": (
                176206329,
                "95981ef151bb4c85e49234e7a19322242ad41a03bc41aead5f5d5240aa0545fd",
            ),
            "queries": (24775, "f5e3a1a4992cda32b710b67099e6ea3997bdb1e8089180a418a753f212f5b1f0"),
            "qrels": (6705, "b4093f0963426b1206ea1f23bc2b4d6f6fff76531b55eb5d577250244d7ef325"),
        },
    ),
    "docvqa": Split(
        "vidore/docvqa_test_subsampled_beir",
        "b4f7c5806d1f300e239aa21f4bac118768db4d5e",
        (500, 451, 500),
        {
            "corpus": (
                292286618,
                "1d2f0d488fb0ed218b7ab3f63c2b3dedb0a01a90ec3ccf30db8cd4a909c79a7f",
            ),
            "queries": (15679, "bcc4a349613a2a89bdc1a7635c81d8d36cabda58b5e6df7e97b17c95fddb5cc0"),
            "qrels": (6533, "f5297c53733a3d2de676b044953d513b0a33972963c42e22f80ee4a50c6d8c7f"),
        },
    ),
}
