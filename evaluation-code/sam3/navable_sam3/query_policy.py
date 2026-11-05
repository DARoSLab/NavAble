"""Source-aware text queries for SAM3 fine-tuning on mixed NavAble data.

SAM3's COCO loader asks every image about every category and supervises a
category without annotations as verified absent (is_exhaustive=True). That holds
for the real split, where every image is annotated for all classes, but curated
and synthetic images are mostly labelled for a single class, so other visible
objects would be taught as absent.

`SourceAwareCOCO` keeps every query for images of exhaustively annotated sources
(file name prefix in `exhaustive_prefixes`, e.g. ``real__``). Images of the other
sources keep the categories they annotate plus `always_query_categories` (the
never-annotated ``background`` prompt, so no image is left without a query after
SAM3's >200-object query filter). Positive queries and annotations are unchanged.
"""
from collections import Counter

from sam3.train.data.coco_json_loaders import COCO_FROM_JSON


def image_source(file_name, exhaustive_prefixes, partial_prefixes):
    for prefix in tuple(exhaustive_prefixes) + tuple(partial_prefixes):
        if file_name.startswith(prefix):
            return prefix
    raise ValueError(f"{file_name} matches no source prefix")


def summarize_queries(raw_data, cat_ids, exhaustive_prefixes, partial_prefixes, always_ids):
    """Per-source image and query counts before/after the policy (one query per category)."""
    cat_ids = set(cat_ids)
    counts = {}
    for entry in raw_data:
        source = image_source(entry["image"]["file_name"], exhaustive_prefixes, partial_prefixes)
        labelled = {ann["category_id"] for ann in entry["annotations"]} & cat_ids
        row = counts.setdefault(source, Counter())
        row["images"] += 1
        row["positive_queries"] += len(labelled)
        absent = cat_ids - labelled
        row["absent_queries_before"] += len(absent)
        row["absent_queries_after"] += len(absent if source in exhaustive_prefixes else absent & always_ids)
    return {source: dict(row, exhaustive=source in exhaustive_prefixes) for source, row in counts.items()}


class SourceAwareCOCO(COCO_FROM_JSON):
    def __init__(self, annotation_file, exhaustive_prefixes, partial_prefixes,
                 always_query_categories=("background",), **kwargs):
        super().__init__(annotation_file, include_negatives=True, **kwargs)
        self.exhaustive_prefixes = tuple(exhaustive_prefixes)
        self.partial_prefixes = tuple(partial_prefixes)
        assert self.exhaustive_prefixes and not set(self.exhaustive_prefixes) & set(self.partial_prefixes)
        name_to_id = {name: cat_id for cat_id, name in self._cat_idx_to_text.items()}
        self.always_query_ids = {name_to_id[name] for name in always_query_categories}
        # Also fails fast if any image belongs to no declared source.
        self.policy_summary = summarize_queries(
            self._raw_data, self._sorted_cat_ids, self.exhaustive_prefixes, self.partial_prefixes,
            self.always_query_ids)

    def is_exhaustive_image(self, img_idx):
        name = self._raw_data[img_idx]["image"]["file_name"]
        return image_source(name, self.exhaustive_prefixes, self.partial_prefixes) in self.exhaustive_prefixes

    def loadQueriesAndAnnotationsFromDatapoint(self, idx):
        queries, annotations = super().loadQueriesAndAnnotationsFromDatapoint(idx)
        if self.is_exhaustive_image(idx // len(self.category_chunks)):
            return queries, annotations
        # Absent-category queries carry no annotations, so dropping them leaves annotations intact.
        kept = [q for q in queries if q["object_ids_output"] or q["original_cat_id"] in self.always_query_ids]
        for new_id, query in enumerate(kept):
            query["id"] = new_id
        return kept, annotations
