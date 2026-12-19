"""Training records for GC10-DET and NEU-DET in Pascal VOC format."""

import random
from pathlib import Path
from xml.etree import ElementTree as ET

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

GC10 = ['1_chongkong', '2_hanfeng', '3_yueyawan', '4_shuiban', '5_youban',
        '6_siban', '7_yiwu', '8_yahen', '9_zhehen', '10_yaozhe']
NEU = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
NOVEL = {'gc10': {1: GC10[:4], 2: GC10[4:8], 3: [GC10[8], GC10[9], GC10[0], GC10[5]]},
         'neu': {1: NEU[:2], 2: NEU[2:4]}}


def _load(root, image_id, names):
    xml = ET.parse(root / "Annotations" / (image_id + ".xml")).getroot()
    images = root / "JPEGImages"
    candidates = [images / Path(xml.findtext("filename") or image_id).name]
    candidates += [images / (image_id + ext) for ext in (".jpg", ".png", ".jpeg", ".bmp")]
    image = next((p for p in candidates if p.is_file()), None)
    if image is None:
        raise FileNotFoundError(f"No image for {image_id}")
    width, height = int(xml.findtext("size/width")), int(xml.findtext("size/height"))
    objects = []
    for item in xml.findall("object"):
        if int(item.findtext("difficult", "0")):
            continue
        label = item.findtext("name").strip()
        box = [float(item.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        if not (1 <= box[0] <= box[2] <= width and 1 <= box[1] <= box[3] <= height):
            raise ValueError(f"Invalid VOC box for {image_id}")
        box[0] -= 1
        box[1] -= 1
        objects.append(dict(category_id=names.index(label), bbox=box, bbox_mode=BoxMode.XYXY_ABS))
    return dict(file_name=str(image), image_id=image_id, width=width, height=height,
                annotations=objects)


def register_training_data(args):
    """Rebuild the same support set on every rank and in both stages."""
    root = Path(args.data)
    novel = NOVEL[args.dataset][args.split]
    all_names = GC10 if args.dataset == "gc10" else NEU
    base = [c for c in all_names if c not in novel]
    names = base + novel
    ids = (root / "ImageSets/Main/train.txt").read_text(encoding="utf-8-sig").split()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a nonempty list of distinct training image IDs")
    records = [_load(root, i, names) for i in sorted(ids)]
    rng = random.Random(args.seed)
    selected = []
    for index, name in enumerate(names):
        pool = [r["image_id"] for r in records if any(
            obj["category_id"] == index for obj in r["annotations"])]
        if len(pool) < args.shot:
            raise ValueError(f"Too few training images for {name}")
        selected.append(set(rng.sample(pool, args.shot)))

    abundant, support, novel_support = [], [], []
    for record in records:
        objects = record["annotations"]
        base_objects = [o for o in objects if o["category_id"] < len(base)]
        if base_objects:
            abundant.append(dict(record, annotations=base_objects))
        for obj in sorted(objects, key=lambda o: o["category_id"]):
            index = obj["category_id"]
            if record["image_id"] in selected[index]:
                sample = dict(record, annotations=[obj])
                support.append(sample)
                if index >= len(base):
                    novel_support.append(sample)

    subsets = {"novel": novel_support, "base": abundant} if args.stage == "pretrain" else {"all": support}
    train_names = []
    for key, rows in subsets.items():
        name = f"{args.dataset}_split{args.split}_{key}_{args.shot}shot"
        DatasetCatalog.register(name, lambda data=rows: data)
        MetadataCatalog.get(name).set(thing_classes=names, base_classes=base, novel_classes=novel)
        train_names.append(name)
    return tuple(train_names), len(names)
