"""Writes the Mobisys 2027 experiment directories of plan.md into lab/.

    uv run lab            # (re)write every experiment directory
    uv run lab --list     # print what would be written

Each section of the plan with a flow is a directory, nested as the plan's
headers are (lab/2-search/2.1-yolo/2.1.2-yolo-crop/), with an
experiment.toml, its flows, lambda2.toml, and fermi_<experiment>.toml for
each experiment (one per video or dataset, or per confidence for the recall
curve). `uv run experiment -r lab` runs them all; see the README.

Generated, so edit this file and rerun rather than editing the output. What
the experiments measure with:

- fake_drone logs every frame it publishes (mb/frames.csv on fermi): its
  frame id, capture timestamp and Uriel seq;
- cliped and detection-crop log what they queue to send (mb/sent.csv on
  fermi), with where it was cut from its frame;
- box_rerank's pick on each frame it decides is logged by detection-log
  (mb/boxes.csv on fermi), and every candidate (mb/candidates.csv);
- a metrics engine on lambda2 (rx_metrics) sees each frame as it arrives,
  before it is decoded, and logs its size and timestamps (mb/rx.csv), and
  one at the end of the pipeline (sink_metrics, mb/sink.csv) does the same;
- the runner measures fermi's power and netsim's bytes.

`uv run analyze` turns these into results/. The malicious profile's
failpoints come from labels/<source>.json (`uv run label`): the link is cut
while one of the experiment's failpoint classes is in view. Sections with a
_Script_ (1-bench, 3.1-sota) are not run by the runner: their scripts are in
their directories.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from mobisys2027 import labels as L

LAB = L.REPO_ROOT / "lab"
BRANCH = "v4_backend_rework"
FILES = "/root/.local/share/steeleagle/files"
LOG_DIR = "mb"  # in each daemon's files directory: the logs collected after each trial

# Every profile but these is run on the plain experiment; these get GRACE_S of
# grace and black padding after the video, as the separate <source>_lossy experiment
LOSSY = ("intermittent", "malicious")
# Classes in labels/: the search targets, and the tracking ones
DOG = "dog"
ROBODOG = "robotic dog"
DEFAULT_PROFILES = ("normal", "limited", "degraded", "intermittent")
ALL_PROFILES = (*DEFAULT_PROFILES, "malicious")
IMAGE_FPS = 10.0
WARNINGS: set[str] = set()  # printed by `uv run lab`
TRIALS = 3
# Grace after the video of a lossy (intermittent, malicious) experiment, for
# reintegration to finish
GRACE_S = 60
# Seconds the runner waits for the engines to load before starting the video,
# for experiments with a CLIP engine: cliped is listed as running ~10-20 s
# before it can score a frame on fermi (torch import, MobileCLIP, the HTP
# graph), and without it missed the start of every video. The plan gives 20 s
WARMUP_S = 20
CLIP_PLUGINS = frozenset({"clic_tile_search", "clic_box_rerank", "clic_smart_search"})
# The end hook of every experiment with a CLIP engine: copies the verifier's and the engine's logs
# into the trial directory (logs/), on lambda2
SAVE_LOGS = "/root/mobisys2027/scripts/save_logs.sh"
# What the verifier (Qwen3-VL, temperature 0) turns each reference image into,
# the text it sends in its prompt heartbeat: by image_mode, its kind ("class")
# or a description ("descriptive"). Asked once, Nov 22, with the verifier's own
# code (twice each, the same). Where cliped or box_rerank follows the verifier
# (ignore_new off), it starts on this text, so the first heartbeat changes
# nothing and it needn't wait for it: the verifier only describes its image once
# it has a first input.
VERIFIER_TEXT = {
    "mannequin.jpeg": "Mannequin in dark green shirt and black pants with white stripes",  # descriptive
    "red_shirt.png": "Person in red shirt and dark shorts walking",  # descriptive
    "gray_shirt.png": "Man in light blue shirt and dark pants walking",  # descriptive
    "robodog.webp": "a quadruped robot dog",  # class
}
# The tracking experiments' warmup (plan: 20 s), for box_rerank's CLIP
TRACK_WARMUP_S = 20
# YOLO26-M at 640x384, quantized for the HTP, fine-tuned on COCO plus the
# robotic dog (yolo26-dog-qnn, built 2026-11-17): every experiment's YOLO but
# 1.2.4's; its 81 class names are in the .labels beside it. It replaced the
# stock 640x640 small model (libs640_v26_quant.so)
SEARCH_MODEL = "libcoco81_yolo26m_640x384_quant.so"
# Every YOLO search experiment (2.1): YOLO26-XL at 640x384, quantized, COCO +
# robotic dog (person is class 0, as in COCO)
SEARCH_XL_MODEL = "libcoco81_yolo26x_640x384_quant.so"
# The tracking experiments' YOLO in front of box_rerank (3.2): YOLO26-S at
# 640x384 fine-tuned on the robotic dog alone (its one class, "robotic dog").
# S replaced M on Nov 21: as accurate on dog_track and ~30% more frames decided
ROBODOG_MODEL = "librobodog_yolo26s_640x384_quant.so"
# 3.3's YOLO in front of box_rerank: YOLO26-S at 640x384, COCO + robotic dog
TRACK_COCO_MODEL = "libcoco81_yolo26s_640x384_quant.so"
# 2.2.4's YOLO in front of box_rerank: YOLOE-26X prompt-free, objectness only (one class, "object"), at
# 640x384. Its score is sigmoid(objectness) * 640, so 0.64 is objectness 0.001
PF_OBJ_MODEL = "libyoloe26x_pf_obj640_640x384_quant.so"
# 1.2.4's models, in the daemon's models directory: the stock 640x640 small
# model the experiments used before SEARCH_MODEL, then the YOLO26 sizes
# fine-tuned on COCO plus the robotic dog, at 640x384
YOLO26_SIZES = {
    "base_s640": "libs640_v26_quant.so",
    **{k: f"libcoco81_yolo26{k}_640x384_quant.so" for k in ("n", "s", "m", "l")},
    # The stock COCO models (yolo26-nsmlx-...-2026-11-18), which accuracy.py
    # can score (80 classes): every size at 640x384, and x at 640x640 too
    **{f"stock_{k}": f"lib{k}640x384_v26_quant.so" for k in ("n", "s", "m", "l", "x")},
    "stock_x640": "libx640_v26_quant.so",
}
# The send queue of every reintegrating engine (detection-crop, cliped,
# patchcore-score): room to wait out an outage. Their reintegration delivers
# one item at a time and resends on the flow's events alone (its producer has
# one token), so there is no resend timer
SEND_QUEUE = {"max_queue": 512}


def pkg(path: str) -> str:
    return f"https://github.com/cmusatyalab/steeleagle_plugins//{path}@{BRANCH}"


# ---- sources ----------------------------------------------------------------------


@dataclass
class Source:
    name: str  # experiment name prefix and label file name
    upload: str  # name in STEELEAGLE_FILES on fermi (a video, or a directory of images)
    kind: str  # "video" or "images"
    frames: int = 0
    fps: float = 30000 / 1001
    target: str = L.MANNEQUIN
    label: str = ""  # labels/<label>.json, by default labels/<name>.json

    @property
    def labels(self) -> L.Labels | None:
        return L.try_load(self.label or self.name)

    @property
    def duration(self) -> float | None:
        lab = self.labels
        if lab is not None and lab.frames:
            return lab.frames / lab.fps
        return self.frames / self.fps if self.frames else None



SOURCES = {
    s.name: s
    for s in [
        Source("parkinglot", "parkinglot.mp4", "video", 2590),
        Source("traintrack", "traintrack.mp4", "video", 2844),
        Source("street", "street.mp4", "video", 3053),
        Source("sard", "sard", "images", 1144, fps=IMAGE_FPS, target=L.PERSON),
        # A sample of the full WiSARD dataset (one flight site, Mt Erie Enterprise, VIS_0003): 264 labeled
        # images, 10 fps; the full ~56k-image dataset is blocked by a Google Drive download quota as of
        # 2026-11-26
        Source("wisard", "wisard", "images", 264, fps=IMAGE_FPS, target=L.PERSON),
        # 5 sequences picked from the full WiSARD dataset for high altitude + dense occlusion across
        # varied terrain (1 snow, 3 forest, 1 coastline); forest3 (Karen_Inspire_VIS) is restricted to
        # its dense-canopy tail (raw frames 1700-2226), the rest of that flight is open scrub/staging
        Source("snow", "snow", "images", 517, fps=IMAGE_FPS, target=L.PERSON),
        Source("forest1", "forest1", "images", 273, fps=IMAGE_FPS, target=L.PERSON),
        Source("forest2", "forest2", "images", 945, fps=IMAGE_FPS, target=L.PERSON),
        Source("forest3", "forest3", "images", 527, fps=IMAGE_FPS, target=L.PERSON),
        Source("coast", "coast", "images", 897, fps=IMAGE_FPS, target=L.PERSON),
        # MMLA: four African painted dog clips spliced into zebra and giraffe
        # footage, 5% dog (scripts/prepare_datasets.py's MMLA_CLIPS), cut to
        # 3 minutes (mmla_3min): the middle 45% of each zebra/giraffe clip and
        # the middle 22-23 frames of each dog clip, so still 4 dog occurrences
        # and 5% dog (90 of 1800 frames); symlinks into mmla/ on fermi
        Source("mmla", "mmla_3min", "images", 1800, fps=IMAGE_FPS, target=DOG, label="mmla_3min"),
        # Tracking (lambda's videos/): a drone following one robotic dog, with a
        # second one about (labeled "other dog"); 1080p, 60 s
        Source("dog_track", "dog_track.mp4", "video", 1799, target=ROBODOG),
        # Instance gating: two people (red and gray shirts) among others, 720p;
        # each video has a label file per person, the same video uploaded
        Source("tunnel_720p", "tunnel_720p.mp4", "video", 3988, target="red shirt"),
        Source("tunnel_gray_720p", "tunnel_720p.mp4", "video", 3988, target="gray shirt"),
        Source("ric_back_720p", "ric_back_720p.mp4", "video", 2639, target="red shirt"),
        Source("ric_back_gray_720p", "ric_back_720p.mp4", "video", 2639, target="gray shirt"),
        # NOMAD (WACV'24) a30 videos, one actor partly hidden by trees, 5.4K downscaled to 720p: nomad1-5 =
        # Actor006-010. labels/nomadN.json: NOMAD's 85 sparse boxes (nomadN_sparse.json) filled in by tracking
        # and a two-pass manual review, with "hidden" and "ignore" frame lists
        *[Source(f"nomad{i}", f"nomad{i}.mp4", "video", n, target=L.PERSON)
          for i, n in enumerate((2644, 3598, 3484, 2314, 1538), 1)],
        # MOBDrone (ICIAP'22) man-overboard test videos at 30 m, 1920x1012 re-encoded to 1280x674, every frame annotated (person, boat,
        # surfboard, wood, life_buoy): mobdrone1-3 = DJI_0804_0005_30m, DJI_0804_0011_30m_1, DJI_0804_0015_30m
        *[Source(f"mobdrone{i}", f"mobdrone{i}.mp4", "video", n, target=L.PERSON)
          for i, n in enumerate((1404, 1819, 3378), 1)],
        # 2:18-5:55 of the field flight (intermittent1.MP4), 1280x720: labels/field_search.json has only the
        # reference mannequin (mannequin.jpeg), on its two passes (frames 246-478, 1939-2046), from YOLOE-26X
        # person boxes (scripts/field_labels.py); the other mannequin, at ~2550-2650, is not the target
        Source("field_search", "field_search.mp4", "video", 6504),
    ]
}
NOMAD = tuple(f"nomad{i}" for i in range(1, 6))
SHORTLIST = ("snow", "forest1", "forest2", "forest3", "coast")
MOBDRONE = tuple(f"mobdrone{i}" for i in range(1, 4))
# The plan's search datasets: YOLO's (2.1), and cliped's text prompt (2.2.1, 2.2.2), which adds mmla
SEARCH = ("sard", *NOMAD, *MOBDRONE)
CLIP_SEARCH = (*SEARCH, "mmla")
# Malicious cuts the link while a target is in view: every search dataset but sard (no NDCR, no malicious)
MALICIOUS = (*NOMAD, *MOBDRONE, "mmla", "field_search")
# cliped's tiles: 140 px (stride 105) for NOMAD's small, half-hidden actor, else the default 200 (stride 150)
TILE = {s: (140, 105) for s in (*NOMAD, *SHORTLIST)}


def failpoints_of(src: Source, classes) -> list[list[float]]:
    """netsim failpoints cutting the link while any of `classes` is in view
    (labels.failpoints, for several classes): each run of such frames, padded
    1 s each side, overlapping ones merged."""
    lab = src.labels
    if lab is None:
        return []
    keep = {f: [b for b in bs if b[0] in classes] for f, bs in lab.boxes.items()}
    view = L.Labels(lab.source, lab.kind, lab.fps, lab.frames, classes[0], lab.width, lab.height,
                    boxes={f: [(classes[0], *b[1:]) for b in bs] for f, bs in keep.items() if bs})
    return L.failpoints(view)


# ---- TOML -------------------------------------------------------------------------


def toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    raise TypeError(v)


@dataclass
class Service:
    name: str
    plugin: str
    package: str
    args: dict = field(default_factory=dict)
    environment: str = ""
    comment: str = ""
    type: str = "engine"

    def toml(self) -> str:
        out = [f"# {self.comment}"] if self.comment else []
        out += ["[[services]]", f'name = "{self.name}"', f'type = "{self.type}"', "[services.plugin]",
                f'plugin = "{self.plugin}"', f"package = {toml_value(pkg(self.package))}"]
        if self.environment:
            out.append(f'environment = "{self.environment}"')
        if self.args:
            out.append("[services.plugin.args]")
            out += [f"{k} = {toml_value(v)}" for k, v in self.args.items() if not isinstance(v, dict)]

            # A dict arg is a table of its own, after the plain args
            def tables(prefix, d):
                for k, v in d.items():
                    if isinstance(v, dict):
                        out.append(f"[{prefix}.{k}]")
                        out.extend(f"{kk} = {toml_value(vv)}" for kk, vv in v.items() if not isinstance(vv, dict))
                        tables(f"{prefix}.{k}", v)

            tables("services.plugin.args", self.args)
        return "\n".join(out)


def daemon_toml(hostname: str, services: list[Service], comment: str, orchestrator: str = "") -> str:
    head = [f"# {comment}", "# Generated by `uv run lab` (src/mobisys2027/lab.py); edit that instead.", "",
            "[daemon]", "port = 9000", "lcs = 9001", f'hostname = "{hostname}"']
    if orchestrator:
        head.append(f'orchestrator = "{orchestrator}:9000"')
    return "\n".join(head) + "\n\n" + "\n\n".join(s.toml() for s in services) + "\n"


# Timeout of an edge to or between remote engines: room for an item to cross
# intermittent's 0-100 Kbps link, so a slow crossing isn't timed out and sent again
REMOTE_EDGE_TIMEOUT = "30s"
# Inputs each producer may have in a flow at once: one, so a producer's next
# input waits for the last to finish instead of racing it to the engines
FLOW_TOKENS = 1


def flow_toml(edges: list[tuple[str, str]], comment: str) -> str:
    """A flow of the edges (from, to): a node is a vehicle stream
    (vehicle.rgb), a local or remote engine (local.yolo, remote.decoder), or a
    local engine's producer (local.reduce.reintegration)."""
    nodes: list[str] = []
    for a, b in edges:
        for n in (a, b):
            if n not in nodes:
                nodes.append(n)
    producers = [n for n in nodes if n.startswith("vehicle.") or n.count(".") == 2]
    engines = [n for n in nodes if n not in producers]
    out = [f"# {comment}", "# Generated by `uv run lab` (src/mobisys2027/lab.py); edit that instead.", ""]
    for p in producers:
        out += ["[[producers]]", f'name = "{p}"', f"tokens = {FLOW_TOKENS}", ""]
    for e in engines:
        out += ["[[engines]]", f'name = "{e}"', f'location = "{e.split(".")[0]}"', ""]
    for a, b in edges:
        remote = a.startswith("remote.") or b.startswith("remote.")
        out += ["[[edges]]", f'from = "{a}"', f'to = "{b}"', f'timeout = "{REMOTE_EDGE_TIMEOUT if remote else "2s"}"', ""]
    return "\n".join(out).rstrip() + "\n"


# ---- services -----------------------------------------------------------------------


def drone(src: Source, pad: bool) -> Service:
    args: dict = {"no_loop": True, "frame_log": f"{LOG_DIR}/frames.csv"}
    if src.kind == "video":
        # The Tachyon's hardware decoder, as heisenberg's drone uses: avdec_h264
        # can't decode 1080p in real time there
        args = {"video": src.upload, "decoder": "qtic2vdec", **args}
    else:
        args = {"images": src.upload, "fps": src.fps, **args}
    if pad:
        args["pad_after"] = True
    what = f"the images in {src.upload} at {src.fps:g} fps" if src.kind == "images" else src.upload
    return Service("drone", "fake_drone", "drivers/fake_drone", args, type="vehicle",
                   environment="native" if src.kind == "video" else "",
                   comment=f"Replays {what} once{', then black frames until stopped' if pad else ''}; logs each frame"
                           + ("; hardware decoder" if src.kind == "video" else ""))


def qnn(confidence=None, person=True, early_discard=True, model=None, classes=None,
        nms_iou_threshold=None) -> Service:
    """detection-qnn running `model`, by default SEARCH_MODEL; keeping only
    `classes` (default: person, if `person`)."""
    args: dict = {}
    if model:
        # A .so in the daemon's models directory; its class names are read from
        # the <model>.labels beside it, if there is one
        args["model"] = model
    if classes:
        args["only_classes"] = list(classes)
    elif person:
        args["only_classes"] = ["person"]
    if early_discard:
        args["early_discard"] = True
    if confidence is not None:
        # NMS drops boxes under its own score threshold, so it follows the confidence
        args["confidence"] = confidence
        args["nms_score_threshold"] = confidence
    if nms_iou_threshold is not None:
        args["nms_iou_threshold"] = nms_iou_threshold
    what = "early discard of frames with no person" if early_discard else "every frame forwarded"
    names = {SEARCH_XL_MODEL: "YOLO26-XL 640x384, COCO + robotic dog", ROBODOG_MODEL: "YOLO26-S 640x384, robotic dog only",
             TRACK_COCO_MODEL: "YOLO26-S 640x384, COCO + robotic dog", PF_OBJ_MODEL: "YOLOE-26X 640x384, objectness only"}
    comment = f"YOLO26 on the HTP (detection-qnn, {names.get(model, 'COCO')}){': ' + what if args else ''}"
    if not model:
        args = {"model": SEARCH_MODEL, **args}
        comment = comment.replace("(detection-qnn, COCO)", "(detection-qnn, YOLO26-M 640x384, COCO + robotic dog)")
    return Service("yolo", "detection-qnn", "engines/detection-qnn", args, comment=comment)


def h264_encoder() -> Service:
    return Service("h264_encoder", "encoder", "defaults/h264", {
        "decoder_name": "h264_decoder",
        "converter": "qtivtransform ! video/x-raw(memory:GBM),format=NV12",
        "encoder": "qtic2venc control-rate=disable b-frames=0 idr-interval=30",
    }, environment="native", comment="The Tachyon's hardware H.264 encoder, as in live/")


def yolo_log() -> Service:
    # A side branch off the camera: it drops each frame at once, so it holds
    # no token, and logs a row for each frame yolo returned a result on. The
    # drone's frame log can't say this: Uriel gives every published frame a
    # seq, admitted or not
    return Service("yolo_log", "detection-log", "engines/detection-log", {
        "detector": "yolo", "images": False, "csv": f"{LOG_DIR}/scored.csv",
    }, comment="Logs each frame yolo processed (frame_id, timestamp_ns, seq, its boxes), for effective recall")


def rescale(resolution: str, comment: str = "") -> Service:
    return Service("rescale", "rescale", "engines/rescale", {"resolution": resolution},
                   comment=comment or f"Rescales each frame to {resolution}")


def webp_encoder() -> Service:
    return Service("webp_encoder", "webp_encoder", "defaults/thumbnail", {"quality": 65},
                   comment="WebP at quality 65")


def metrics(name: str, forward: bool) -> Service:
    args: dict = {"csv_path": f"{LOG_DIR}/{name.split('_')[0]}.csv"}
    if forward:
        args["forward_frames"] = True
    what = ("Logs each frame as it arrives from fermi, before it is decoded, and passes it on"
            if forward else "Logs each frame reaching the end of the pipeline")
    return Service(name, "metrics", "engines/metrics", args, comment=what)


def rfdetr(confidence=None, person=False, crops=False, early_discard=False, name="rfdetr") -> Service:
    args: dict = {"model": "rfdetr", "rfdetr_size": "2xlarge"}
    if person:
        args["only_classes"] = ["person"]
    if confidence is not None:
        args["confidence"] = confidence
    if crops:
        args["letterbox"] = True
    if early_discard:
        args["early_discard"] = True
    # cuda126: torch built for CUDA 12.6; the default environment's (CUDA 13)
    # needs a newer driver than lambda2's (12.8), and falls back to the CPU
    return Service(name, "detection", "engines/detection", args, environment="cuda126",
                   comment="RF-DETR 2XLarge on lambda2's GPU (torch for CUDA 12.6)")


def crop(verifier: str, cls: str = "person") -> Service:
    return Service("reduce", "detection-crop", "engines/detection-crop", {
        "detector": "yolo", "class": cls, "verifier": verifier, "log_sent": f"{LOG_DIR}/sent.csv",
        **SEND_QUEUE,
    }, comment=f"Crops each frame to yolo's best {cls}; queued until {verifier} has the crop; logs each crop")


H264_DECODER = Service("h264_decoder", "decoder", "defaults/h264")
WEBP_DECODER = Service("webp_decoder", "webp_decoder", "defaults/thumbnail")


# ---- experiments ----------------------------------------------------------------------


@dataclass
class Exp:
    name: str
    source: Source
    profiles: tuple
    fermi: list[Service]
    flow: str = "flow.toml"
    lossy: bool = False  # GRACE_S of grace and black padding
    trials: int = TRIALS
    # The labeled classes that count as found (true positives) when scoring
    targets: tuple = ()
    # fermi's config for a profile, where it differs from `fermi`: written as
    # fermi_<name>_<profile>.toml, which the runner uses for that profile
    fermi_by_profile: dict[str, list[Service]] = field(default_factory=dict)
    # The outage profile's failpoints, [event_time, dead_time] in seconds from
    # the start of the video, with why
    outage: list = field(default_factory=list)
    outage_note: str = ""
    # Commands run at points of each trial ([experiments.hooks]): hook -> argv
    hooks: dict[str, list[str]] = field(default_factory=dict)
    # The classes whose being in view cuts the link on malicious (default: the
    # source's target)
    fail_classes: tuple = ()
    warmup: int | None = None  # default: WARMUP_S with a CLIP engine, else none

    def toml(self) -> str:
        src = self.source
        lines = ["[[experiments]]", f'name = "{self.name}"', 'vehicle = "drone"', "[experiments.video]",
                 f'video = "{src.upload}"', f'flow = "{self.flow}"', "auto = true"]
        d = src.duration
        # A video's length comes from videos/ (on lambda2); images have none to read
        if src.kind == "images" and d:
            frames = src.labels.frames if src.labels else src.frames
            lines.append(f"duration = {round(d, 2)}  # {frames} frames at {src.fps:g} fps")
        if self.warmup is not None:
            lines.append(f"warmup = {self.warmup}  # for CLIP to load before the first frame")
        elif any(s.plugin in CLIP_PLUGINS for s in self.fermi):
            lines.append(f"warmup = {WARMUP_S}  # for CLIP to load before the first frame")
        if self.lossy:
            lines.append(f"grace = {GRACE_S}  # for reintegration to finish")
        if self.targets:
            lines.insert(1, f"# scored: a {' or '.join(self.targets)} counts as found")
        lines += ["[experiments.netsim]", f"profiles = {toml_value(list(self.profiles))}",
                  'interface = "tailscale0"', "port = 9001", f"trials = {self.trials}"]
        if "malicious" in self.profiles:
            classes = self.fail_classes or (src.target,)
            fp = failpoints_of(src, classes)
            if not fp:
                raise SystemExit(f"{self.name}: malicious needs failpoints; label {src.name} first")
            lines.append(f"failpoints = {toml_value(fp)}  # while a {' or '.join(classes)} is in view, padded 1 s")
        if "outage" in self.profiles:
            if not self.outage:
                raise SystemExit(f"{self.name}: outage needs failpoints")
            lines.append(f"failpoints = {toml_value(self.outage)}  # {self.outage_note}")
        hooks = dict(self.hooks)
        if any(s.plugin in CLIP_PLUGINS for s in self.fermi):
            # The daemons overwrite the plugin logs each trial: keep them with it
            hooks.setdefault("end", [SAVE_LOGS])
        if hooks:
            lines.append("[experiments.hooks]")
            lines += [f"{k} = {toml_value(v)}" for k, v in hooks.items()]
        return "\n".join(lines)


KEEP = {"runs", "results"}  # never deleted when an experiment directory is regenerated


@dataclass
class Dir:
    path: str  # under lab/
    title: str
    flows: dict[str, str]  # file -> flow toml
    lambda2: list[Service]
    exps: list[Exp]
    uploads: list = field(default_factory=list)  # media/ files to push, or (file, push_as)
    # More results (moved) and catalogs (copied) than each daemon's mb/: key -> (source, comment)
    results: dict[str, tuple[str, str]] = field(default_factory=dict)
    catalogs: dict[str, tuple[str, str]] = field(default_factory=dict)
    # The hosts: the edge daemon that runs the fake drone (<edge>_<experiment>.toml)
    # and the orchestrator (<server>.toml), which runs the remote engines
    edge: str = "fermi"
    server: str = "lambda2"

    def write(self, root: Path) -> Path:
        d = root / self.path
        # Replace the generated files, keeping what runs and analysis left
        if d.exists():
            for p in d.iterdir():
                if p.name in KEEP:
                    continue
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        d.mkdir(parents=True, exist_ok=True)
        for name, text in self.flows.items():
            (d / name).write_text(text)
        edge, server = self.edge, self.server
        (d / f"{server}.toml").write_text(daemon_toml(server, self.lambda2, f"{server} (orchestrator) for {self.title}"))
        for e in self.exps:
            (d / f"{edge}_{e.name}.toml").write_text(
                daemon_toml(edge, e.fermi, f"{edge} for {self.title}: {e.name}", server))
            for p, services in e.fermi_by_profile.items():
                (d / f"{edge}_{e.name}_{p}.toml").write_text(
                    daemon_toml(edge, services, f"{edge} for {self.title}: {e.name}, profile {p}", server))
        sources = []
        for e in self.exps:
            if e.source not in sources:
                sources.append(e.source)
        text = [f"# {self.title}", "# Generated by `uv run lab` (src/mobisys2027/lab.py); edit that instead.",
                f"# {edge}_<experiment>.toml is each experiment's {edge} config; {server}.toml is shared.", ""]
        text += [e.toml() + "\n" for e in self.exps]
        text.append("# Pushed to every daemon once, before the first experiment")
        for u in self.uploads:
            if isinstance(u, tuple):  # (file, push_as)
                text += ["[[uploads]]", f'file = "{u[0]}"', f'push_as = "{u[1]}"']
            else:
                text += ["[[uploads]]", f'file = "{u}"']
        for s in {s.upload: s for s in sources}.values():
            note = (f"already in {edge}'s files directory (videos/ has a copy for its length)" if s.kind == "video"
                    else f"a directory of images already in {edge}'s files directory (scripts/prepare_datasets.py)")
            text += [f"[[uploads]] # {note}", f'file = "{s.upload}"', "no_upload = true"]
        text += ["", "[daemons]", f"[daemons.{server}]", "orchestrator = true", 'prefix = ""',
                 f"[daemons.{edge}]", f'prefix = "root@{edge}:"', "",
                 "[results] # moved off the hosts after each trial",
                 f'{edge} = "{edge}{FILES}/{LOG_DIR}/"', f'{server} = "{server}{FILES}/{LOG_DIR}/"']
        for k, (src_, why) in self.results.items():
            text += [f"# {why}", f"{k} = {toml_value(src_)}"]
        if self.catalogs:
            text.append("[catalogs] # copied off the hosts after each trial")
            for k, (src_, why) in self.catalogs.items():
                text += [f"# {why}", f"{k} = {toml_value(src_)}"]
        text.append("")
        (d / "experiment.toml").write_text("\n".join(text))
        return d


# What counts as found: yolo and a "person" prompt look for anyone, so a
# mannequin or a person; an image prompt only for what it shows
ANYONE = (L.MANNEQUIN, L.PERSON)


def targets_of(src: Source, wanted: tuple) -> tuple:
    """The classes of `wanted` that `src` labels, or its own target if none
    (e.g. a dataset whose only class is person or dog)."""
    if src.kind == "video":
        return wanted
    return tuple(t for t in wanted if t == src.target) or (src.target,)




def per_source(sources, profiles, fermi_for, *, malicious_only=MALICIOUS, targets=ANYONE, fail_classes=None,
               trials=TRIALS, warmup=None):
    """An experiment per source: <source> for the profiles not in LOSSY, and
    <source>_lossy, with grace and padding, for those in it. A source not in
    `malicious_only` skips malicious. `targets` are the classes that count as
    found; `fail_classes(src)` the classes malicious cuts the link on (default:
    the source's target)."""
    exps = []
    for name in sources:
        src = SOURCES[name]
        ps = tuple(p for p in profiles if p != "malicious" or name in malicious_only)
        fc = tuple(fail_classes(src)) if fail_classes else (src.target,)
        if "malicious" in ps and not failpoints_of(src, fc):
            WARNINGS.add(f"warning: {name} has no labels to place malicious's failpoints; leaving malicious "
                         f"out until `uv run label {name}` and `uv run lab` are run")
            ps = tuple(p for p in ps if p != "malicious")
        plain = tuple(p for p in ps if p not in LOSSY)
        lossy = tuple(p for p in ps if p in LOSSY)
        found = targets_of(src, targets)
        common = dict(targets=found, fail_classes=fc, trials=trials, warmup=warmup)
        if plain:
            exps.append(Exp(name, src, plain, fermi_for(src, False), **common))
        if lossy:
            exps.append(Exp(f"{name}_lossy", src, lossy, fermi_for(src, True), lossy=True, **common))
    return exps


# ---- 2 search --------------------------------------------------------------------------

SEARCH_CONF = 0.1  # 2.1.2, 2.1.3


def yolo() -> list[Dir]:
    base = "2-search/2.1-yolo"
    # Every YOLO flow also sends each frame to yolo_log, which logs the frames
    # yolo processed (mb/scored.csv), for effective recall
    log_edge = ("vehicle.rgb", "local.yolo_log")
    rx_h264 = [("local.h264_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.h264_decoder")]
    curve_flow = flow_toml([("vehicle.rgb", "local.yolo"), ("local.yolo", "local.h264_encoder"), *rx_h264, log_edge],
                           "rgb -> yolo (early discard) -> h264_encoder ==network==> rx_metrics -> h264_decoder "
                           "(lambda2); rgb -> yolo_log")
    # 0.01, then 0.1 ... 1.0
    confs = [0.01, *[round(0.1 * k, 1) for k in range(1, 11)]]
    curve_exps = []
    for name in ("sard", "nomad5", "mobdrone3"):
        src = SOURCES[name]
        for c in confs:
            curve_exps.append(Exp(f"{name}_c{int(round(c * 100)):03d}", src, ("none",),
                                  [drone(src, False), qnn(c, model=SEARCH_XL_MODEL), yolo_log(), h264_encoder()],
                                  trials=1, targets=targets_of(src, ANYONE)))
    curve = Dir(f"{base}/2.1.1-yolo-recall-curve",
                "2.1.1 YOLO26-XL early discard recall curve: confidence 0.01, 0.1 ... 1.0, unshaped link",
                {"flow.toml": curve_flow}, [metrics("rx_metrics", True), H264_DECODER], curve_exps)

    # mmla isn't in SEARCH (it's person-only); 2.1.0/2.1.2/2.1.3 also run it against "dog" (COCO's own
    # class, SEARCH_XL_MODEL already includes it) as a YOLO-only comparison point for the smart-search work
    def yolo_classes(s) -> list[str]:
        return [DOG] if s.name == "mmla" else ["person"]

    ED_SOURCES = (*SEARCH, "mmla")

    # The curve's full-frame early discard at SEARCH_CONF on every video (the curve has one per dataset), for the
    # paper's early discard table
    ed = Dir(f"{base}/2.1.0-yolo-early-discard",
             f"2.1.0 YOLO26-XL early discard of whole frames (conf {SEARCH_CONF}), H.264, every video, unshaped link",
             {"flow.toml": curve_flow}, [metrics("rx_metrics", True), H264_DECODER],
             per_source(ED_SOURCES, ("none",),
                        lambda s, pad: [drone(s, pad), qnn(SEARCH_CONF, model=SEARCH_XL_MODEL, classes=yolo_classes(s)),
                                        yolo_log(), h264_encoder()],
                        trials=1, targets=(*ANYONE, DOG)))

    crop_rx = [("local.webp_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.webp_decoder")]

    def crop_fermi(s, pad):
        cls = yolo_classes(s)
        return [drone(s, pad), qnn(SEARCH_CONF, model=SEARCH_XL_MODEL, classes=cls), yolo_log(),
                crop("webp_decoder", cls[0]), webp_encoder()]

    crop_dir = Dir(
        f"{base}/2.1.2-yolo-crop", f"2.1.2 YOLO26-XL early discard + crop to the best person (conf {SEARCH_CONF}), WebP",
        {"flow.toml": flow_toml([("vehicle.rgb", "local.yolo"), ("local.yolo", "local.reduce"),
                                 ("local.reduce", "local.webp_encoder"), *crop_rx, log_edge],
                                "rgb -> yolo -> reduce (crop) -> webp_encoder ==network==> rx_metrics -> webp_decoder "
                                "(lambda2); rgb -> yolo_log")},
        [metrics("rx_metrics", True), WEBP_DECODER],
        per_source(ED_SOURCES, ALL_PROFILES, crop_fermi, targets=(*ANYONE, DOG)))

    # reduce is a dead end: only its reintegration producer sends crops
    reint = Dir(
        f"{base}/2.1.3-yolo-reintegration",
        f"2.1.3 YOLO26-XL early discard + crop (conf {SEARCH_CONF}) + prioritized reintegration, WebP",
        {"flow.toml": flow_toml([("vehicle.rgb", "local.yolo"), ("local.yolo", "local.reduce"),
                                 ("local.reduce.reintegration", "local.webp_encoder"), *crop_rx, log_edge],
                                "rgb -> yolo -> reduce (a dead end); "
                                "reduce.reintegration -> webp_encoder ==network==> rx_metrics -> webp_decoder; "
                                "rgb -> yolo_log")},
        [metrics("rx_metrics", True), WEBP_DECODER],
        per_source(ED_SOURCES, ALL_PROFILES, crop_fermi, targets=(*ANYONE, DOG)))
    return [curve, ed, crop_dir, reint]


def cliped() -> list[Dir]:
    base = "2-search/2.2-cliped"
    # cliped is a dead end: what it forwards goes nowhere, and only its
    # reintegration producer sends tiles over the network. No rescale: every
    # source is at most 1280x720 already (sard 640x640, mobdrone 1280x674,
    # mmla 1280x676), and rescale stretched the ones that aren't 16:9
    edge = [("vehicle.rgb", "local.cliped"), ("local.cliped.reintegration", "local.webp_encoder"),
            ("local.webp_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.webp_decoder")]
    plain_flow = flow_toml([*edge, ("remote.webp_decoder", "remote.sink_metrics")],
        "rgb -> cliped (a dead end); "
        "cliped.reintegration -> webp_encoder ==network==> rx_metrics -> webp_decoder -> sink_metrics")
    verified_flow = flow_toml([*edge, ("remote.webp_decoder", "remote.verifier"), ("remote.verifier", "remote.sink_metrics")],
        "rgb -> cliped (a dead end); "
        "cliped.reintegration -> webp_encoder ==network==> rx_metrics -> webp_decoder -> verifier (Qwen) -> sink_metrics")

    text_prompt = {**{s: "person" for s in SEARCH}, "mmla": "African Wild Dog"}
    image_prompt = {"field_search": "mannequin.jpeg", "mmla": "dog.jpg"}

    def make(path, title, kind: str, learn: bool, sources, *, fail_classes, targets, image_mode: dict = None,
             cliped_image_off: tuple = (), start_prompt: dict = None):
        """With an image in `cliped_image_off`, cliped doesn't get the image:
        it starts on `start_prompt[image]`, the verifier's description
        (VERIFIER_TEXT), and follows the verifier's prompt heartbeat
        (ignore_new off). Without that, cliped would drop every frame until
        the first heartbeat, ~6 s into the video, or ~24 s when malicious cut
        the link on the way. `image_mode` and `start_prompt` are keyed by
        image, so a call mixing several images need not treat them alike."""
        image_mode = image_mode or {}
        start_prompt = start_prompt or {}
        prompts = text_prompt if kind == "prompt" else image_prompt

        def fermi(src, pad):
            args = {}
            image = prompts[src.name]
            cliped_image = kind == "prompt" or image not in cliped_image_off
            if cliped_image:
                args[kind] = image
            elif start_prompt.get(image):
                args["prompt"] = start_prompt[image]
            tile, stride = TILE.get(src.name, (200, 150))
            if (tile, stride) != (200, 150):
                args.update(tile_size=tile, stride=stride)
            args.update({"verifier": "verifier" if learn else "webp_decoder", "learn": learn})
            if learn:
                # Visual learning (visual_guard, propagate_s: on by default) with defer similar
                args.update(ignore_new=False, defer_similar=True)
            args.update({"log_sent": f"{LOG_DIR}/sent.csv", "log_scored": f"{LOG_DIR}/scored.csv", **SEND_QUEUE})
            what = f"{kind} {image!r}" if cliped_image else \
                f"{start_prompt[image]!r}, then the verifier's description of {image}"
            return [
                drone(src, pad),
                Service("cliped", "clic_tile_search", "engines/clic", args,
                        comment=f"CLIP edge filter, {what}, {tile} px tiles, "
                                f"{'visual learning + defer similar' if learn else 'no learning'}; a tile is queued "
                                f"until {'the verifier answers it' if learn else 'webp_decoder has it'}; logs each "
                                "frame scored and each tile queued"),
                webp_encoder(),
            ]

        exps = per_source(sources, ALL_PROFILES, fermi, targets=targets, fail_classes=fail_classes)
        if not learn:
            return [Dir(f"{base}/{path}", title, {"flow.toml": plain_flow},
                        [metrics("rx_metrics", True), WEBP_DECODER, metrics("sink_metrics", False)], exps,
                        sorted({prompts[s] for s in sources if kind == "image"}))]
        # The verifier takes the same prompt as cliped, so its config differs by
        # prompt: lambda2.toml is shared by a directory, so a learning directory
        # with several prompts is split into <path>/<prompt tag>/
        out = []
        groups: dict[str, list] = {}
        for s in sources:
            groups.setdefault(prompts[s], []).append(s)
        for prompt, srcs in groups.items():
            vargs = {kind: prompt}
            mode = image_mode.get(prompt, "")
            if mode:
                vargs["image_mode"] = mode
            verifier = Service("verifier", "verifier", "engines/clic", vargs,
                               comment=f"Qwen3-VL (Ollama) answers each tile for {kind} {prompt!r}"
                                       f"{f' (image_mode {mode})' if mode else ''}; its no's become "
                                       "cliped's backgrounds")
            tag = Path(prompt).stem.lower().replace(" ", "_")
            sub = f"{base}/{path}/{tag}" if len(groups) > 1 else f"{base}/{path}"
            out.append(Dir(sub, f"{title}: {', '.join(srcs)}", {"flow.toml": verified_flow},
                           [metrics("rx_metrics", True), WEBP_DECODER, verifier, metrics("sink_metrics", False)],
                           [e for e in exps if e.source.name in srcs],
                           [prompt] if kind == "image" else []))
        return out

    # malicious cuts on whatever is sought: people, dogs in mmla
    def sought(src):
        return (DOG,) if src.name == "mmla" else (L.PERSON,)

    return [
        *make("2.2.1-cliped-text",
              '2.2.1 cliped, text prompt ("person"; "African Wild Dog" on mmla), 140 px tiles on nomad, no learning',
              "prompt", False, CLIP_SEARCH, fail_classes=sought, targets=ANYONE),
        *make("2.2.2-cliped-text-learning",
              "2.2.2 cliped, text prompt, visual learning + defer similar, Qwen verifier with the same prompt",
              "prompt", True, CLIP_SEARCH, fail_classes=sought, targets=ANYONE),
        # Only the reference mannequin is labeled, so only it counts
        # Only the reference mannequin or dog.jpg's own dog is labeled, so only those count
        *make("2.2.3-cliped-image-learning",
              "2.2.3 cliped following the verifier's description of an image (mannequin.jpeg, descriptive; "
              "dog.jpg, class, the default), visual learning + defer similar",
              "image", True, ("field_search", "mmla"),
              fail_classes=lambda src: (DOG,) if src.name == "mmla" else (L.MANNEQUIN,),
              targets=(L.MANNEQUIN, DOG),
              image_mode={"mannequin.jpeg": "descriptive"},
              cliped_image_off=("mannequin.jpeg",),
              start_prompt={"mannequin.jpeg": VERIFIER_TEXT["mannequin.jpeg"]}),
    ]


def smart_search() -> list[Dir]:
    base = "2-search/2.2-cliped/2.2.4-smart-search"
    # box_rerank is a dead end for the frame path; only its reintegration producer sends crops. Its own
    # candidates come from yolo's objectness proposals, not a dedicated detector-crop stage
    edge = [("vehicle.rgb", "local.yolo"), ("vehicle.rgb", "local.box_rerank"),
            ("local.box_rerank.reintegration", "local.webp_encoder"),
            ("local.webp_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.webp_decoder"),
            ("remote.webp_decoder", "remote.verifier"), ("remote.verifier", "remote.sink_metrics")]
    flow = flow_toml(edge, "rgb -> yolo (objectness proposals), box_rerank (reranks them); "
                            "box_rerank.reintegration -> webp_encoder ==network==> rx_metrics -> webp_decoder -> "
                            "verifier (Qwen) -> sink_metrics")

    text_prompt = {**{s: "person" for s in (*NOMAD, *MOBDRONE)}, "mmla": "African Wild Dog"}

    def sought(src):
        return (DOG,) if src.name == "mmla" else (L.PERSON,)

    def fermi(src, pad):
        prompt = text_prompt[src.name]
        cls = DOG if src.name == "mmla" else L.PERSON
        return [
            drone(src, pad),
            qnn(0.64, person=False, classes=["object"], model=PF_OBJ_MODEL, nms_iou_threshold=0.7),
            Service("box_rerank", "clic_smart_search", "engines/clic", {
                "detector": "yolo", "verifier": "verifier", "class": cls, "classes": ["object"],
                "prompt": prompt, "max_candidates": 5,
                # dynamic embed for everything (the plan's own words): context-scaled with a floor, not a
                # fixed size; the verifier crop is always exactly verify_side, the engine's only mode now
                "embed_mode": "dynamic", "min_embed_side": 64, "verify_side": 160,
                "veto_jump": True, "repeat_matches": 10, "repeat_window": 5.0,
                "prompt_filter": True, "min_prompt_score": 0.0, "dedupe_overlap": 0.8,
                "log_candidates": f"{LOG_DIR}/candidates.csv", "log_answers": f"{LOG_DIR}/answers.csv",
                **SEND_QUEUE},
                comment=f"clic_smart_search: the 5 most object-like proposals of each frame, embedded by CLIP "
                        f"(dynamic embed), reranked against {prompt!r}; Qwen verifier with the same prompt; "
                        "every unvetoed candidate is queued, confirmed or not"),
            webp_encoder(),
        ]

    exps = per_source((*NOMAD, *MOBDRONE, "mmla"), ALL_PROFILES, fermi, targets=ANYONE, fail_classes=sought)

    # The verifier's own config differs by prompt, so (as cliped's learning directories) this splits into
    # <path>/<prompt tag>/ when there is more than one
    groups: dict[str, list[Exp]] = {}
    for e in exps:
        groups.setdefault(text_prompt[e.source.name], []).append(e)
    out = []
    for prompt, group in groups.items():
        verifier = Service("verifier", "verifier", "engines/clic", {"prompt": prompt, "question": "box", "min_side": 224},
                           comment=f"Qwen3-VL (Ollama) answers whether the box drawn in red is {prompt!r}; its "
                                   "answers are box_rerank's learning")
        tag = prompt.lower().replace(" ", "_")
        sub = f"{base}/{tag}" if len(groups) > 1 else base
        out.append(Dir(sub, f"2.2.4 smart search (box_rerank), text prompt {prompt!r}, dynamic embed, Qwen "
                            "verifier with the same prompt",
                       {"flow.toml": flow},
                       [metrics("rx_metrics", True), WEBP_DECODER, verifier, metrics("sink_metrics", False)],
                       group))
    return out


# ---- 3 tracking -------------------------------------------------------------------------


def box_log() -> Service:
    return Service("box_log", "detection-log", "engines/detection-log", {
        "detector": "box_rerank", "images": False, "csv": f"{LOG_DIR}/boxes.csv"},
        comment="Logs the box box_rerank reports on each frame it decides, and when; no images")


def box_rerank(args: dict, comment: str) -> Service:
    return Service("box_rerank", "clic_box_rerank", "engines/clic", {
        "detector": "yolo", "confidence": 0.5, "log_candidates": f"{LOG_DIR}/candidates.csv", **args, **SEND_QUEUE},
        comment=comment)


def tracking() -> list[Dir]:
    base = "3-tracking"
    track_edges = [("vehicle.rgb", "local.yolo"), ("vehicle.rgb", "local.box_rerank"), ("vehicle.rgb", "local.box_log")]
    local_flow = flow_toml(track_edges, "rgb -> yolo, box_rerank (picks among yolo's boxes), box_log (its picks); "
                                        "all on fermi, nothing sent")
    learn_edges = [*track_edges, ("local.box_rerank.reintegration", "local.webp_encoder"),
                   ("local.webp_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.webp_decoder"),
                   ("remote.webp_decoder", "remote.verifier")]
    learn_flow = flow_toml(learn_edges, "rgb -> yolo, box_rerank, box_log (fermi); box_rerank.reintegration -> "
                                        "webp_encoder ==network (30 s)==> rx_metrics -> webp_decoder -> verifier (Qwen)")
    dog = SOURCES["dog_track"]

    def dog_yolo():
        # Low confidence, so box_rerank sees the boxes YOLO is unsure of too
        return qnn(0.25, early_discard=False, model=ROBODOG_MODEL, classes=[ROBODOG])

    rerank = Dir(
        f"{base}/3.2.1-box_rerank", '3.2.1 box_rerank, text prompt "a quadruped robotic dog", no verifier',
        {"flow.toml": local_flow}, [],
        per_source(("dog_track",), ("none",), lambda s, pad: [
            drone(s, pad), dog_yolo(),
            # box_rerank needs a verifier's name; none is in the flow (its
            # reintegration has no edge), so it ranks by the prompt alone
            box_rerank({"verifier": "verifier", "class": ROBODOG, "prompt": "a quadruped robotic dog"},
                       "Reports the robotic dog box most like the prompt, among yolo's; no verifier in the flow"),
            box_log()], targets=(ROBODOG,), trials=1, warmup=TRACK_WARMUP_S))

    verifier_dog = Service("verifier", "verifier", "engines/clic", {
        "image": "robodog.webp", "question": "box", "min_side": 224, "log_tiles": True},
        comment="Qwen3-VL (Ollama) answers box_rerank's crops for robodog.webp (image_mode class, the default)")
    learning = Dir(
        f"{base}/3.2.2-box_rerank-learning", "3.2.2 box_rerank, image prompt robodog.webp, learning, Qwen verifier",
        {"flow.toml": learn_flow},
        [metrics("rx_metrics", True), WEBP_DECODER, verifier_dog],
        per_source(("dog_track",), DEFAULT_PROFILES, lambda s, pad: [
            drone(s, pad), dog_yolo(),
            box_rerank({"verifier": "verifier", "class": ROBODOG, "prompt": VERIFIER_TEXT["robodog.webp"],
                        "ignore_new": False, "defer_similar": True, "log_tiles": True},
                       f"Reports the robotic dog box most like {VERIFIER_TEXT['robodog.webp']!r}, the verifier's "
                       "text for robodog.webp, learning from the verifier; follows its prompt heartbeat "
                       "(ignore_new off)"),
            box_log(), webp_encoder()],
            targets=(ROBODOG,), warmup=TRACK_WARMUP_S),
        ["robodog.webp"])

    # 3.3: one directory per person, as the verifier's reference differs
    gating = []
    for person, shirt, srcs in (("red", "red_shirt.png", ("tunnel_720p", "ric_back_720p")),
                                ("gray", "gray_shirt.png", ("tunnel_gray_720p", "ric_back_gray_720p"))):
        cls = f"{person} shirt"
        verifier = Service("verifier", "verifier", "engines/clic", {
            "image": shirt, "image_mode": "descriptive", "question": "box", "min_side": 224, "log_tiles": True},
            comment=f"Qwen3-VL (Ollama) answers box_rerank's crops for {shirt}, described (image_mode descriptive) "
                    "so it can tell this person from others")

        def fermi(s, pad, shirt=shirt, cls=cls):
            return [
                drone(s, pad),
                qnn(0.25, early_discard=False, model=TRACK_COCO_MODEL),
                # The gate needs text, so the cutout is the verifier's: box_rerank
                # starts on its description (image_mode descriptive) and follows its
                # prompt heartbeat, whose class "a person" is the gate's own
                box_rerank({"verifier": "verifier", "class": cls, "classes": [L.PERSON],
                            "prompt": VERIFIER_TEXT[shirt], "gate": True, "learn_similarity": 0.95, "ignore_new": False, "defer_similar": True,
                            "log_tiles": True},
                           f"Reports the person the verifier's description of {shirt} fits, among yolo's people, "
                           "gated (instance gating)"),
                box_log(), webp_encoder()]

        gating.append(Dir(
            f"{base}/3.3-instance-gating/{person}", f"3.3 instance gating, image prompt {shirt}, Qwen verifier",
            {"flow.toml": learn_flow}, [metrics("rx_metrics", True), WEBP_DECODER, verifier],
            per_source(srcs, DEFAULT_PROFILES, fermi, targets=(cls,), warmup=TRACK_WARMUP_S),
            [shirt]))
    return [rerank, learning, *gating]



def shortlist() -> list[Dir]:
    """1 trial, normal profile only, on the 5 WiSARD shortlist sequences (snow, forest1-3, coast):
    2.1.2-style YOLO early discard + crop, and 2.2.2-style cliped text-prompt + visual learning."""
    crop_rx = [("local.webp_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.webp_decoder")]
    log_edge = ("vehicle.rgb", "local.yolo_log")

    def crop_fermi(s, pad):
        return [drone(s, pad), qnn(SEARCH_CONF, model=SEARCH_XL_MODEL, classes=["person"]), yolo_log(),
                crop("webp_decoder", "person"), webp_encoder()]

    crop_dir = Dir(
        "2-search/2.1-yolo/2.1.2-yolo-crop-shortlist",
        "2.1.2 YOLO26-XL early discard + crop to the best person, WebP: WiSARD shortlist, normal, 1 trial",
        {"flow.toml": flow_toml([("vehicle.rgb", "local.yolo"), ("local.yolo", "local.reduce"),
                                 ("local.reduce", "local.webp_encoder"), *crop_rx, log_edge],
                                "rgb -> yolo -> reduce (crop) -> webp_encoder ==network==> rx_metrics -> webp_decoder "
                                "(lambda2); rgb -> yolo_log")},
        [metrics("rx_metrics", True), WEBP_DECODER],
        per_source(SHORTLIST, ("normal",), crop_fermi, targets=(L.PERSON,), trials=1))

    edge = [("vehicle.rgb", "local.cliped"), ("local.cliped.reintegration", "local.webp_encoder"),
            ("local.webp_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.webp_decoder")]
    verified_flow = flow_toml([*edge, ("remote.webp_decoder", "remote.verifier"), ("remote.verifier", "remote.sink_metrics")],
        "rgb -> cliped (a dead end); "
        "cliped.reintegration -> webp_encoder ==network==> rx_metrics -> webp_decoder -> verifier (Qwen) -> sink_metrics")

    def dt_fermi(src, pad):
        args = {"prompt": "person", "verifier": "verifier", "learn": True,
                "ignore_new": False, "defer_similar": True,
                "log_sent": f"{LOG_DIR}/sent.csv", "log_scored": f"{LOG_DIR}/scored.csv", **SEND_QUEUE}
        tile, stride = TILE.get(src.name, (200, 150))
        if (tile, stride) != (200, 150):
            args.update(tile_size=tile, stride=stride)
        return [
            drone(src, pad),
            Service("cliped", "clic_tile_search", "engines/clic", args,
                    comment="CLIP edge filter, prompt 'person', 200 px tiles, visual learning + defer similar; "
                            "a tile is queued until the verifier answers it; logs each frame scored and each "
                            "tile queued"),
            webp_encoder(),
        ]

    verifier = Service("verifier", "verifier", "engines/clic", {"prompt": "person"},
                       comment="Qwen3-VL (Ollama) answers each tile for prompt 'person'; its no's become "
                               "cliped's backgrounds")

    dt_dir = Dir(
        "2-search/2.2-cliped/2.2.2-cliped-text-learning-shortlist",
        "2.2.2 cliped, text prompt 'person', visual learning + defer similar, Qwen verifier: "
        "WiSARD shortlist, normal, 1 trial",
        {"flow.toml": verified_flow},
        [metrics("rx_metrics", True), WEBP_DECODER, verifier, metrics("sink_metrics", False)],
        per_source(SHORTLIST, ("normal",), dt_fermi, targets=ANYONE, fail_classes=lambda src: (L.PERSON,), trials=1))


    edge2 = [("vehicle.rgb", "local.yolo"), ("vehicle.rgb", "local.box_rerank"),
             ("local.box_rerank.reintegration", "local.webp_encoder"),
             ("local.webp_encoder", "remote.rx_metrics"), ("remote.rx_metrics", "remote.webp_decoder"),
             ("remote.webp_decoder", "remote.verifier"), ("remote.verifier", "remote.sink_metrics")]
    ss_flow = flow_toml(edge2, "rgb -> yolo (objectness proposals), box_rerank (reranks them); "
                               "box_rerank.reintegration -> webp_encoder ==network==> rx_metrics -> webp_decoder -> "
                               "verifier (Qwen) -> sink_metrics")

    def ss_fermi(src, pad):
        return [
            drone(src, pad),
            qnn(0.64, person=False, classes=["object"], model=PF_OBJ_MODEL, nms_iou_threshold=0.7),
            Service("box_rerank", "clic_smart_search", "engines/clic", {
                "detector": "yolo", "verifier": "verifier", "class": L.PERSON, "classes": ["object"],
                "prompt": "person", "max_candidates": 5,
                "embed_mode": "dynamic", "min_embed_side": 64, "verify_side": 160,
                "veto_jump": True, "repeat_matches": 10, "repeat_window": 5.0,
                "prompt_filter": True, "min_prompt_score": 0.0, "dedupe_overlap": 0.8,
                "log_candidates": f"{LOG_DIR}/candidates.csv", "log_answers": f"{LOG_DIR}/answers.csv",
                **SEND_QUEUE},
                comment="clic_smart_search: the 5 most object-like proposals of each frame, embedded by CLIP "
                        "(dynamic embed), reranked against 'person'; Qwen verifier with the same prompt; "
                        "every unvetoed candidate is queued, confirmed or not"),
            webp_encoder(),
        ]

    ss_verifier = Service("verifier", "verifier", "engines/clic", {"prompt": "person", "question": "box", "min_side": 224},
                          comment="Qwen3-VL (Ollama) answers whether the box drawn in red is 'person'; its "
                                  "answers are box_rerank's learning")

    ss_dir = Dir(
        "2-search/2.2-cliped/2.2.4-smart-search-shortlist",
        "2.2.4 smart search (box_rerank), text prompt 'person', dynamic embed, Qwen verifier: "
        "WiSARD shortlist, normal, 1 trial",
        {"flow.toml": ss_flow},
        [metrics("rx_metrics", True), WEBP_DECODER, ss_verifier, metrics("sink_metrics", False)],
        per_source(SHORTLIST, ("normal",), ss_fermi, targets=ANYONE, fail_classes=lambda src: (L.PERSON,), trials=1))

    return [crop_dir, dt_dir, ss_dir]


def all_dirs() -> list[Dir]:
    return [*yolo(), *cliped(), *smart_search(), *tracking(), *shortlist()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print the directories and experiments, write nothing")
    parser.add_argument("--root", type=Path, default=LAB)
    args = parser.parse_args(argv)
    total = 0
    for d in all_dirs():
        if args.list:
            print(d.path)
            for e in d.exps:
                print(f"  {e.name:24} {','.join(e.profiles):45} {e.trials} trial(s)")
                total += len(e.profiles)
            continue
        out = d.write(args.root)
        print(f"wrote {out.relative_to(L.REPO_ROOT)} ({len(d.exps)} experiments)")
    if args.list:
        print(f"{total} profile runs (trials each)")
    for w in sorted(WARNINGS):
        print(w)
    for s in SOURCES.values():
        if s.labels is None:
            print(f"note: labels/{s.label or s.name}.json is missing: it can't be scored or given malicious failpoints")


if __name__ == "__main__":
    main()
