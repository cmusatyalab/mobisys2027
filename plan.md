# Mobisys 2027 Lab Experiments
Some of these experiments will use the auto-runner. Some will have to be external experiments that have scripts
associated with them. Be sure to put the associated scripts for an experiment in their directory.

These are the datasets that will be used for lab numbers.
Search datasets (on lambda and lambda2):
- nomad1
- nomad2
- nomad3
- nomad4
- nomad5
- mobdrone1
- mobdrone2
- mobdrone3
- sard
- mmla_3min
Instance datasets (on lambda):
- tunnel
- ric_back
Tracking datasets (on lambda):
- dog_track
- infer_track

Each of the following headers should be added to a folder of that name. All experiments will be run on lambda2 and
will use root@fermi (fermi) as the child daemon. Edges marked as R-> cross over the network.

Lossy experiments (intermittent, malicious) end with a 60 s grace period, padded with black frames, so queued
items can still be delivered. Every reintegration queue holds up to 512 items and resends after 30 s. Any experiment
that uses cliped/box_rerank should also include a 20s warmup period that allows cliped to load onto the HTP.

## 1-bench
You can derive these from the Google Sheet[https://docs.google.com/spreadsheets/d/1-so_lnaRN9hGMJF5UQSGeSVf-BhsxlIhcifPYa9PpII/edit?usp=sharing].

### 1.1-quant
_Graphs_:
line graph, x axis QP, y axis mAP 50-95, YOLOE 26X ("person"), add a horizontal line showing YOLO XL-Quantized mAP 50-95
line graph, x axis resolution (high to low) , y axis mAP 50-95, YOLOE 26X ("person"), add a horizontal line showing YOLO XL-Quantized mAP 50-95

### 1.2-latency
_Notes_: These can be found in the 1.1 tab in columns K-P
_Graphs_:
CDF showing fermi -> cloudlet, p95 marked
CDF showing drone -> fermi, p95 marked
CDF showing drone -> cloudlet, p95 marked

## 2-search
Search experiments will use a metric from NIST called Normalized Detection Cost Rate. This will show how well
an algorithm sees _all_ targets rather than rewarding an algorithm that just shows one occurence of a target
a lot, without showing other occurences. You can look up how to structure this, and ask me any questions. This
will be referred to as NDCR in metrics. Occurences found only matters for the nomad*, mobdrone*,
mmla_3min and field_search datasets. On these datasets, targets appear closely bunched together with temporal locality. This
bunch of frames corresponding to a single target is deemed an "occurence".
NDCR = P_miss + beta * R_FA, beta = C_FA / (C_miss * R_target), with C_miss = 10, C_FA = 1 and R_target the
dataset's own rate of occurrences per hour. P_miss is the fraction of occurrences with nothing delivered for them;
R_FA is false alarms per hour of video, where every delivered item (frame, crop or tile) holding no target is one
false alarm. NDCR is not computed for sard, and sard has no malicious profile.

### 2.1-yolo
All YOLO search experiments should use quantized XL 640x384 unless otherwise specified. In all YOLO cases,
confidence should be set to 0.1.

#### 2.1.1-yolo-recall-curve
_Notes_: run with only early discard enabled, class person, conf variable
_Videos_: sard, nomad5, mobdrone3
_Metrics_: total bytes transmitted, FPs, TPs, recall, NDCR
_Trials_: vary conf from 0.01 -> 1.0 in 0.1 increments
_Flow_:
video -> detector qnn -> H264 encoder R-> H264 decoder
_Graphs_:
replicate ~/Downloads/example.gif for each video with the same type of figure

#### 2.1.2-yolo-crop
_Notes_: run with early discard enabled, crop enabled, class person, conf set to 0.1.
_Videos_: sard, nomad*, mobdrone*
_Metrics_: throughput, end-to-end latency, mean/median/p95 power usage, total bytes transmitted, NDCR, 
precision, effective recall, occurrences found (when applicable)
_Profiles_: normal, limited, degraded, intermittent, malicious (only blackouts when seeing people)
_Trials_: 3
_Flow_:
video -> detector qnn -> detector-crop -> webp encoder R-> webp decoder

#### 2.1.3-yolo-reintegration
_Notes_: run with early discard enabled, crop enabled, reintegration, class person, conf 0.1.
_Videos_: sard, nomad*, mobdrone*
_Metrics_: throughput, end-to-end latency, mean/median/p95 power usage, total bytes transmitted, NDCR,
precision, effective recall, occurrences found (when applicable)
_Profiles_: normal, limited, degraded, intermittent, malicious (only blackouts when seeing people)
_Trials_: 3
_Flow_:
video -> detector qnn -> detector-crop
detector-crop.reintegration -> webp encoder R-> webp decoder

### 2.2-cliped

#### 2.2.1-cliped-text
_Notes_: prompt is "person", "African Wild Dog" for mmla; use 140px for nomad*, 200px (the default) for everything else
_Videos_: sard, nomad*, mobdrone*, mmla_3min
_Metrics_: throughput (on cliped and on verifier), end-to-end latency, mean/median/p95 power usage, total bytes transmitted, NDCR,
precision, effective recall, occurrences found (when applicable)
_Profiles_: normal, limited, degraded, intermittent, malicious (only blackouts when seeing people or dogs)
_Trials_: 3
_Flow_:
video -> cliped
cliped.reintegration -> webp encoder R-> webp decoder

#### 2.2.2-cliped-text-learning
_Notes_: prompt is "person", "African Wild Dog" for mmla, visual learning enabled with defer similar, Qwen verifier with same prompt,
use 140px for nomad*, 200px (the default) for everything else
_Videos_: sard, nomad*, mobdrone*, mmla_3min
_Metrics_: throughput (on cliped and on verifier), end-to-end latency, mean/median/p95 power usage, total bytes transmitted, NDCR,
precision, effective recall, occurrences found (when applicable)
_Profiles_: normal, limited, degraded, intermittent, malicious (only blackouts when seeing mannequins, people, or dogs)
_Trials_: 3
_Flow_:
video -> cliped
cliped.reintegration -> webp encoder R-> webp decoder -> verifier (Qwen)

#### 2.2.2-baseline
_Notes_: prompt is "person", "African Wild Dog" for mmla, using YOLOE 26X
_Videos_: sard, nomad*, mobdrone*, mmla_3min
_Metrics_: throughput, end-to-end latency, mean/median/p95 power usage, total bytes transmitted, NDCR,
precision, effective recall, occurrences found (when applicable)
_Trials_: 1
_Flow_:
None, direct action on video at 720p, and at 360p

#### 2.2.3-cliped-image-learning
_Notes_: mannequin.jpeg on verifier in image descriptive mode where cliped has ignore_new false, same learning settings as 2.2.2; use 200px; cliped starts on the verifier's description of mannequin.jpeg ("Mannequin in dark green shirt and black pants with white stripes"), so it needn't wait for the first heartbeat. Everywhere cliped or box_rerank has ignore_new off, it starts on the verifier's text (3.2.2: "a quadruped robot dog"; 3.3: "Person in red shirt and dark shorts walking", "Man in light blue shirt and dark pants walking")
_Videos_: field_search
_Metrics_: throughput (on cliped and on verifier), end-to-end latency, mean/median/p95 power usage, total bytes transmitted, NDCR,
precision, effective recall, occurrences found (when applicable)
_Profiles_: normal, limited, degraded, intermittent, malicious (only blackouts when seeing mannequins)
_Trials_: 3
_Flow_:
video -> cliped
cliped.reintegration -> webp encoder R-> webp decoder -> verifier (Qwen)

#### 2.2.3-baseline
_Notes_: prompt is mannequin.jpeg, using YOLOE 26X
_Videos_: field_search
_Metrics_: throughput, end-to-end latency, mean/median/p95 power usage, total bytes transmitted, NDCR,
precision, effective recall, occurrences found (when applicable)
_Trials_: 1
_Flow_:
None, direct action on video at 720p, and at 360p

## 3-tracking

### 3.1-baseline
_Notes_: check highest confidence box only against labels (need to be generated) tracking the robotic dog, YOLOE-26X with prompt "a quadruped robotic dog"
and RFDETR2XL (which should have a trained robotic dog model on lambda or lambda2)
_Videos_: dog_track
_Metrics_: % of frames with correct highest confidence detection, precision, recall, average GPU inference time per frame
_Trials_: 1
_Script_:
Run full video with every frame on YOLO-E and then on DETR

### 3.2.1-box_rerank
_Notes_: prompt is "a quadruped robotic dog"
_Videos_: dog_track
_Metrics_: % of _processed_ frames with correct highest confidence detection, latency, throughput, effective precision, effective recall
_Trials_: 1
_Flow_:
video -> yolo S 640x384 (dog model, class "robotic dog") -> box_rerank

### 3.2.2-box_rerank-learning
_Notes_: prompt for Qwen verifier is robodog.webp, image mode class (default), ignore_new false, learning settings from 2.2.2
_Videos_: dog_track
_Metrics_: % of _processed_ frames with correct highest confidence detection, precision, effective recall, throughput (box_rerank and verifier)
_Profiles_: normal, limited, degraded, intermittent
_Trials_: 3
_Flow_:
video -> yolo S 640x384 (dog model, class "robotic dog") -> box_rerank
box_rerank.reintegration -> webp encoder ->(30s timeout) webp decoder

### 3.3-instance-gating
_Notes_: prompt is cutout of each different person as separate runs in tunnel video (red shirt and gray shirt), then run through
tunnel video plus ric_back put together; learning settings from 2.2.2 
_Videos_: ric_back, tunnel
_Metrics_: % of _processed_ frames with correct highest confidence detection, precision, effective recall, throughput (box_rerank and verifier)
_Profiles_: normal, limited, degraded, intermittent
_Trials_: 3
_Flow_:
video -> yolo S 640x384 (COCO model, class "person") -> box_rerank
box_rerank.reintegration -> webp encoder ->(30s timeout) webp decoder

# Mobisys 2027 Live Experiments
The data from these has already been collected on root@lambda. Tracking traces are in ddil_tracking, mission inference are in vlm_infer.
I'd like you to just score the vlm_infer videos in the same way you scored the ddil_tracking experiments, but on the target with the
bucket hat and dark clothes _after_ disconnection. Disconnection happens one minute into the mission, which then causes the drone to pause
for 2 seconds, and then track the dark clothed person. I want you to collect tracking metrics on this section up until the drone stops
moving, and present them as infer.csv.
