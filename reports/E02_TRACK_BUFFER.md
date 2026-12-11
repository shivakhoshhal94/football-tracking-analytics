# E02 — Track buffer optimization

## Runner integrity and hypothesis

The on-disk `sportsmot_benchmark.py` has 209 lines and still contains sequence validation, pixel-checked input staging, inference, MOT conversion, scoring, plots and the shared TrackEval adapter. The previous deletion was cleanup of the workspace staging copy after deployment to the D: project. The installed project runner and baseline script were kept as written. The E02 aggregation called the same TrackEval adapter and verified every replayed control score against its saved per-sequence result.

We tested whether retaining lost tracks for 60 or 90 frames lets ByteTrack recover identities it would expire at 30 frames. We swept both buffers at detector confidence 0.10 and 0.25. We kept both SportsMOT clips, the detector outputs, class filter, tracker algorithm and all other settings fixed. Each run started with a fresh tracker.

In the installed Ultralytics 8.4.227 implementation, `BYTETracker` assigns `max_frames_lost = args.track_buffer` directly. The counter advances on every frame update, including empty frames. Lost tracks enter the first, high-confidence association pool. Low-confidence association is restricted to unmatched active tracks. Stale removal runs after association and marks a still-lost track removed when `frame_id - end_frame > max_frames_lost`. The pool merge drops removed tracks. There is no frame-rate rescaling in this constructor. On these 25 FPS clips, 30, 60 and 90 frames correspond to 1.2, 2.4 and 3.6 seconds of frame time. A match can still occur after exactly that many intervening missed frames because association runs before pruning.

## Replay and timing

Saved detector rows were replayed in their original per-frame order as float32 boxes, confidences and COCO class IDs. Stock ByteTrack does not use the frame image or appearance features in this path. All four control replays reproduced every assigned and blank ID, the MOT files byte for byte, and the saved TrackEval scores before the sweep was accepted. No detector inference was needed.

Tracker FPS measures only the sum of `BYTETracker.update` calls, excluding decoding, box construction, diagnostic logging, output writes and evaluation. Combined tracker FPS uses total processed frames divided by total update time. These single measurements are separate from the previous end-to-end inference FPS.

## Combined results

HOTA, MOTA, IDF1, MOTP, DetA, AssA, precision and recall are percentages. The combined scores are TrackEval's `COMBINED_SEQ` over both clips. Person IDs and gaps are summed per sequence. Short IDs appear on at most five distinct frames. An internal gap is one or more missing frames between successive observations of the same ID.

| Run | Confidence | Buffer | HOTA | MOTA | IDF1 | MOTP | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | Person IDs | Short IDs | Internal gaps | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 0.25 | 30 | 53.44 | 75.53 | 55.92 | 85.15 | 66.19 | 43.39 | 92.64 | 83.41 | 949 | 2377 | 180 | 261 | 190 | 40 | 110 | 498.7 |
| E01 | 0.10 | 30 | 53.58 | 76.37 | 56.12 | 85.01 | 66.82 | 43.23 | 92.44 | 84.48 | 990 | 2223 | 173 | 237 | 182 | 31 | 86 | 575.4 |
| E02-A | 0.10 | 60 | 53.59 | 76.35 | 56.13 | 85.01 | 66.82 | 43.25 | 92.44 | 84.48 | 990 | 2223 | 176 | 237 | 182 | 32 | 89 | 470.9 |
| E02-B | 0.10 | 90 | 53.33 | 76.33 | 55.74 | 85.01 | 66.82 | 42.82 | 92.44 | 84.48 | 990 | 2223 | 178 | 237 | 181 | 33 | 92 | 498.0 |
| E02-C | 0.25 | 60 | 53.45 | 75.51 | 55.93 | 85.15 | 66.19 | 43.41 | 92.64 | 83.41 | 949 | 2377 | 183 | 261 | 190 | 41 | 114 | 575.4 |
| E02-D | 0.25 | 90 | 53.25 | 75.50 | 55.53 | 85.15 | 66.22 | 43.07 | 92.64 | 83.43 | 949 | 2374 | 187 | 263 | 191 | 42 | 117 | 530.3 |

![Combined E02 scores across tracker buffers](../assets/sportsmot/e02_track_buffer.png)

At 60 frames, both confidence settings gained about 0.02 percentage points in combined HOTA and about 0.01 to 0.02 points in IDF1. Both added three ID switches and left fragmentation unchanged. The score gain came from the first clip. At 90 frames, combined HOTA, IDF1 and AssA fell below the corresponding 30-frame controls at both confidence levels. The second clip provided most of the decline. The 0.10 setting had higher combined HOTA and IDF1 and fewer switches than 0.25 at each buffer, while 0.25 retained higher AssA at each buffer. There is no consistent identity benefit from extending retention.

## Per-sequence results

### v_ITo3sCnpw_k_c010

| Run | Confidence | Buffer | HOTA | MOTA | IDF1 | MOTP | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | Person IDs | Short IDs | Internal gaps | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 0.25 | 30 | 55.57 | 76.24 | 58.68 | 84.52 | 65.77 | 47.27 | 92.89 | 83.75 | 494 | 1252 | 85 | 128 | 95 | 21 | 52 | 483.1 |
| E01 | 0.10 | 30 | 55.59 | 76.98 | 58.55 | 84.41 | 66.39 | 46.88 | 92.67 | 84.80 | 517 | 1171 | 86 | 113 | 93 | 17 | 35 | 584.1 |
| E02-A | 0.10 | 60 | 55.62 | 76.94 | 58.58 | 84.41 | 66.39 | 46.93 | 92.67 | 84.80 | 517 | 1171 | 89 | 113 | 93 | 18 | 38 | 523.5 |
| E02-B | 0.10 | 90 | 55.55 | 76.94 | 58.58 | 84.41 | 66.39 | 46.82 | 92.67 | 84.80 | 517 | 1171 | 89 | 113 | 92 | 18 | 39 | 560.2 |
| E02-C | 0.25 | 60 | 55.60 | 76.20 | 58.71 | 84.52 | 65.77 | 47.31 | 92.89 | 83.75 | 494 | 1252 | 88 | 128 | 95 | 22 | 55 | 611.0 |
| E02-D | 0.25 | 90 | 55.60 | 76.20 | 58.71 | 84.52 | 65.77 | 47.31 | 92.89 | 83.75 | 494 | 1252 | 88 | 128 | 95 | 22 | 55 | 559.2 |

### v_2QhNRucNC7E_c017

| Run | Confidence | Buffer | HOTA | MOTA | IDF1 | MOTP | DetA | AssA | precision | recall | FP | FN | IDSW | Frag | Person IDs | Short IDs | Internal gaps | Tracker FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E00 | 0.25 | 30 | 50.82 | 74.71 | 52.70 | 85.89 | 66.70 | 38.92 | 92.36 | 83.01 | 455 | 1125 | 95 | 133 | 95 | 19 | 58 | 519.6 |
| E01 | 0.10 | 30 | 51.12 | 75.66 | 53.28 | 85.71 | 67.33 | 39.02 | 92.17 | 84.11 | 473 | 1052 | 87 | 124 | 89 | 14 | 51 | 565.0 |
| E02-A | 0.10 | 60 | 51.12 | 75.66 | 53.28 | 85.71 | 67.33 | 39.02 | 92.17 | 84.11 | 473 | 1052 | 87 | 124 | 89 | 14 | 51 | 418.5 |
| E02-B | 0.10 | 90 | 50.59 | 75.63 | 52.43 | 85.71 | 67.33 | 38.22 | 92.17 | 84.11 | 473 | 1052 | 89 | 124 | 89 | 15 | 53 | 437.6 |
| E02-C | 0.25 | 60 | 50.82 | 74.71 | 52.70 | 85.89 | 66.70 | 38.92 | 92.36 | 83.01 | 455 | 1125 | 95 | 133 | 95 | 19 | 59 | 536.6 |
| E02-D | 0.25 | 90 | 50.36 | 74.69 | 51.82 | 85.89 | 66.75 | 38.18 | 92.36 | 83.06 | 455 | 1122 | 99 | 135 | 96 | 20 | 62 | 498.2 |

## Identity case review

We checked reactivated person tracks by independently matching assigned boxes to player GT within each endpoint frame at IoU 0.50. This is a local association check. CLEAR metrics still come from TrackEval. A missing endpoint match is inconclusive, and these checks do not imply that a player was visible throughout the gap. This table counts events with at least 30 intervening frames without an observation.

| Run | Sequence | Same GT | Different GT | Unmatched endpoint |
|---|---|---:|---:|---:|
| E00 | v_ITo3sCnpw_k_c010 | 0 | 1 | 0 |
| E00 | v_2QhNRucNC7E_c017 | 0 | 0 | 0 |
| E01 | v_ITo3sCnpw_k_c010 | 0 | 2 | 0 |
| E01 | v_2QhNRucNC7E_c017 | 0 | 0 | 0 |
| E02-A | v_ITo3sCnpw_k_c010 | 2 | 2 | 0 |
| E02-A | v_2QhNRucNC7E_c017 | 0 | 0 | 0 |
| E02-B | v_ITo3sCnpw_k_c010 | 2 | 2 | 1 |
| E02-B | v_2QhNRucNC7E_c017 | 0 | 2 | 0 |
| E02-C | v_ITo3sCnpw_k_c010 | 2 | 1 | 0 |
| E02-C | v_2QhNRucNC7E_c017 | 0 | 0 | 1 |
| E02-D | v_ITo3sCnpw_k_c010 | 2 | 1 | 0 |
| E02-D | v_2QhNRucNC7E_c017 | 1 | 2 | 1 |

- **Recovery.** E02-A kept track 405 matched to GT 16 on frames 388 and 445 of the first clip, across 56 missed frames. The E01 control matched GT 16 with IDs 405 and 507 at those endpoints.
- **Incorrect reassociation.** E02-B reused track 202 on the second clip after 78 missed frames. The endpoint match went from GT 5 at frame 238 to GT 4 at frame 317. The E01 control used separate IDs, 202 and 161. I checked the predicted and GT boxes in both endpoint images.

The local endpoint crops use blue for predictions and green for ground truth. They stay in the ignored output directory alongside the full TrackEval results. [Machine-readable results](../assets/sportsmot/e02_track_buffer.json)

## Reproduce

Use the existing baseline and TrackEval environments, saved E00 and E01 detector CSVs and local SportsMOT inputs. Use an unused work path.

```powershell
$work = 'outputs/sportsmot/e02_track_buffer_repeat'
.\.venv\inference\Scripts\python.exe -m experiments.track_buffer_experiment replay $work --track-buffers 60 90
.\.venv\trackeval\Scripts\python.exe -m experiments.track_buffer_experiment score $work
.\.venv\trackeval\Scripts\python.exe -m evaluation.plot_track_buffer $work
```

## Recommendation and limitations

Carry forward E01 at confidence **0.10 with buffer 30**, and keep E00 at confidence 0.25 with buffer 30 as the control. The small combined gain at 60 came with more switches and did not improve the second sequence. The 90-frame setting incurred clearer identity costs. Both clips are development data. The two clips cannot establish generalization, and the single tracker timings are sensitive to runtime noise.
