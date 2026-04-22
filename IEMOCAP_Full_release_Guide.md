# IEMOCAP Full Release Data Guide

## Overview

This guide covers only the **dataset details** for `IEMOCAP_full_release`.

It focuses on:

- data structure
- text files
- audio files
- video files
- label files
- alignment files
- MoCap files
- counts
- one real example row with fields

All paths below are written as **relative paths** starting from:

`IEMOCAP_full_release/`

## Top-Level Structure

```text
IEMOCAP_full_release/
|-- Documentation/
|-- Session1/
|-- Session2/
|-- Session3/
|-- Session4/
`-- Session5/
```

## Session Structure

Each session has this structure:

```text
IEMOCAP_full_release/SessionX/
|-- dialog/
|   |-- EmoEvaluation/
|   |-- lab/
|   |-- transcriptions/
|   |-- wav/
|   |-- avi/
|   |-- MOCAP_hand/
|   |-- MOCAP_head/
|   `-- MOCAP_rotated/
`-- sentences/
    |-- ForcedAlignment/
    |-- wav/
    |-- MOCAP_hand/
    |-- MOCAP_head/
    `-- MOCAP_rotated/
```

## What Each Data Folder Contains

### `dialog/transcriptions/`

- one transcript file per dialog
- contains utterance ID, time range, and spoken text

Example file:

`IEMOCAP_full_release/Session1/dialog/transcriptions/Ses01F_impro01.txt`

Example line:

```text
Ses01F_impro01_F000 [006.2901-008.2357]: Excuse me.
```

### `dialog/EmoEvaluation/`

- one label file per dialog
- contains utterance-level categorical labels
- also contains dimensional scores `[Valence, Activation, Dominance]`

Example file:

`IEMOCAP_full_release/Session1/dialog/EmoEvaluation/Ses01F_impro01.txt`

Example summary line:

```text
[6.2901 - 8.2357]	Ses01F_impro01_F000	neu	[2.5000, 2.5000, 2.5000]
```

### `dialog/wav/`

- full dialog audio
- one `.wav` file per dialog

Example file:

`IEMOCAP_full_release/Session1/dialog/wav/Ses01F_impro01.wav`

### `sentences/wav/`

- utterance-level audio
- one `.wav` file per utterance

Example file:

`IEMOCAP_full_release/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav`

### `dialog/avi/DivX/`

- dialog-level video files
- one `.avi` per dialog
- utterance-level video is not pre-cut

Example file:

`IEMOCAP_full_release/Session1/dialog/avi/DivX/Ses01F_impro01.avi`

### `dialog/lab/`

- utterance boundary timing files
- useful for alignment

Example file:

`IEMOCAP_full_release/Session1/dialog/lab/Ses01_F/Ses01F_impro01.lab`

Example lines:

```text
0.0000000 6.2901203 d
6.2901203 8.2356934 Ses01F_impro01_F000
10.0100000 11.3925000 Ses01F_impro01_F001
```

### `sentences/ForcedAlignment/`

- word-level alignment in `.wdseg`
- phoneme-level alignment in `.phseg`

Example files:

- `IEMOCAP_full_release/Session1/sentences/ForcedAlignment/Ses01F_impro01/Ses01F_impro01_F000.wdseg`
- `IEMOCAP_full_release/Session1/sentences/ForcedAlignment/Ses01F_impro01/Ses01F_impro01_F000.phseg`

### `MOCAP_head/`

- head movement and pose values

Example file:

`IEMOCAP_full_release/Session1/sentences/MOCAP_head/Ses01F_impro01/Ses01F_impro01_F000.txt`

Header:

```text
Frame# Time pitch roll yaw tra_x tra_y tra_z
```

### `MOCAP_hand/`

- hand motion values

Example file:

`IEMOCAP_full_release/Session1/sentences/MOCAP_hand/Ses01F_impro01/Ses01F_impro01_F000.txt`

### `MOCAP_rotated/`

- normalized facial marker coordinates

Example file:

`IEMOCAP_full_release/Session1/sentences/MOCAP_rotated/Ses01F_impro01/Ses01F_impro01_F000.txt`

## Naming Convention

### Dialog name

Example:

`Ses01F_impro01`

Meaning:

- `Ses01` = Session 1
- `F` = female actor wears MoCap markers in this recording
- `impro01` = improvisation 1

### Utterance name

Example:

`Ses01F_impro01_F000`

Meaning:

- `Ses01` = Session 1
- `F` after `Ses01` = female actor wears markers
- `impro01` = dialog ID
- final `F000` = utterance spoken by female speaker, index 000

Example:

`Ses01F_impro01_M000`

means:

- same dialog
- female wears markers
- male speaks that utterance

## Real Data Counts From Local Copy

### Global counts

| Item | Count |
|---|---:|
| Sessions | 5 |
| Dialog transcript files | 151 |
| Dialog audio `.wav` files | 151 |
| Dialog video `.avi` files | 151 |
| Emotion evaluation files | 151 |
| Dialog `.lab` files | 302 |
| Utterance audio `.wav` files | 10039 |
| Word alignment `.wdseg` files | 10037 |
| Phoneme alignment `.phseg` files | 10037 |
| Sentence `MOCAP_head` files | 9949 |
| Sentence `MOCAP_hand` files | 10006 |
| Sentence `MOCAP_rotated` files | 9949 |

### Per-session counts

| Session | Dialogs | Dialog audio | Dialog video | Eval files | Utterance audio |
|---|---:|---:|---:|---:|---:|
| Session1 | 28 | 28 | 28 | 28 | 1819 |
| Session2 | 30 | 30 | 30 | 30 | 1811 |
| Session3 | 32 | 32 | 32 | 32 | 2136 |
| Session4 | 30 | 30 | 30 | 30 | 2103 |
| Session5 | 31 | 31 | 31 | 31 | 2170 |

## Emotion Label Counts

These are the raw categorical labels found in the evaluation summaries.

| Label | Meaning | Count |
|---|---|---:|
| `xxx` | no majority label / ambiguous | 2507 |
| `fru` | frustrated | 1849 |
| `neu` | neutral | 1708 |
| `ang` | angry | 1103 |
| `sad` | sad | 1084 |
| `exc` | excited | 1041 |
| `hap` | happy | 595 |
| `sur` | surprised | 107 |
| `fea` | fearful | 40 |
| `oth` | other | 3 |
| `dis` | disgusted | 2 |

## One Real Example Row With Fields

This example comes from the local dataset.

| Field | Value |
|---|---|
| Utterance ID | `Ses01F_impro01_F000` |
| Session | `Session1` |
| Dialog ID | `Ses01F_impro01` |
| Marker wearer | `F` |
| Speaker | `F` |
| Scenario type | `impro` |
| Start time | `006.2901` |
| End time | `008.2357` |
| Transcript text | `Excuse me.` |
| Emotion label | `neu` |
| VAD score | `[2.5000, 2.5000, 2.5000]` |
| Transcript file | `IEMOCAP_full_release/Session1/dialog/transcriptions/Ses01F_impro01.txt` |
| Evaluation file | `IEMOCAP_full_release/Session1/dialog/EmoEvaluation/Ses01F_impro01.txt` |
| Dialog audio | `IEMOCAP_full_release/Session1/dialog/wav/Ses01F_impro01.wav` |
| Utterance audio | `IEMOCAP_full_release/Session1/sentences/wav/Ses01F_impro01/Ses01F_impro01_F000.wav` |
| Dialog video | `IEMOCAP_full_release/Session1/dialog/avi/DivX/Ses01F_impro01.avi` |
| Lab file | `IEMOCAP_full_release/Session1/dialog/lab/Ses01_F/Ses01F_impro01.lab` |
| Word alignment | `IEMOCAP_full_release/Session1/sentences/ForcedAlignment/Ses01F_impro01/Ses01F_impro01_F000.wdseg` |
| Phoneme alignment | `IEMOCAP_full_release/Session1/sentences/ForcedAlignment/Ses01F_impro01/Ses01F_impro01_F000.phseg` |
| Sentence MoCap head | `IEMOCAP_full_release/Session1/sentences/MOCAP_head/Ses01F_impro01/Ses01F_impro01_F000.txt` |
| Sentence MoCap hand | `IEMOCAP_full_release/Session1/sentences/MOCAP_hand/Ses01F_impro01/Ses01F_impro01_F000.txt` |
| Sentence MoCap rotated | `IEMOCAP_full_release/Session1/sentences/MOCAP_rotated/Ses01F_impro01/Ses01F_impro01_F000.txt` |
| Audio sample rate | `16000 Hz` |
| Audio channels | `1` |
| Audio duration | `1.9456 sec` |

## Example Data Snippets

### Transcript snippet

```text
Ses01F_impro01_F000 [006.2901-008.2357]: Excuse me.
Ses01F_impro01_M000 [007.5712-010.4750]: Do you have your forms?
Ses01F_impro01_F001 [010.0100-011.3925]: Yeah.
```

### Emotion summary snippet

```text
[6.2901 - 8.2357]	Ses01F_impro01_F000	neu	[2.5000, 2.5000, 2.5000]
[10.0100 - 11.3925]	Ses01F_impro01_F001	neu	[2.5000, 2.5000, 2.5000]
```

### Word alignment snippet

```text
SFrm  EFrm    SegAScr Word
45    79     186607 EXCUSE(8)
80   105     646000 ME(2)
```

### Phoneme alignment snippet

```text
SFrm  EFrm   SegAScr Phone
45    47     32274 IX SIL K b
48    50    -17465 K IX S i
```

## Data Notes

- transcript files are dialog-level
- dialog audio is full conversation audio
- sentence audio is utterance-level
- video is stored at dialog level
- utterance video clips are not pre-generated
- emotion labels come from `dialog/EmoEvaluation`
- word and phoneme alignments are slightly fewer than utterance audio files
- MoCap coverage is not complete for every utterance
- one actor wears markers per recording, not both

## Dataset Summary

IEMOCAP full release provides:

- text transcripts
- dialog-level audio
- utterance-level audio
- dialog-level video
- utterance emotion labels
- dimensional ratings
- utterance timing
- word timing
- phoneme timing
- head, hand, and facial motion capture
