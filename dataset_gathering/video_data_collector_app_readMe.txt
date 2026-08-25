DYNAMIC SIGN VIDEO DATASET COLLECTOR


#PURPOSE
This collector is designed for a dynamic Sinhala Sign Language Recognition
dataset. The raw video is kept as the master source so that the same recordings
can later produce:
- temporal Media Pipe landmark sequences for LSTM/GRU models;
- numerical landmark features for classical classifier comparisons;
- frames / hand crops for transfer-learning experiments.

#INITIAL DATASET TARGET PER SIGN
Train:       30 clips
Validation:  10 clips
Test:        10 clips
Total:       50 clips per sign

The program does NOT block recordings after these targets. You can add more
clips later or record additional signers.

#20 INITIAL SIGNS
The program deliberately does not hard-code 20 labels. Type each sign and press
"Add / Prepare Sign". This makes the project expandable to new signs later
without changing the source code.

#FOLDER STRUCTURE
dataset/
  01_raw_videos/
    train/
      SIGN_NAME/
    validation/
      SIGN_NAME/
    test/
      SIGN_NAME/
  metadata.csv

#LIVE RECORDING FILE NAME
SIGN__SIGNER__SPLIT__COUNT.mp4

Examples:
AYUBOWAN__S01__TRAIN__001.mp4
AYUBOWAN__S01__VALIDATION__001.mp4
AYUBOWAN__S02__TEST__012.mp4

#PHONE SMART-IMPORT FILE NAME
When recording separately on an iPhone, use the same double-underscore format:

SIGN__SIGNER__TRAIN__001.MOV
SIGN__SIGNER__VALIDATION__001.MOV
SIGN__SIGNER__TEST__001.MOV

The laptop program's "Smart Import Named Phone Videos" function will read the
sign, signer, split, and count from the name, create the correct folder, copy
the file, and append metadata. Existing files are never overwritten.

If you do not want to rename phone files beforehand, choose the sign, split,
and signer in the laptop collector and use "Import to Current Sign / Split".
The collector will rename the files sequentially for you.

#CAMO / IPHONE LIVE CAMERA
1. Start Camo on the iPhone and laptop.
2. Ensure Camo is available as a Windows camera.
3. Run the collector.
4. Click "Scan Cameras".
5. Choose the camera whose preview is your iPhone/Camo feed.
6. Open the camera.

OpenCV cannot always expose friendly camera names. If you only see Camera 0,
Camera 1, etc., simply test the indices. Optionally install pygrabber on Windows
to improve the displayed camera names:
    pip install pygrabber

#DYNAMIC SIGN RECORDING
The default recording is:
- 3-second preparation countdown;
- 4-second clip.

Recommended clip action:
neutral/start position -> complete sign movement -> brief final position.

You can change the clip duration in the GUI. Keep one complete sign per clip.

#IMPORTANT SPLIT RULE
Do NOT split frames from a single video across train/validation/test.
The entire clip belongs to exactly one split. This collector guarantees that
at the raw-video level.

#MULTIPLE SIGNERS
Use S01 for the first person, S02 for the next person, etc. The filename and
metadata record the signer.

#DEPENDENCIES
Install:
    pip install opencv-python pillow

Optional:
    pip install pygrabber

#RUN
From the folder containing the script:
    python dynamic_sign_video_collector.py