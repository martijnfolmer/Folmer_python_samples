# Folmer_python_samples

A collection of practical python sample scripts. It is meant to be reusable, copy+pastable functions that I often use
in projects I'm working on. Feel free to use anything you find here in any way you like.

This is an ongoing process and I will be regularly adding to this repository

## Audio
### TrimWav.py
Shorten a .wav file by trimming the start and end of the audio file

### normalize_audio.py
Uses peak amplitude normalization on audio files in a directory, stores a copy of them

## Datascience
### clusterPoints.py
Cluster points based on proximity using the DBSCAN algorithm
![visualisation of 2d and 3d clustering using the DBSCAN algorithm](readme_img/clusterPoints.png)

### KNNClassification.py
Classify points using the K-nearest neighbors algorithm. Creates a dataset with classified training points and unclassified test points that are classified based on their k nearest neighbors.
![visualisation of KNN classification showing training points and predicted test points](readme_img/knnClassification.png)

### ML_trainMnistClassificationKeras.py
Train a mnist classification model using keras as backend

### ML_trainMnistClassificationUltralytics.py
Train a mnist classification model using the Ultralytics YOLO framework

## DataVisualisation
### 2DPlot.py
Different ways of plotting 2D data
![Example output of the different 2D plots](readme_img/2DPlot.png)

### Scatterplots.py
2D and 3D scatter plots with basic customization
![Example output of 2D and 3D scatter plot](readme_img/scatterplots.png)

## File Handling

### CopyFilesByTypes.py
Crawl through a directory and its subdirectories, and copies any file with a certain extension (given by a list)
to a new directory

### DeleteEverything.py
Delete a directory, including all files, directories, subdirectories, sub-subdirectories etc.

### DeleteFilesContainingSubstring.py
Deletes all files in a directory that have a particular substring in their name (ignores subfolders)

### DirectorySummary.py
Analyze a directory and generate a summary including total file count, total size, file count and size by extension, largest/smallest files. Outputs to console and saves to a txt file.
![Example output of directory summary showing file statistics](readme_img/directorySummary.png)

### FindEmptyDirectories.py
Finds all empty directories in a given directory, and optionally deletes them all

### ListAllFiles.py
Crawl through a directory and its subdirectories using os.walk, and return a list of all file paths. Directories listed in `listToIgnore` are skipped entirely.

### ImageSelector.py
Interactive GUI to step through images in one folder. Use the left key to skip or the right key to copy the current file
into a new folder named <source_folder_name>_selected

### MoveFilesToAnotherDirectory.py
Move all files (including subdirectories) to another directory

### SortFilesByType.py
Sort all files in a directory and subdirectories by file extension, and copy them to new sorted directories

### SynchronizeFolderToBackup
Backup the contents of a source directory to a target directory, and optionally delete all files in target directory which do not have an equivalent in the source

### UnzipFiles.py
Unzip all files in a given directory

### ZipFilesOfAType.py
Find all files with a certain file extension, and copy then combine them into a single zip

## Gamedev

### drawFontsGui.py
Draws a piece of text with all installed fonts on the system, so we can pick one for our purposes

### removeBackgroundToPng.py
Takes the images in a directory, and removes the given background color by doing a flood fill. Saves the result as a png
with a transparant background
![an example of a megaman sprite where the white is removed and transparant png is saved](readme_img/removeBackgroundToPng.png)

### replaceColorImg.py
Replace a color within a certain tolerance with another color, keeping offsets in mind so the replaced color still
has gradients
![an example of replacing blue with green on a megaman sprite](readme_img/replaceColorImg.png)

## Images

### ArucoMarkerDetection.py
Detection aruco markers in an image
![5 6x6 aruco markers are identified in an image](readme_img/arucoMarkerDetection.png)

### ConvertImagesToGrayscaleDir.py
Converts images from color to grayscale

### ConvertImagesTypeDir.py
Converts images from one format to another.

### CreateQRcode.py
Creates a qr code with some data encoded using the qrcode library
![Qr code](readme_img/qr_code_img.png)

### CrossFadeImages.py
Blend two images with a configurable mix ratio (cross-fade). The second image is resized to match the first if sizes differ. IN the example, the mix ratio is 0.5, so both are taken.
![two color fields blended into a single cross-faded image](readme_img/CrossFadeImages.png)

### EdgeDetection.py
Find the edges of an image using opencvs canny edge detection
![the image and its edge detection](readme_img/edgedetection.png)

### FindDuplicateImages_md5.py
Find duplicate images in a directory based on md5 hash and metadata.

### FindDuplicateImages_size_and_pixels.py
Find duplicate images in a directory based on pixel information and size

### FindDuplicateImages_ssim.py
Find duplicate images using SSIM (Structural Similarity). Each image is resized to a fixed comparison size, then compared to already-kept uniques, pairs at or above an SSIM threshold are treated as duplicates (first file kept). Requires scikit-image. Moves duplicates to a "duplicate_images" subdirectory.

### Letterboxing.py
Resize images but keep their aspect ratio, and put a certain color as a letterbox around it
![3 images that are resized to 640x640 with a gray background as letterbox](readme_img/Letterboxing.png)

### MosaicCreationFromDir.py
Create mosaics from random images in a directory
![mosaic showing a grid of random images](readme_img/MosaicCreationFromDir.png)

### ORBComparison.py
Compare 2 images using ORB to check for feature matching and alignment issues
![2 images with matches between where we see similar features](readme_img/ORBComparison.png)

### FindRotationTwoImages.py
Calculate rotation and translation (horizontal/vertical shifts) between two images using ORB feature matching. Useful for detecting camera misalignment. Returns rotation angle in degrees and translation in pixels.
![Two images with matched features showing rotation and translation information](readme_img/orbRotation.png)

### ResizeImagesDir.py
Converts images from one size to another.

### ResizeImagesMaxDimensionsDir.py
Resizes images that exceed maximum width/height limits while preserving aspect ratio. Images already within the specified dimensions are copied unchanged.

### StackImagesMultipleDir.py
Stack images from multiple directories based on matching filenames. Stacks horizontally or vertically, adds directory name labels above each image, and resizes as needed. If only one directory is provided, stacks all images in that directory together.

### WaterMarkImageOrVideo.py
Add a watermark to a video or image
![megaman watermark on an image](readme_img/WatermarkImageOrVideo.jpg)

### FindDuplicateImages.py
Finds duplicate images in a directory by checking resolution and pixel content. Moves all duplicates to a `duplicate_images` subdirectory, keeping the first occurrence of each unique image.

## Video

### ChangeFPS.py
Change the fps of a video by duplicating or removing frames

### ConcatenateVideos.py
Concatenates multiple videos into a single output video.

### DrawBlackBoxesOnVideo.py
Shows the middle frame of a video on which you can draw filled black rectangles, then writes a copy of the full video with those boxes on every frame
![black boxes on video](readme_img/drawBlackBoxesOnVideo.png)

### ExtractClipFromVideoFromTimestamps.py
Takes a clip between two timestamps of a video and uses cv2 to extract the clip and save it somewhere else

### RepeatVideo.py
Repeats a single video multiple times in a row. Optional spatial cropping to extract a specific region of interest from each frame and optional trimming to skip frames from the beginning or end.

### SplitVideoIntoClips.py
Splits a video into N equal-length clips (by frame count) and saves them to a specified output directory

### StackVideo.py
Stacks multiple videos into one frame, either horizontally or vertically.

### VideoFrameExtractor.py
Extract frames from one or more videos and save them as images.


## Requirements

- Python 3.10+
- OpenCV (`pip install opencv-python`)
- NumPy
- scikit-image (`pip install scikit-image`, for `FindDuplicateImages_ssim.py`)
- pydub (for audio processing)
- tqdm (for progress bars)
---

## Notes

- All scripts use hardcoded paths and settings inside `__main__` for clarity
- Modify paths and parameters directly in the script before running
- Designed for clarity over maximum performance. 
- Not all quality of life functionality exists over every script, so do not be alarmed if they for example have different verbose printing

Feel free to adapt or extend these samples for your own workflows.