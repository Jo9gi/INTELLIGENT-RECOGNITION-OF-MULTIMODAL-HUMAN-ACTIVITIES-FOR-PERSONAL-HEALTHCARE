# Dataset Download Instructions

## KU-HAR Dataset

The main dataset file `KU-HAR_time_domain_subsamples_20750x300.csv` is **317 MB** and exceeds GitHub's file size limit.

### Option 1: Download from Original Source
Download the KU-HAR dataset from:
- **Official Source**: [Kyung Hee University HAR Dataset](http://www.smartlab.ws)
- **Alternative**: Contact repository owner for Google Drive link

### Option 2: Use Included Test Data
A smaller test dataset `testData.csv` is included in the `Dataset/` folder for testing purposes.

### After Download:
1. Place `KU-HAR_time_domain_subsamples_20750x300.csv` in the `Dataset/` folder
2. The file should be: `Dataset/KU-HAR_time_domain_subsamples_20750x300.csv`

### Dataset Structure:
- **Rows**: 20,750 samples
- **Columns**: 1,801 (1,800 features + 1 label)
- **Features**: Time-domain accelerometer and gyroscope readings
- **Labels**: 18 activity classes (0-17)

### Note:
The pretrained models in `model/` folder already contain processed data (`data.npy`, `test.npy`), so you can run predictions without the full dataset.
