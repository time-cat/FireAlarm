PS D:\Projects\FireAlarm> & D:/miniconda3/envs/miguai2/python.exe d:/Projects/FireAlarm/firealarm_c_exporter.py
[INFO] Generated C file: firealarm_model.c
[INFO] Generated H file: firealarm_model.h
[INFO] Model memory estimate | weights=29360 B | peak activations=107648 B | total=137008 B
[INFO] Flash budget check: weights fit within 128KB flash.
[INFO] RAM budget check: peak activations fit within 1.09MB RAM.

PS D:\Projects\FireAlarm> D:\miniconda3\envs\miguai2\python.exe evaluate_firealarm_c.py --build-dll
[INFO] Embedded resource estimate
[INFO]   weights + scales + biases : 29360 B
[INFO]   peak activation buffers   : 107648 B
[INFO]   total model data          : 137008 B
[INFO]   C source size             : 134445 B
[INFO]   header size               : 915 B
[INFO] Building DLL: D:\msys64\ucrt64\bin\gcc.exe -std=c11 -shared -O2 -o firealarm_model.dll firealarm_model.c -lm
[INFO] Evaluating 162 samples from dataset_fused

[RESULT] Accuracy comparison
[RESULT]   PyTorch accuracy : 95.06%
[RESULT]   int8 C accuracy  : 95.06%
[RESULT]   Accuracy delta   : +0.00 points
[RESULT]   Prediction agree : 100.00%
[RESULT]   Mean logit diff  : 0.052304
[RESULT]   Max  logit diff  : 1.116490
[RESULT]   Mean prob diff   : 0.002258
[RESULT]   Max  prob diff   : 0.028223
[RESULT]   Mean confidence Δ : 0.003136

[RESULT] Per-class accuracy
[RESULT]   normal  | PyTorch= 98.86% | int8 C= 98.86% | delta= +0.00
[RESULT]   warning | PyTorch=100.00% | int8 C=100.00% | delta= +0.00
[RESULT]   fire    | PyTorch= 85.71% | int8 C= 85.71% | delta= +0.00

[RESULT] Confusion matrix - PyTorch
[[87  1  0]
 [ 0 25  0]
 [ 3  4 42]]
[RESULT] Confusion matrix - int8 C
[[87  1  0]
 [ 0 25  0]
 [ 3  4 42]]

[RESULT] Top 5 largest logit deviations
[RESULT]   ov2640_000018.npy | label=fire | torch=fire | c=fire | max|Δlogit|=1.116490
[RESULT]   ov2640_000024.npy | label=fire | torch=fire | c=fire | max|Δlogit|=0.850453
[RESULT]   ov2640_000020.npy | label=fire | torch=fire | c=fire | max|Δlogit|=0.712924
[RESULT]   ov2640_000019.npy | label=fire | torch=fire | c=fire | max|Δlogit|=0.711326
[RESULT]   ov2640_000017.npy | label=fire | torch=fire | c=fire | max|Δlogit|=0.701718